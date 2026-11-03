package server

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"io"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"sparktalk/internal/media"
)

// Opt-in capacity verification: deterministic translation replies deliberately
// isolate transport/checkpoint/export limits from model translation quality.
func TestLargeEPUBCapacityAndActualExport(t *testing.T) {
	dir := os.Getenv("SPARKTALK_LARGE_CAPACITY")
	endpoint := os.Getenv("SPARKTALK_TEST_DOCU_ENDPOINT")
	if dir == "" || endpoint == "" {
		t.Skip("opt-in image-heavy EPUB and large export qualification")
	}
	os.MkdirAll(dir, 0700)
	started := time.Now()
	const paragraphs = 2200
	var archive bytes.Buffer
	z := zip.NewWriter(&archive)
	write := func(name string, data []byte) {
		w, e := z.Create(name)
		if e != nil {
			t.Fatal(e)
		}
		if _, e = w.Write(data); e != nil {
			t.Fatal(e)
		}
	}
	write("mimetype", []byte("application/epub+zip"))
	write("META-INF/container.xml", []byte(`<container><rootfiles><rootfile full-path="OPS/package.opf"/></rootfiles></container>`))
	manifest := `<package version="3.0"><metadata><title>Large capacity fixture</title></metadata><manifest>`
	spine := ""
	for chapter := 0; chapter < 22; chapter++ {
		name := fmt.Sprintf("chapter-%03d", chapter)
		manifest += fmt.Sprintf(`<item id="%s" href="%s.xhtml" media-type="application/xhtml+xml"/>`, name, name)
		spine += fmt.Sprintf(`<itemref idref="%s"/>`, name)
		var body strings.Builder
		fmt.Fprintf(&body, "<html><body><h1>Chapter %d</h1>", chapter)
		for row := 0; row < 100; row++ {
			id := chapter*100 + row
			fmt.Fprintf(&body, "<p>MARKER_%06d %s END_%06d</p>", id, strings.Repeat("A complete sentence with a value of 12.5 and an explicit not. ", 10), id)
		}
		if chapter < 12 {
			fmt.Fprintf(&body, `<img src="image-%02d.png" alt="Figure %d"/>`, chapter, chapter)
		}
		body.WriteString("</body></html>")
		write("OPS/"+name+".xhtml", []byte(body.String()))
	}
	random := rand.New(rand.NewSource(741))
	for i := 0; i < 12; i++ {
		picture := image.NewNRGBA(image.Rect(0, 0, 1024, 1024))
		for p := 0; p < len(picture.Pix); p += 4 {
			picture.Pix[p] = byte(random.Intn(256))
			picture.Pix[p+1] = byte(random.Intn(256))
			picture.Pix[p+2] = byte(random.Intn(256))
			picture.Pix[p+3] = 255
		}
		var data bytes.Buffer
		encoder := png.Encoder{CompressionLevel: png.BestSpeed}
		if e := encoder.Encode(&data, picture); e != nil {
			t.Fatal(e)
		}
		name := fmt.Sprintf("image-%02d.png", i)
		write("OPS/"+name, data.Bytes())
		manifest += fmt.Sprintf(`<item id="image%d" href="%s" media-type="image/png"/>`, i, name)
	}
	write("OPS/package.opf", []byte(manifest+"</manifest><spine>"+spine+"</spine></package>"))
	if e := z.Close(); e != nil {
		t.Fatal(e)
	}
	if archive.Len() <= 32<<20 {
		t.Fatal("fixture did not exceed former input limit")
	}
	os.WriteFile(filepath.Join(dir, "large.epub"), archive.Bytes(), 0600)
	var calls atomic.Int32
	var peakRequest atomic.Int64
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		data, e := io.ReadAll(r.Body)
		if e != nil {
			t.Error(e)
			return
		}
		r.Body.Close()
		r.Body = io.NopCloser(bytes.NewReader(data))
		calls.Add(1)
		for old := peakRequest.Load(); int64(len(data)) > old; old = peakRequest.Load() {
			if peakRequest.CompareAndSwap(old, int64(len(data))) {
				break
			}
		}
		mockDocumentResponse(w, r, true)
	})
	var e error
	s.media, e = media.New(filepath.Join(dir, "media"))
	if e != nil {
		t.Fatal(e)
	}
	// Persist the capacity run instead of relying only on an ephemeral test DB.
	store, e := db.Open(filepath.Join(dir, "capacity.db"))
	if e != nil {
		t.Fatal(e)
	}
	t.Cleanup(func() {
		s.tasks.Stop()
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		s.tasks.Wait(ctx)
		store.Close()
	})
	s.db = store
	if _, e = store.CreateSession("s", "capacity", "model", "none"); e != nil {
		t.Fatal(e)
	}
	s.cfg.Extra.DocumentsEnabled = true
	s.cfg.Extra.DocumentsEndpoint = endpoint
	a, e := s.media.SaveReader(bytes.NewReader(archive.Bytes()), "large.epub", "application/epub+zip", 128<<20)
	if e != nil {
		t.Fatal(e)
	}
	ctx := withRequestAttachments(context.Background(), "s", []db.Message{{ID: 1, Role: "user", Attachments: []db.Attachment{a}}})
	request := "첨부 문서 전체 번역해줘"
	ctx = context.WithValue(ctx, sessionTitleRequestKey{}, request)
	call, e := s.routeDocumentIntent(ctx, "s", []llm.Message{{Role: "user", Content: request}}, s.llm, "model")
	if e != nil || call == nil {
		t.Fatal(e)
	}
	if len(call.Function.Arguments) > 4096 {
		t.Fatal("large source entered chat tool arguments")
	}
	var args documentStart
	json.Unmarshal([]byte(call.Function.Arguments), &args)
	args.Format = "docx"
	result, e := s.resolveDocumentInputs(ctx, "s", &args)
	if e != nil || result != nil {
		t.Fatal(e)
	}
	book, e := store.Source("s", args.Sources[0], true)
	if e != nil {
		t.Fatal(e)
	}
	if len(book.Assets) != 12 || len([]rune(book.Text)) <= 1_000_000 {
		t.Fatalf("incomplete large source %d chars, %d assets", len([]rune(book.Text)), len(book.Assets))
	}
	sourceChars := len([]rune(book.Text))
	runtime.GC()
	run, e := s.documentAction(ctx, "s", args)
	if e != nil {
		t.Fatal(e)
	}
	deadline := time.Now().Add(20 * time.Minute)
	for time.Now().Before(deadline) {
		run, e = store.DocumentRun("s", run.ID)
		if e != nil {
			t.Fatal(e)
		}
		if run.DocumentFinished() || run.Status == "failed" || run.Status == "paused" {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	if !run.DocumentFinished() {
		t.Fatalf("capacity task incomplete: %s %+v", run.Status, run.Document)
	}
	text, _, e := store.DocumentOutput("s", run.ID, "output.txt")
	if e != nil {
		t.Fatal(e)
	}
	for i := 0; i < paragraphs; i++ {
		marker := fmt.Sprintf("MARKER_%06d", i)
		if bytes.Count(text, []byte(marker)) != 1 {
			t.Fatalf("missing/duplicated %s", marker)
		}
	}
	docx, _, e := store.DocumentOutput("s", run.ID, "output.docx")
	if e != nil {
		t.Fatalf("large conversion failed: %v warnings=%v", e, run.Document.Warnings)
	}
	doc, e := zip.NewReader(bytes.NewReader(docx), int64(len(docx)))
	if e != nil {
		t.Fatal(e)
	}
	var xml []byte
	for _, f := range doc.File {
		if f.Name == "word/document.xml" {
			r, e := f.Open()
			if e != nil {
				t.Fatal(e)
			}
			xml, e = io.ReadAll(r)
			r.Close()
			if e != nil {
				t.Fatal(e)
			}
		}
	}
	for i := 0; i < paragraphs; i++ {
		if bytes.Count(xml, []byte(fmt.Sprintf("MARKER_%06d", i))) != 1 {
			t.Fatalf("DOCX lost/duplicated paragraph %d", i)
		}
	}
	os.WriteFile(filepath.Join(dir, "output.docx"), docx, 0600)
	hash := sha256.Sum256(text)
	var mem runtime.MemStats
	runtime.ReadMemStats(&mem)
	report := map[string]any{"status": "passed", "input_epub_bytes": archive.Len(), "source_chars": sourceChars, "source_assets": len(book.Assets), "paragraph_markers_verified": paragraphs, "model_backend": "deterministic capacity fixture, not real translation", "model_requests": calls.Load(), "maximum_model_request_bytes": peakRequest.Load(), "completed_units": run.Document.Completed, "units": run.Document.Total, "output_docx_bytes": len(docx), "output_text_sha256": hex.EncodeToString(hash[:]), "elapsed_seconds": time.Since(started).Seconds(), "go_heap_sys_bytes": mem.HeapSys}
	if peakRequest.Load() > 1<<20 {
		t.Fatal("per-model request grew to document size")
	}
	raw, _ := json.MarshalIndent(report, "", "  ")
	os.WriteFile(filepath.Join(dir, "result.json"), raw, 0600)
	fmt.Println(string(raw))
}
