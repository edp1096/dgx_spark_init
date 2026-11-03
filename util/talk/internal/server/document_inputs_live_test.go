package server

import (
	"archive/zip"
	"bytes"
	"context"
	"io"
	"net/http"
	"os"
	"testing"
	"time"
)

// Verify native EPUB intake + persistent translation worker + actual Docu Extra
// export. Translation responses are a deterministic test backend, not a quality
// assessment of a production language model.
func TestLiveEPUBDocumentInputThroughDocuExtra(t *testing.T) {
	endpoint := os.Getenv("SPARKTALK_TEST_DOCU_ENDPOINT")
	if endpoint == "" {
		t.Skip("set actual Docu Extra endpoint")
	}
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { mockDocumentResponse(w, r, true) })
	s.cfg.Extra.DocumentsEnabled = true
	s.cfg.Extra.DocumentsEndpoint = endpoint
	raw := routedEPUB(t)
	s.documentFetch = func(context.Context, string, int) ([]byte, string, string, error) {
		return raw, "application/epub+zip", "https://example.com/book.epub", nil
	}
	request := "https://example.com/book.epub 전체 번역해줘"
	ctx := context.WithValue(context.Background(), sessionTitleRequestKey{}, request)
	args := documentStart{Action: "start", Kind: "translate", URLs: []string{"https://example.com/book.epub"}, Instructions: request, Format: "docx"}
	result, err := s.resolveDocumentInputs(ctx, "s", &args)
	if err != nil || result != nil {
		t.Fatal(err)
	}
	run, err := s.documentAction(ctx, "s", args)
	if err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(60 * time.Second)
	var docx []byte
	for time.Now().Before(deadline) {
		docx, _, err = s.db.DocumentOutput("s", run.ID, "output.docx")
		if err == nil {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	if err != nil {
		latest, _ := s.db.DocumentRun("s", run.ID)
		t.Fatalf("DOCX not produced: %v %+v", err, latest.Document)
	}
	archive, err := zip.NewReader(bytes.NewReader(docx), int64(len(docx)))
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, f := range archive.File {
		if f.Name == "word/document.xml" {
			r, e := f.Open()
			if e != nil {
				t.Fatal(e)
			}
			body, e := io.ReadAll(r)
			r.Close()
			if e != nil {
				t.Fatal(e)
			}
			if !bytes.Contains(body, []byte("FIRST CHAPTER")) || !bytes.Contains(body, []byte("PRIVATE_LAST_BODY")) {
				t.Fatal("Docu Extra lost first/last EPUB content")
			}
			found = true
		}
	}
	if !found {
		t.Fatal("invalid Docu Extra DOCX")
	}
	html, _, err := s.db.DocumentOutput("s", run.ID, "output.html")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"data:image/png;base64,", "colspan=\"2\"", "FIRST CHAPTER", "PRIVATE_LAST_BODY"} {
		if !bytes.Contains(html, []byte(want)) {
			t.Fatalf("lost EPUB HTML structure: %s", want)
		}
	}
	t.Logf("EPUB first/last chapters, image and merged table retained in HTML; actual Docu Extra produced %d-byte DOCX with complete text", len(docx))
}
