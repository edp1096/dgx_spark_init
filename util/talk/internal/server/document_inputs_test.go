package server

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"sparktalk/internal/media"
)

func routedEPUB(t *testing.T) []byte {
	t.Helper()
	var data bytes.Buffer
	z := zip.NewWriter(&data)
	var picture bytes.Buffer
	if e := png.Encode(&picture, image.NewRGBA(image.Rect(0, 0, 2, 2))); e != nil {
		t.Fatal(e)
	}
	for name, body := range map[string]string{
		"OPS/picture.png":        picture.String(),
		"mimetype":               "application/epub+zip",
		"META-INF/container.xml": `<container><rootfiles><rootfile full-path="OPS/package.opf"/></rootfiles></container>`,
		"OPS/package.opf":        `<package version="3.0"><metadata><title>Routing fixture</title></metadata><manifest><item id="first" href="z.xhtml" media-type="application/xhtml+xml"/><item id="last" href="a.xhtml" media-type="application/xhtml+xml"/><item id="pic" href="picture.png" media-type="image/png"/></manifest><spine><itemref idref="first"/><itemref idref="last"/></spine></package>`,
		"OPS/z.xhtml":            `<html><body><h1>FIRST CHAPTER</h1><p>PRIVATE_FIRST_BODY</p><img src="picture.png" alt="Reference figure"/><table><tr><td colspan="2">Merged cell</td></tr></table></body></html>`,
		"OPS/a.xhtml":            `<html><body><h2>LAST CHAPTER</h2><p>PRIVATE_LAST_BODY</p></body></html>`,
	} {
		w, e := z.Create(name)
		if e != nil {
			t.Fatal(e)
		}
		fmt.Fprint(w, body)
	}
	if e := z.Close(); e != nil {
		t.Fatal(e)
	}
	return data.Bytes()
}

func TestDirectDocumentTranslationScope(t *testing.T) {
	for _, s := range []string{"첨부 EPUB 번역해줘", "첨부 문서 번역 해줘", "https://example.com/book.epub 한국어로 번역", "Translate this document", "이 파일 전체 번역을 code_project에 써줘"} {
		if !directDocumentTranslation(s) {
			t.Fatalf("not routed: %s", s)
		}
	}
	for _, s := range []string{"번역하지 말고 설명해", "번역 하지 말아줘", "Don't translate this", "이 문서 3장만 번역해", "Translate paragraph 2", "번역하는 방법 알려줘", "번역 상태 확인", "첨부 문서에서 \"번역해줘\" 표현을 설명해", "번역해줘라고 쓰면 돼?"} {
		if directDocumentTranslation(s) {
			t.Fatalf("over-routed: %s", s)
		}
	}
}

func TestDocumentInputsEPUBAttachmentAndURLPreserveCompleteSource(t *testing.T) {
	for _, input := range []string{"attachment", "attachment-generic-zip", "link-without-extension"} {
		t.Run(input, func(t *testing.T) {
			var classifier atomic.Int32
			s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
				classifier.Add(1)
				t.Error("source routing called LLM classifier")
			})
			var err error
			s.media, err = media.New(filepath.Join(t.TempDir(), "media"))
			if err != nil {
				t.Fatal(err)
			}
			raw := routedEPUB(t)
			request := "첨부 EPUB 전체 번역해줘"
			var attachments []db.Attachment
			if strings.HasPrefix(input, "attachment") {
				a, e := s.media.SaveReader(bytes.NewReader(raw), "book.epub", "application/epub+zip", 32<<20)
				if e != nil {
					t.Fatal(e)
				}
				if input == "attachment-generic-zip" {
					a.MIME = "application/zip"
				}
				attachments = []db.Attachment{a}
			} else {
				request = "https://example.com/download?id=book 한국어로 번역해줘"
				s.documentFetch = func(ctx context.Context, target string, limit int) ([]byte, string, string, error) {
					if target != "https://example.com/download?id=book" {
						t.Fatal(target)
					}
					return raw, "application/octet-stream", target, nil
				}
			}
			ctx := withRequestAttachments(context.Background(), "s", []db.Message{{ID: 1, Role: "user", Attachments: attachments}})
			ctx = context.WithValue(ctx, sessionTitleRequestKey{}, request)
			call, e := s.routeDocumentIntent(ctx, "s", []llm.Message{{Role: "user", Content: request}}, s.llm, "model")
			if e != nil || call == nil || call.Function.Name != "document_task" {
				t.Fatalf("route %+v %v", call, e)
			}
			if strings.Contains(call.Function.Arguments, "PRIVATE_") {
				t.Fatal("book body entered tool arguments")
			}
			var args documentStart
			json.Unmarshal([]byte(call.Function.Arguments), &args)
			result, e := s.resolveDocumentInputs(ctx, "s", &args)
			if e != nil || result != nil || len(args.Sources) != 1 {
				t.Fatalf("resolve: %+v %+v %v", args, result, e)
			}
			book, e := s.db.Source("s", args.Sources[0], true)
			if e != nil {
				t.Fatal(e)
			}
			if len(book.Assets) != 1 {
				t.Fatal("EPUB image lost")
			}
			if book.Incomplete || !strings.Contains(book.Text, "PRIVATE_LAST_BODY") || strings.Index(book.Text, "FIRST CHAPTER") > strings.Index(book.Text, "LAST CHAPTER") {
				t.Fatal("EPUB source/spine truncated")
			}
			html, e := book.HTML(nil, true)
			if e != nil || !bytes.Contains(html, []byte(`colspan="2"`)) {
				t.Fatal("merged table lost", e)
			}
			if classifier.Load() != 0 {
				t.Fatal("classifier used")
			}
		})
	}
}

func TestDocumentURLRequiresActualRequestAndNeverFallsBackToChat(t *testing.T) {
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		t.Error("failed document routing called generative chat")
	})
	s.documentFetch = func(context.Context, string, int) ([]byte, string, string, error) {
		return nil, "", "", fmt.Errorf("download failed")
	}
	ctx := context.WithValue(context.Background(), sessionTitleRequestKey{}, "https://example.com/book.epub 번역해줘")
	a := documentStart{Action: "start", Kind: "translate", URLs: []string{"https://example.org/invented.epub"}}
	if _, e := s.resolveDocumentInputs(ctx, "s", &a); e == nil {
		t.Fatal("invented URL accepted")
	}
	result, e := runCompletionLoopForSession(s, "s", ctx, s.llm, []llm.Message{{Role: "user", Content: "https://example.com/book.epub 번역해줘"}}, "model", "none", "", config.ToolsConfig{Enabled: true, MaxRounds: 3}, true, func(string, any) error { return nil })
	if e == nil || len(result.ToolTrace) != 1 || result.ToolTrace[0].Name != "document_task" {
		t.Fatalf("failed download fell back: %+v %v", result, e)
	}
}

func TestDocumentURLPDFPersistsOriginalForBackgroundRecovery(t *testing.T) {
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { t.Error("PDF intake called model") })
	var err error
	s.media, err = media.New(filepath.Join(t.TempDir(), "media"))
	if err != nil {
		t.Fatal(err)
	}
	var uploaded atomic.Bool
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "POST" {
			uploaded.Store(true)
			fmt.Fprint(w, `{"status":"running"}`)
			return
		}
		fmt.Fprint(w, `{"status":"running","completed_pages":0,"total_pages":1}`)
	}))
	defer remote.Close()
	s.cfg.Extra.DigitizerEndpoint = remote.URL
	var fetches atomic.Int32
	s.documentFetch = func(context.Context, string, int) ([]byte, string, string, error) {
		fetches.Add(1)
		return []byte("%PDF-1.7 fixture"), "application/pdf", "https://example.com/download", nil
	}
	ctx := context.WithValue(context.Background(), sessionTitleRequestKey{}, "https://example.com/download 번역해줘")
	ctx = context.WithValue(ctx, activeTurnKey{}, &activeTurn{anchor: 1, session: "s"})
	a := documentStart{Action: "start", Kind: "translate", URLs: []string{"https://example.com/download"}}
	result, e := s.resolveDocumentInputs(ctx, "s", &a)
	if e != nil || result == nil {
		t.Fatal(e)
	}
	repeated, e := s.resolveDocumentInputs(ctx, "s", &a)
	if e != nil || repeated == nil || fetches.Load() != 1 {
		t.Fatalf("retry fetched a different PDF: %+v %v count=%d", repeated, e, fetches.Load())
	}
	var view struct {
		ID string `json:"run_id"`
	}
	json.Unmarshal([]byte(result.Result), &view)
	job, e := s.db.Extraction("s", view.ID)
	if e != nil || job.LinkedAttachment == nil || job.NextKind != "translate" {
		t.Fatalf("linked source not durable %+v %v", job, e)
	}
	refs, e := s.db.ReferencedAttachmentIDs()
	if e != nil {
		t.Fatal(e)
	}
	if _, ok := refs[job.LinkedAttachment.ID]; !ok {
		t.Fatal("linked source eligible for cleanup")
	}
	deadline := time.Now().Add(time.Second)
	for !uploaded.Load() && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if !uploaded.Load() {
		t.Fatal("background worker could not upload persisted source")
	}
	if _, e = s.extractionAction(ctx, "s", extractionStart{Action: "cancel", ID: job.ID}); e != nil {
		t.Fatal(e)
	}
}
