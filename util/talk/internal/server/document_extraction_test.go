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

	"sparktalk/internal/db"
	"sparktalk/internal/media"
)

func extractionArchiveFixture(t *testing.T) []byte {
	t.Helper()
	marshal := func(v any) []byte {
		raw, e := json.Marshal(v)
		if e != nil {
			t.Fatal(e)
		}
		return raw
	}
	var imageData bytes.Buffer
	if err := png.Encode(&imageData, image.NewRGBA(image.Rect(0, 0, 2, 2))); err != nil {
		t.Fatal(err)
	}
	hash := documentTextHash(imageData.String())
	asset := "assets/" + hash + ".png"
	original := []byte("%PDF-fixture")
	page := marshal(map[string]any{"number": 1, "original_page": asset, "assets": []any{map[string]any{"path": asset, "sha256": hash}}, "ordered_blocks": []any{map[string]any{"stable_id": "p1", "kind": "text", "text": "Complete sample paragraph.", "original_crop": asset}}})
	manifest := marshal(map[string]any{"format": "sparktalk-digitized-document", "schema_version": 1, "status": "extracted", "quality": "needs_review", "complete_source": true, "source": map[string]any{"original_name": "source.pdf", "sha256": documentTextHash(string(original)), "page_count": 1}, "selected_pages": []int{1}, "pages": map[string]any{"1": map[string]any{"path": "pages/000001.json", "sha256": documentTextHash(string(page)), "status": "completed"}}})
	var archive bytes.Buffer
	writer := zip.NewWriter(&archive)
	for name, data := range map[string][]byte{"original.pdf": original, "manifest.json": manifest, "pages/000001.json": page, asset: imageData.Bytes()} {
		file, err := writer.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = file.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	return archive.Bytes()
}

func extractionTestAttachment(t *testing.T, s *Server) db.Attachment {
	t.Helper()
	var err error
	s.media, err = media.New(filepath.Join(t.TempDir(), "media"))
	if err != nil {
		t.Fatal(err)
	}
	a, err := s.media.SaveReader(strings.NewReader("%PDF-fixture"), "source.pdf", "application/pdf", 1024)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = s.db.AddMessage("s", "user", "문서 전체 요약", "", nil, []db.Attachment{a}); err != nil {
		t.Fatal(err)
	}
	return a
}
func waitExtraction(t *testing.T, s *Server, id string) db.ExtractionJob {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		j, e := s.db.Extraction("s", id)
		if e != nil {
			t.Fatal(e)
		}
		if j.Status == "completed" || j.Status == "failed" {
			return j
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("extraction did not finish")
	return db.ExtractionJob{}
}

func TestExtractionBackgroundImportContinuationAndOwnership(t *testing.T) {
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { mockDocumentResponse(w, r, false) })
	a := extractionTestAttachment(t, s)
	archive := extractionArchiveFixture(t)
	var uploads atomic.Int32
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if len(r.Header.Get("X-Document-Owner")) != 64 {
			t.Error("missing unpredictable job owner")
		}
		if r.Method == "POST" {
			uploads.Add(1)
			fmt.Fprint(w, `{"status":"running"}`)
			return
		}
		if strings.HasSuffix(r.URL.Path, "/document.zip") {
			w.Write(archive)
			return
		}
		fmt.Fprint(w, `{"status":"completed","completed_pages":1,"total_pages":1}`)
	}))
	defer remote.Close()
	s.cfg.Extra.DigitizerEndpoint = remote.URL
	ctx := context.WithValue(context.Background(), sessionTitleRequestKey{}, "문서 전체 요약")
	ctx = context.WithValue(ctx, activeTurnKey{}, &activeTurn{anchor: 1, session: "s"})
	args := extractionStart{Action: "start", Attachment: a.ID, NextKind: "summarize"}
	first, err := s.extractionAction(ctx, "s", args)
	if err != nil {
		t.Fatal(err)
	}
	again, err := s.extractionAction(ctx, "s", args)
	if err != nil || again.ID != first.ID {
		t.Fatalf("retry duplicated extraction: %+v %v", again, err)
	}
	job := waitExtraction(t, s, first.ID)
	if job.Status != "completed" || job.Source == "" || job.DocumentRun == "" || uploads.Load() != 1 {
		t.Fatalf("background extraction failed: %+v uploads=%d", job, uploads.Load())
	}
	if run := waitDocument(t, s, job.DocumentRun); !run.DocumentFinished() || run.Status != "needs_review" {
		t.Fatalf("continuation failed: %+v", run)
	}
	if _, err := s.db.Source("other", job.Source, true); err == nil {
		t.Fatal("source leaked across sessions")
	}
	if _, err := s.db.CreateSession("other", "other", "model", "none"); err != nil {
		t.Fatal(err)
	}
	response := httptest.NewRecorder()
	s.extractionAPI(response, httptest.NewRequest("GET", "/api/document-extractions/"+job.ID+"?session_id=other", nil))
	if response.Code == 200 {
		t.Fatal("extraction leaked across sessions")
	}
	view, _ := json.Marshal(extractionView(job))
	if bytes.Contains(view, []byte(job.Owner)) {
		t.Fatal("owner leaked in tool view")
	}
	response = httptest.NewRecorder()
	s.extractionAPI(response, httptest.NewRequest("GET", "/api/document-extractions/"+job.ID+"/document.zip?session_id=s", nil))
	if response.Code != 200 || !bytes.Equal(response.Body.Bytes(), archive) {
		t.Fatalf("download failed: %d", response.Code)
	}
}

func TestExtractionRecoveryReusesImmutableSource(t *testing.T) {
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { t.Error("extract-only job called model") })
	archive := extractionArchiveFixture(t)
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/document.zip") {
			w.Write(archive)
		} else {
			fmt.Fprint(w, `{"status":"completed","completed_pages":1,"total_pages":1}`)
		}
	}))
	defer remote.Close()
	j := db.ExtractionJob{ID: "recover", Session: "s", Owner: "test-owner", Endpoint: remote.URL, Status: "running"}
	if err := s.db.CreateExtraction(&j); err != nil {
		t.Fatal(err)
	}
	s.recoverExtractions()
	j = waitExtraction(t, s, j.ID)
	if j.Status != "completed" || j.Source == "" {
		t.Fatalf("recovery failed: %+v", j)
	}
	source := j.Source
	j.Status = "importing"
	if err := s.db.SaveExtraction(&j); err != nil {
		t.Fatal(err)
	}
	// Wait until the first worker has released its slot before simulating restart.
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		s.extractionMu.Lock()
		active := s.extractionWorkers[j.ID]
		s.extractionMu.Unlock()
		if !active {
			break
		}
		time.Sleep(time.Millisecond)
	}
	s.recoverExtractions()
	j = waitExtraction(t, s, j.ID)
	if j.Status != "completed" || j.Source != source {
		t.Fatalf("recovery rewrote source: %+v", j)
	}
}

func TestExtractionCancelDuringImportCannotStartTranslation(t *testing.T) {
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { t.Error("canceled extraction called model") })
	a := extractionTestAttachment(t, s)
	archive := extractionArchiveFixture(t)
	importing := make(chan struct{})
	release := make(chan struct{})
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "POST" {
			fmt.Fprint(w, `{"status":"running"}`)
			return
		}
		if strings.HasSuffix(r.URL.Path, "/document.zip") {
			close(importing)
			<-release
			w.Write(archive)
			return
		}
		fmt.Fprint(w, `{"status":"completed","completed_pages":1,"total_pages":1}`)
	}))
	defer remote.Close()
	s.cfg.Extra.DigitizerEndpoint = remote.URL
	ctx := context.WithValue(context.Background(), sessionTitleRequestKey{}, "문서 전체 요약")
	job, err := s.extractionAction(ctx, "s", extractionStart{Action: "start", Attachment: a.ID, NextKind: "summarize"})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-importing:
	case <-time.After(3 * time.Second):
		close(release)
		t.Fatal("import did not start")
	}
	stopped, err := s.extractionAction(ctx, "s", extractionStart{Action: "cancel", ID: job.ID})
	close(release)
	if err != nil || stopped.Status != "canceled" {
		t.Fatalf("cancel failed: %+v %v", stopped, err)
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		s.extractionMu.Lock()
		active := s.extractionWorkers[job.ID]
		s.extractionMu.Unlock()
		if !active {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	saved, err := s.db.Extraction("s", job.ID)
	if err != nil || saved.Status != "canceled" || saved.Source != "" || saved.DocumentRun != "" {
		t.Fatalf("canceled job published source/translation: %+v %v", saved, err)
	}
}

func TestExtractionResumeRetriesInterruptedUpload(t *testing.T) {
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { t.Error("extract-only called model") })
	a := extractionTestAttachment(t, s)
	archive := extractionArchiveFixture(t)
	var uploads atomic.Int32
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/resume") {
			http.NotFound(w, r)
			return
		}
		if r.Method == "POST" {
			if uploads.Add(1) == 1 {
				http.Error(w, "interrupted upload", 503)
			} else {
				fmt.Fprint(w, `{"status":"running"}`)
			}
			return
		}
		if strings.HasSuffix(r.URL.Path, "/document.zip") {
			w.Write(archive)
			return
		}
		fmt.Fprint(w, `{"status":"completed","completed_pages":1,"total_pages":1}`)
	}))
	defer remote.Close()
	s.cfg.Extra.DigitizerEndpoint = remote.URL
	ctx := context.WithValue(context.Background(), sessionTitleRequestKey{}, "문서 추출")
	job, err := s.extractionAction(ctx, "s", extractionStart{Action: "start", Attachment: a.ID})
	if err != nil {
		t.Fatal(err)
	}
	failed := waitExtraction(t, s, job.ID)
	if failed.Status != "failed" {
		t.Fatalf("upload failure not saved: %+v", failed)
	}
	if _, err = s.extractionAction(ctx, "s", extractionStart{Action: "resume", ID: job.ID}); err != nil {
		t.Fatal(err)
	}
	recovered := waitExtraction(t, s, job.ID)
	if recovered.Status != "completed" || uploads.Load() != 2 {
		t.Fatalf("upload recovery failed: %+v uploads=%d", recovered, uploads.Load())
	}
}

func TestPDFPromptDoesNotRunSynchronousOCR(t *testing.T) {
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { t.Error("prompt preparation called model") })
	a := extractionTestAttachment(t, s)
	// No knowledge extractor is installed: PDF attachment preparation must use
	// metadata and defer OCR to the durable service rather than touching it.
	messages, err := s.llmMessages(context.Background(), []db.Message{{Role: "user", Content: "전체 번역", Attachments: []db.Attachment{a}}}, s.cfg)
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(messages)
	if !bytes.Contains(raw, []byte("document_task")) || bytes.Contains(raw, []byte("%PDF-fixture")) {
		t.Fatalf("PDF preparation did not defer extraction: %s", raw)
	}
}

func TestExtractionRecoversServiceRestartWithoutUndoingUserPause(t *testing.T) {
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { t.Error("extract-only called model") })
	archive := extractionArchiveFixture(t)
	var resumed atomic.Int32
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/resume") {
			resumed.Add(1)
			fmt.Fprint(w, `{"status":"running"}`)
			return
		}
		if strings.HasSuffix(r.URL.Path, "/document.zip") {
			w.Write(archive)
			return
		}
		if resumed.Load() == 0 {
			fmt.Fprint(w, `{"status":"paused","restart_pending":true}`)
		} else {
			fmt.Fprint(w, `{"status":"completed","completed_pages":1,"total_pages":1}`)
		}
	}))
	defer remote.Close()
	job := db.ExtractionJob{ID: "restart", Session: "s", Owner: "test-owner", Endpoint: remote.URL, Status: "running"}
	if err := s.db.CreateExtraction(&job); err != nil {
		t.Fatal(err)
	}
	paused := job
	paused.ID = "user-paused"
	paused.Status = "paused"
	if err := s.db.CreateExtraction(&paused); err != nil {
		t.Fatal(err)
	}
	s.recoverExtractions()
	job = waitExtraction(t, s, job.ID)
	if job.Status != "completed" || resumed.Load() != 1 {
		t.Fatalf("service restart was not recovered: %+v resumes=%d", job, resumed.Load())
	}
	saved, err := s.db.Extraction("s", paused.ID)
	if err != nil || saved.Status != "paused" {
		t.Fatalf("user pause was overridden: %+v %v", saved, err)
	}
}
