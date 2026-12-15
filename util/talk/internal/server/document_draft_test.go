package server

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/base64"
	"image"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"sparktalk/internal/sourcebook"
	"sparktalk/internal/workflows"
)

func translatedDraftFixture(t *testing.T, s *Server) (workflows.Run, []workflows.DocumentUnit, []byte) {
	t.Helper()
	var picture bytes.Buffer
	if err := png.Encode(&picture, image.NewRGBA(image.Rect(0, 0, 2, 2))); err != nil {
		t.Fatal(err)
	}
	raw := []byte(`<p>Perrin arrived.</p><img src="data:image/png;base64,` + base64.StdEncoding.EncodeToString(picture.Bytes()) + `"><p>Perrin left.</p>`)
	book, err := sourcebook.Parse(raw, "text/html", "https://example.org/book", nil)
	if err != nil {
		t.Fatal(err)
	}
	source, err := s.storeSource("s", book, raw)
	if err != nil {
		t.Fatal(err)
	}
	units := planDocumentTranslation(source, book, 0, 0)
	for i := range units {
		units[i].Status = "completed"
		units[i].Output = map[string]string{}
		for _, in := range units[i].Inputs {
			units[i].Output[in.ID] = "페린의 초안 " + in.Text
		}
	}
	cfg, _ := s.snapshot()
	run := workflows.Run{ID: "draft", SessionID: "s", Status: "paused", Document: &workflows.DocumentTask{Pipeline: workflows.DocumentTermsVersion, Kind: "translate", Model: cfg.Model.DefaultModel, ModelType: cfg.Model.ModelType, Endpoint: cfg.Model.Endpoint, Profiles: documentProfiles(cfg, "off"), Sources: []string{source}, Completed: len(units), Total: len(units), MaxCalls: 100, MaxOutputTokens: 100000, MaxSeconds: 3600, Terms: &workflows.DocumentTerms{Status: "pending", Repair: true, Candidates: []workflows.DocumentEntity{{Source: "Perrin"}}}}, Steps: []workflows.StepState{{Status: "running"}, {Status: "pending"}}}
	if err = s.db.CreateDocumentRun(&run, units); err != nil {
		t.Fatal(err)
	}
	return run, units, picture.Bytes()
}

func draftDownload(t *testing.T, s *Server, url string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	s.documentTaskAPI(rec, httptest.NewRequest("GET", url, nil))
	return rec
}

func TestTranslationDraftIsImmutableAndAvailableBeforeTermReview(t *testing.T) {
	s, _ := documentFixture(t, func(http.ResponseWriter, *http.Request) { t.Error("draft export must not use the model") })
	run, units, picture := translatedDraftFixture(t, s)
	var err error
	run, err = s.db.ClaimDocumentRun("s", run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if err = s.publishTranslationDraft(context.Background(), &run, units); err != nil {
		t.Fatal(err)
	}
	if run.Current != 0 || run.DocumentFinished() || run.Document.Publication != nil || run.Document.DraftPublication == nil {
		t.Fatal("draft marked complete", run)
	}
	view := documentView(run)
	if view["outputs_ready"] != false || view["draft_outputs"].(map[string]string)["zip"] != "/api/document-tasks/draft/draft/output.zip?session_id=s" {
		t.Fatal("incorrect links", view)
	}
	draftURL := "/api/document-tasks/draft/draft/output.zip?session_id=s"
	draft := draftDownload(t, s, draftURL)
	if draft.Code != 200 {
		t.Fatal("early draft unavailable", draft.Code, draft.Body.String())
	}
	archive, err := zip.NewReader(bytes.NewReader(draft.Body.Bytes()), int64(draft.Body.Len()))
	if err != nil {
		t.Fatal(err)
	}
	images := 0
	for _, file := range archive.File {
		if strings.HasPrefix(file.Name, "images/") {
			r, _ := file.Open()
			data, _ := io.ReadAll(r)
			r.Close()
			if !bytes.Equal(data, picture) {
				t.Fatal("figure changed")
			}
			images++
		}
	}
	if images != 1 {
		t.Fatal("figure missing", images)
	}
	if draftDownload(t, s, "/api/document-tasks/draft/output.zip?session_id=s").Code != 404 {
		t.Fatal("unreviewed draft advertised as final")
	}
	if draftDownload(t, s, "/api/document-tasks/draft/draft/output.zip?session_id=other").Code != 404 {
		t.Fatal("cross-session draft exposed")
	}
	// Final rendering must not overwrite the published draft snapshot.
	for i := range units {
		for id, value := range units[i].Output {
			units[i].Output[id] = "검토 후 " + value
		}
	}
	if err = s.exportDocument(context.Background(), run, units); err != nil {
		t.Fatal(err)
	}
	run.Document.Formats = []string{"txt", "md", "html", "zip", "docx"}
	if err = s.db.SaveDocumentOutput("s", run.ID, "output.docx", "application/test", []byte("reviewed text conversion")); err != nil {
		t.Fatal(err)
	}
	if err = s.saveDocumentConvertedFormats(&run); err != nil {
		t.Fatal(err)
	}
	if len(run.Document.DraftPublication.Files) != 4 {
		t.Fatal("reviewed conversion was mixed into the earlier draft snapshot")
	}
	if got := draftDownload(t, s, draftURL); got.Code != 200 || !bytes.Equal(got.Body.Bytes(), draft.Body.Bytes()) {
		t.Fatal("draft snapshot mutated")
	}
	text, _, err := s.db.DocumentOutput("s", run.ID, "output.txt")
	if err != nil {
		t.Fatal(err)
	}
	run.Current = 2
	run.Status = "completed"
	run.Document.Terminal = true
	run.Document.Phase = "completed"
	if err = s.db.PublishDocumentRevision(&run, []string{"output.txt", "output.md", "output.html", "output.zip"}, documentTextHash(string(text))); err != nil {
		t.Fatal(err)
	}
	if _, _, err = s.db.DocumentOutput("s", run.ID, "draft-output.zip"); err == nil {
		t.Fatal("obsolete draft bytes retained")
	}
	final := draftDownload(t, s, "/api/document-tasks/draft/output.zip?session_id=s")
	if final.Code != 200 || bytes.Equal(final.Body.Bytes(), draft.Body.Bytes()) {
		t.Fatal("final output not published independently", final.Code)
	}
}

func TestTermWorkerPublishesDraftBeforeWaitingForModel(t *testing.T) {
	entered := make(chan struct{}, 1)
	release := make(chan struct{})
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		select {
		case entered <- struct{}{}:
		default:
		}
		select {
		case <-release:
		case <-r.Context().Done():
		}
	})
	defer close(release)
	run, _, _ := translatedDraftFixture(t, s)
	if _, err := s.documentAction(context.Background(), "s", documentStart{Action: "resume", RunID: run.ID}); err != nil {
		t.Fatal(err)
	}
	select {
	case <-entered:
	case <-time.After(5 * time.Second):
		t.Fatal("review did not start")
	}
	saved, err := s.db.DocumentRun("s", run.ID)
	if err != nil {
		t.Fatal(err)
	}
	if saved.DocumentFinished() || saved.Document.DraftPublication == nil {
		t.Fatal("draft not published before review")
	}
	if got := draftDownload(t, s, "/api/document-tasks/draft/draft/output.txt?session_id=s"); got.Code != 200 || !strings.Contains(got.Body.String(), "초안") {
		t.Fatal("draft unavailable during review", got.Code)
	}
	if _, err = s.documentAction(context.Background(), "s", documentStart{Action: "pause", RunID: run.ID}); err != nil {
		t.Fatal(err)
	}
	saved = waitDocument(t, s, run.ID)
	if saved.Status != "paused" || saved.DocumentFinished() {
		t.Fatal("pause changed completion state", saved.Status)
	}
	if draftDownload(t, s, "/api/document-tasks/draft/draft/output.txt?session_id=s").Code != 200 {
		t.Fatal("pause hid the complete draft")
	}
}
