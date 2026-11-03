package server

import (
	"bytes"
	"context"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"sparktalk/internal/db"
	"sparktalk/internal/media"
)

// Opt-in against a disposable digitizer; never starts/restarts application servers.
func TestLiveDigitizerRegistersStructuredSource(t *testing.T) {
	endpoint, source := os.Getenv("SPARKTALK_TEST_DIGITIZER_ENDPOINT"), os.Getenv("SPARKTALK_TEST_DIGITIZER_PDF")
	if endpoint == "" || source == "" {
		t.Skip("set disposable digitizer endpoint and PDF path")
	}
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) { t.Error("extract-only request invoked LLM") })
	var err error
	s.media, err = media.New(filepath.Join(t.TempDir(), "media"))
	if err != nil {
		t.Fatal(err)
	}
	file, err := os.Open(source)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	attachment, err := s.media.SaveReader(file, filepath.Base(source), "application/pdf", 128<<20)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = s.db.AddMessage("s", "user", "문서 추출", "", nil, []db.Attachment{attachment}); err != nil {
		t.Fatal(err)
	}
	s.cfg.Extra.DigitizerEndpoint = endpoint
	ctx := context.WithValue(context.Background(), sessionTitleRequestKey{}, "문서 추출")
	ctx = context.WithValue(ctx, activeTurnKey{}, &activeTurn{anchor: 1, session: "s"})
	first, err := s.extractionAction(ctx, "s", extractionStart{Action: "start", Attachment: attachment.ID})
	if err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(10 * time.Minute)
	var job db.ExtractionJob
	for time.Now().Before(deadline) {
		job, err = s.db.Extraction("s", first.ID)
		if err != nil {
			t.Fatal(err)
		}
		if job.Status == "failed" {
			t.Fatalf("live extraction failed: %+v", job)
		}
		if job.Status == "completed" {
			break
		}
		time.Sleep(200 * time.Millisecond)
	}
	if job.Status != "completed" || job.Source == "" {
		t.Fatalf("no registered source: %+v", job)
	}
	book, err := s.db.Source("s", job.Source, true)
	if err != nil {
		t.Fatal(err)
	}
	if book.Incomplete || len(book.Assets) == 0 {
		t.Fatalf("incomplete source/assets: %+v", book.Metadata)
	}
	values := map[string]string{}
	for _, slot := range book.TranslationSlots() {
		if strings.Contains(slot.Text, `\tag`) || strings.Contains(slot.Text, `\frac`) {
			t.Fatalf("formula became translatable: %q", slot.Text)
		}
		values[slot.ID] = "번역 " + slot.Text
	}
	output, err := book.HTML(values, true)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"data:image/png;base64,", "<table>", "colspan=\"3\"", "(4.8)", "<h1>"} {
		if !bytes.Contains(output, []byte(want)) {
			t.Fatalf("lost structure %s", want)
		}
	}
	if _, err = s.db.Source("other", job.Source, true); err == nil {
		t.Fatal("registered source leaked across sessions")
	}
	t.Logf("registered source with %d text characters, %d translation blocks, %d preserved assets", len([]rune(book.Text)), len(book.TranslationSlots()), len(book.Assets))
}
