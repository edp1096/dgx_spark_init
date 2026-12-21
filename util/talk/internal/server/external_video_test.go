package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"sparktalk/internal/config"
	"sparktalk/internal/media"
	"sparktalk/internal/orchestrator"
)

var externalTestMP4 = append([]byte{0, 0, 0, 12}, []byte("ftypisomvideo")...)

func newExternalVideoTestServer(t *testing.T) (*Server, *media.Store) {
	t.Helper()
	store, err := media.New(filepath.Join(t.TempDir(), "chat.db"))
	if err != nil {
		t.Fatal(err)
	}
	return &Server{media: store}, store
}

func useExternalVideoBackend(t *testing.T, s *Server, endpoint string) {
	t.Helper()
	catalog, err := orchestrator.LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	for i := range catalog.Components {
		if catalog.Components[i].ID == "qwim-mmh3" {
			catalog.Components[i].Endpoint = endpoint
			catalog.Components[i].HealthURL = endpoint + "/health"
		}
	}
	catalog, err = orchestrator.ValidateCatalog(catalog)
	if err != nil {
		t.Fatal(err)
	}
	s.cfg = config.Config{Runtime: config.RuntimeConfig{Mode: "external", Bundle: "qwen38fn_exl3", Catalog: &catalog}}
}

func TestAPIVideoGeneratesWithoutDatabaseAndCleansUp(t *testing.T) {
	s, store := newExternalVideoTestServer(t)
	var mu sync.Mutex
	var payloads []map[string]any
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"events":[],"next":0}`))
			return
		}
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Error(err)
		}
		mu.Lock()
		payloads = append(payloads, payload)
		mu.Unlock()
		w.Header().Set("Content-Type", "video/mp4")
		if payload["resolution"] == "720p" {
			w.Header().Set("X-Video-Width", "1280")
			w.Header().Set("X-Video-Height", "720")
			w.Header().Set("X-Video-Input-Mode", "t2v")
		}
		_, _ = w.Write(externalTestMP4)
	}))
	defer backend.Close()
	useExternalVideoBackend(t, s, backend.URL)

	var progressMu sync.Mutex
	type point struct {
		text    string
		percent int
	}
	var points []point
	data, mimeType, err := s.apiVideo(context.Background(), json.RawMessage(`{"prompt":"A red car rolls down a hill","resolution":"720p","seed":42}`), func(text string, percent int) {
		progressMu.Lock()
		points = append(points, point{text, percent})
		progressMu.Unlock()
	})
	if err != nil {
		t.Fatal(err)
	}
	if mimeType != "video/mp4" || !bytes.Equal(data, externalTestMP4) {
		t.Fatalf("unexpected video output: mime=%q bytes=%d", mimeType, len(data))
	}
	mu.Lock()
	if len(payloads) != 1 {
		mu.Unlock()
		t.Fatalf("backend calls = %d", len(payloads))
	}
	payload := payloads[0]
	mu.Unlock()
	if payload["prompt"] != "A red car rolls down a hill" || payload["resolution"] != "720p" || payload["seed"] != float64(42) {
		t.Fatalf("unexpected backend payload: %v", payload)
	}
	for _, field := range []string{"first_frame", "last_frame", "url", "path"} {
		if _, present := payload[field]; present {
			t.Fatalf("unexpected backend field %q in %v", field, payload)
		}
	}
	progressMu.Lock()
	if len(points) == 0 {
		progressMu.Unlock()
		t.Fatal("no progress reported")
	}
	previous := -1
	for _, item := range points {
		if strings.TrimSpace(item.text) == "" || item.percent < 0 || item.percent > 100 || item.percent < previous {
			progressMu.Unlock()
			t.Fatalf("invalid progress point: %+v (previous %d)", item, previous)
		}
		previous = item.percent
	}
	last := points[len(points)-1].percent
	progressMu.Unlock()
	if last != 100 {
		t.Fatalf("final progress = %d", last)
	}
	usage, err := store.Usage(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if usage.Files != 0 || usage.Bytes != 0 {
		t.Fatalf("temporary video was not removed: %+v", usage)
	}

	data, mimeType, err = s.apiVideo(context.Background(), json.RawMessage(`{"prompt":"A cat naps"}`), nil)
	if err != nil {
		t.Fatal(err)
	}
	if mimeType != "video/mp4" || !bytes.Equal(data, externalTestMP4) {
		t.Fatal("default resolution output was wrong")
	}
	mu.Lock()
	if len(payloads) != 2 {
		mu.Unlock()
		t.Fatalf("backend calls = %d", len(payloads))
	}
	defaultPayload := payloads[1]
	mu.Unlock()
	if defaultPayload["prompt"] != "A cat naps" || defaultPayload["resolution"] != "480p" {
		t.Fatalf("default payload = %v", defaultPayload)
	}
	if _, present := defaultPayload["seed"]; present {
		t.Fatalf("omitted seed reached backend: %v", defaultPayload)
	}
	usage, err = store.Usage(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if usage.Files != 0 || usage.Bytes != 0 {
		t.Fatalf("default request leaked temporary video: %+v", usage)
	}
}

func TestAPIVideoRejectsInvalidRequestsAndCleansUpFailures(t *testing.T) {
	s, store := newExternalVideoTestServer(t)
	var calls atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"events":[],"next":0}`))
			return
		}
		calls.Add(1)
		var payload struct {
			Prompt string `json:"prompt"`
		}
		_ = json.NewDecoder(r.Body).Decode(&payload)
		switch payload.Prompt {
		case "backend failure":
			http.Error(w, "boom", http.StatusInternalServerError)
		case "invalid mp4":
			w.Header().Set("Content-Type", "video/mp4")
			_, _ = w.Write([]byte("not an mp4"))
		case "unconfirmed 720p":
			w.Header().Set("Content-Type", "video/mp4")
			_, _ = w.Write(externalTestMP4)
		default:
			w.Header().Set("Content-Type", "video/mp4")
			_, _ = w.Write(externalTestMP4)
		}
	}))
	defer backend.Close()
	useExternalVideoBackend(t, s, backend.URL)

	invalid := []string{
		``,
		`null`,
		`[]`,
		`{}`,
		`{"prompt":"   "}`,
		`{"prompt":"` + strings.Repeat("a", externalVideoMaxPromptBytes+1) + `"}`,
		`{"prompt":"car","resolution":"1080p"}`,
		`{"prompt":"car","seed":-1}`,
		`{"prompt":"car","url":"https://example.com/video.mp4"}`,
		`{"prompt":"car","path":"/etc/passwd"}`,
		`{"prompt":"car","first_frame_image_id":"0123456789abcdef0123456789abcdef"}`,
		`{"prompt":"car"} {"prompt":"second"}`,
	}
	for _, raw := range invalid {
		if data, mimeType, err := s.apiVideo(context.Background(), json.RawMessage(raw), nil); err == nil || data != nil || mimeType != "" {
			t.Fatalf("invalid request accepted: %s", raw)
		}
	}
	if calls.Load() != 0 {
		t.Fatalf("invalid requests reached backend %d times", calls.Load())
	}

	failures := []string{
		`{"prompt":"backend failure"}`,
		`{"prompt":"invalid mp4"}`,
		`{"prompt":"unconfirmed 720p","resolution":"720p"}`,
	}
	for _, raw := range failures {
		if data, mimeType, err := s.apiVideo(context.Background(), json.RawMessage(raw), nil); err == nil || data != nil || mimeType != "" {
			t.Fatalf("failing generation succeeded: %s", raw)
		}
	}
	if calls.Load() != int32(len(failures)) {
		t.Fatalf("backend calls = %d, want %d", calls.Load(), len(failures))
	}
	usage, err := store.Usage(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if usage.Files != 0 || usage.Bytes != 0 {
		t.Fatalf("failed generations leaked temporary video: %+v", usage)
	}
}
