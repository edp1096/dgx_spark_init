package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/jpeg"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sparktalk/internal/config"
	"sparktalk/internal/llm"
	"sparktalk/internal/orchestrator"
	"strings"
	"testing"
	"time"
)

func TestShortPhotoLive(t *testing.T) {
	if os.Getenv("TALK_TEST_SHORT_REFERENCE") != "1" {
		t.Skip("optional live reference check")
	}
	s, _ := testImageServer(t)
	s.cfg.Model.DefaultModel = "qwen38fn_exl3"
	s.llm = llm.New("http://127.0.0.1:18002", s.cfg.Model.DefaultModel, "", "qwen3.8-tensorfold")
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Second)
	defer cancel()
	for _, q := range []string{"theater backstage", "wooden stage", "wooden chair"} {
		p, status := s.chooseShortPhoto(ctx, q)
		t.Log(q, status, p.Page, len(p.JPEG))
		if len(p.JPEG) > 0 {
			return
		}
	}
	t.Fatal("no usable photo")
}

func TestShortFrameLive(t *testing.T) {
	if os.Getenv("TALK_TEST_SHORT_REFERENCE") != "1" {
		t.Skip("optional live frame check")
	}
	s, _ := testImageServer(t)
	s.cfg.Model.DefaultModel = "qwen38fn_exl3"
	s.cfg.Tools.Enabled = true
	s.cfg.Tools.MediaImportEnabled = true
	s.llm = llm.New("http://127.0.0.1:18002", s.cfg.Model.DefaultModel, "", "qwen3.8-tensorfold")
	s.cfg.Image = config.ImageConfig{Endpoint: "http://127.0.0.1:8730", Model: "qwen-image-2.1-uc-nvfp4", Mode: "reference", DefaultSize: "1024x1024", Timeout: "5m"}
	cat, _ := orchestrator.LoadCatalog()
	s.cfg.Runtime.Catalog = &cat
	s.cfg.Runtime.ActiveBundle = "qwen38fn_exl3"
	ctx, cancel := context.WithTimeout(context.Background(), 7*time.Minute)
	defer cancel()
	shots := []string{"Behind the curtain of a community theater, an adult volunteer in a navy shirt braces a tall wooden scenic flat with his shoulder and both hands. Its bottom edge rests on the floor. Warm work light, documentary photograph.", "Same volunteer in profile shifting the upright flat toward a rack, feet planted on the wooden floor, supporting its timber frame with both hands. Red curtains behind."}
	groups := s.planShotGroups(ctx, shots)
	for _, g := range groups {
		t.Log(g.Shots, g.Query, g.Look)
	}
	state := &productionRefs{groups: groups, photos: map[string]shortPhoto{}}
	job := strings.Repeat("a", 32)
	s.shortRefs.Store("session/"+job, state)
	for i, text := range shots {
		frame, report, e := s.generateShortFrame(ctx, shortsRequest{SessionID: "session", Shot: i + 1, JobID: job, Scene: &shortsScene{Visual: "image", ImagePrompt: text}})
		if e != nil {
			t.Fatal(e)
		}
		if dir := os.Getenv("TALK_TEST_FRAME_DIR"); dir != "" {
			f, err := s.media.Open(frame)
			if err != nil {
				t.Fatal(err)
			}
			raw, _ := io.ReadAll(f)
			f.Close()
			if err = os.WriteFile(filepath.Join(dir, fmt.Sprintf("shot-%d.jpg", i+1)), shortJPEG(raw, 512), 0600); err != nil {
				t.Fatal(err)
			}
		}
		t.Log("frame", i+1, report.Status, report.Query, report.Anchor, report.Reframed, frame.Size)
		if report.Source != nil {
			t.Log(report.Source.Page)
		}
		if report.Status == "text_fallback" || i == 1 && report.Anchor != 1 && !report.Reframed {
			t.Fatal("reference generation not used")
		}
	}
}

func TestShortPhotoLimits(t *testing.T) {
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 300, 200)), nil); err != nil {
		t.Fatal(err)
	}
	fetch := func(ctx context.Context, target string, limit int) ([]byte, string, string, error) {
		if strings.Contains(target, "?") {
			return []byte(`{"results":[{"id":"12345678-1234-1234-1234-123456789012","license":"cc0","foreign_landing_url":"https://example.org/1","thumbnail":"http://localhost/private"},{"id":"12345678-1234-1234-1234-123456789013","license":"by-nc","foreign_landing_url":"https://example.org/2"},{"id":"invalid","license":"cc0","foreign_landing_url":"https://example.org/3"}]}`), "", "", nil
		}
		if target != "https://api.openverse.org/v1/images/12345678-1234-1234-1234-123456789012/thumb/" {
			t.Errorf("unexpected URL %q", target)
		}
		return buf.Bytes(), "", "", nil
	}
	if got := searchShortPhotos(context.Background(), "garden path", fetch); len(got) != 1 || len(got[0].JPEG) == 0 {
		t.Fatal("photo filter")
	}
	for _, q := range []string{"https://private", "123", "a whole sentence with far too many words", "hello@example.org"} {
		if len(searchShortPhotos(context.Background(), q, fetch)) != 0 {
			t.Fatal(q)
		}
	}
}

func TestShortShotSimilarity(t *testing.T) {
	var a, b bytes.Buffer
	jpeg.Encode(&a, image.NewGray(image.Rect(0, 0, 140, 200)), nil)
	light := image.NewGray(image.Rect(0, 0, 140, 200))
	for i := range light.Pix {
		light.Pix[i] = 200
	}
	jpeg.Encode(&b, light, nil)
	if !similarShot(a.Bytes(), a.Bytes()) || similarShot(a.Bytes(), b.Bytes()) {
		t.Fatal("composition test")
	}
}

func TestShortReferenceJobScope(t *testing.T) {
	s, _ := testImageServer(t)
	id := strings.Repeat("a", 32)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/projects/" + id:
			json.NewEncoder(w).Encode(shortsJob{ID: id, SessionID: "session", Status: "running"})
		case "/v1/projects/" + id + "/files/storyboard.json":
			io.WriteString(w, `{"scenes":[{"image_prompt":"A bicycle outdoors"}]}`)
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			data, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"content": `{"groups":[{"shots":[1],"look":"blue bicycle","query":"bicycle"}]}`}}}})
			fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", data)
		default:
			http.NotFound(w, r)
		}
	}))
	defer worker.Close()
	cat, _ := orchestrator.LoadCatalog()
	for i, c := range cat.Components {
		if c.ID == "extra-shorts" {
			cat.Components[i].Endpoint = worker.URL
		}
	}
	s.cfg.Runtime.Catalog = &cat
	s.cfg.Model.DefaultModel = "mock"
	s.llm = llm.New(worker.URL, "mock", "")
	a := shortsRequest{SessionID: "session", JobID: id, Shot: 1}
	ctx := context.Background()
	state := s.shotContext(ctx, a)
	if state == nil || state.groups[0].Look != "blue bicycle" || state != s.shotContext(ctx, a) {
		t.Fatal("missing scoped references", state)
	}
	a.SessionID = "other"
	if s.shotContext(ctx, a) != nil {
		t.Fatal("references crossed sessions")
	}
	s.clearShortRefs("session/" + id)
	if _, ok := s.shortRefs.Load("session/" + id); ok {
		t.Fatal("cache not released")
	}
}
func TestShortPhotoFrameLive(t *testing.T) {
	if os.Getenv("TALK_TEST_SHORT_REFERENCE") != "1" {
		t.Skip("optional photo to frame check")
	}
	s, _ := testImageServer(t)
	s.cfg.Model.DefaultModel = "qwen38fn_exl3"
	s.cfg.Tools.Enabled = true
	s.cfg.Tools.MediaImportEnabled = true
	s.llm = llm.New("http://127.0.0.1:18002", s.cfg.Model.DefaultModel, "", "qwen3.8-tensorfold")
	s.cfg.Image = config.ImageConfig{Endpoint: "http://127.0.0.1:8730", Model: "qwen-image-2.1-uc-nvfp4", Mode: "reference", DefaultSize: "1024x1024", Timeout: "5m"}
	cat, _ := orchestrator.LoadCatalog()
	s.cfg.Runtime.Catalog = &cat
	s.cfg.Runtime.ActiveBundle = "qwen38fn_exl3"
	ctx, cancel := context.WithTimeout(context.Background(), 6*time.Minute)
	defer cancel()
	job := strings.Repeat("b", 32)
	state := &productionRefs{groups: []shotGroup{{Shots: []int{1}, Query: "park bench", backup: "wooden chair"}}, photos: map[string]shortPhoto{}}
	s.shortRefs.Store("session/"+job, state)
	visual := "image"
	if os.Getenv("TALK_TEST_SHORT_VIDEO") == "1" {
		visual = "video"
	}
	output, e := s.shortsAsset(ctx, shortsRequest{SessionID: "session", Shot: 1, JobID: job, Scene: &shortsScene{Visual: visual, ImagePrompt: "An empty wooden seat beside a quiet garden path, warm afternoon light, single view, realistic photograph. Leaves gently sway in the breeze."}})
	if e != nil {
		t.Fatal(e)
	}
	record := output.(map[string]any)
	if record["kind"] != visual {
		t.Fatal(record["kind"])
	}
	r := record["reference"].(referenceReport)
	t.Log("generated", visual, len(record["data"].(string)))
	if e != nil || r.Status != "reference" || r.Source == nil {
		t.Fatal(e, r)
	}
	t.Log(r.Status, r.Query, r.Source.Page)
}
