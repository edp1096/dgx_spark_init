package server

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"sparktalk/internal/llm"
	"sparktalk/internal/orchestrator"
)

func musicFixture(t *testing.T, worker http.HandlerFunc) (*Server, completionToolRegistry) {
	t.Helper()
	backend := httptest.NewServer(worker)
	t.Cleanup(backend.Close)
	s, _ := testImageServer(t)
	s.cfg.Runtime.Catalog = &orchestrator.Catalog{Components: []orchestrator.Component{{ID: "extra-music-ace", Endpoint: backend.URL}}}
	reg := completionToolRegistry{sessionID: "session", handlers: map[string]registeredToolHandler{}}
	s.registerMusicTool(&reg)
	return s, reg
}

func TestMusicToolOnlyOffersFlashAndRejectsInvalidRequestsBeforeWork(t *testing.T) {
	s, reg := musicFixture(t, func(w http.ResponseWriter, r *http.Request) {
		t.Error("invalid request reached worker")
		http.Error(w, "unexpected", http.StatusBadRequest)
	})
	if len(reg.definitions) != 1 || reg.definitions[0].Function.Name != "music_generate" {
		t.Fatal("missing music tool")
	}
	var schema struct {
		Properties map[string]struct {
			Enum      []string `json:"enum"`
			Minimum   int      `json:"minimum"`
			Maximum   int      `json:"maximum"`
			MaxLength int      `json:"maxLength"`
			Pattern   string   `json:"pattern"`
		} `json:"properties"`
	}
	if err := json.Unmarshal(reg.definitions[0].Function.Parameters, &schema); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(schema.Properties["model"].Enum, ","); got != "ace-music-v1-flash" {
		t.Fatal(got)
	}
	if d := schema.Properties["duration_seconds"]; d.Minimum != 1 || d.Maximum != 120 || schema.Properties["lyrics"].MaxLength != 4091 || schema.Properties["language"].Pattern == "" {
		t.Fatal("missing language, lyrics or duration bounds")
	}
	for _, model := range []string{"ace-turbo", "ace-xl", "heartmula"} {
		if _, err := s.generateMusic(context.Background(), musicRequest{Model: model, Prompt: "solo piano"}); err == nil {
			t.Error("removed model accepted", model)
		}
	}
	bpm := 301
	for _, request := range []musicRequest{
		{Prompt: "a"},
		{Prompt: "solo piano", Duration: -1},
		{Prompt: "solo piano", Duration: 121},
		{Prompt: "solo piano", BPM: &bpm},
		{Prompt: "solo piano", Seed: -1},
		{Prompt: "solo piano", Lyrics: "가사", Language: "ko-KR"},
		{Prompt: strings.Repeat("음", 2000), Lyrics: strings.Repeat("곡", 2097)},
	} {
		if _, err := s.generateMusic(context.Background(), request); err == nil {
			t.Error("invalid request accepted")
		}
	}
}

func TestMusicWAVLimitIncludesFullPCM24Master(t *testing.T) {
	const fullWAV = 120*48000*2*3 + 44
	if maxMusicWAVBytes < fullWAV || base64.StdEncoding.EncodedLen(maxMusicWAVBytes)+65536 > 48<<20 {
		t.Fatal("music attachment and base64 transport limits must cover 120 seconds of PCM24")
	}
}

func TestMusicFlashToolAndShortsBridge(t *testing.T) {
	requests := make(chan musicRequest, 4)
	s, reg := musicFixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" || r.URL.Path != "/v1/music/generate" {
			t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
		}
		var a musicRequest
		if err := json.NewDecoder(r.Body).Decode(&a); err != nil {
			t.Error(err)
			return
		}
		requests <- a
		data := []byte("RIFF0000WAVEfmt 1234567890")
		metadata := map[string]any{"model": a.Model, "config": "ACE-Music-V1-Flash", "backend": "ace-music", "instrumental": a.Lyrics == "", "duration_actual": a.Duration, "sha256": fmt.Sprintf("%x", sha256.Sum256(data))}
		_ = json.NewEncoder(w).Encode(map[string]any{"audio": base64.StdEncoding.EncodeToString(data), "mime_type": "audio/wav", "metadata": metadata})
	})
	for _, tc := range []struct {
		args string
		want musicRequest
	}{
		{`{"prompt":"solo piano"}`, musicRequest{Prompt: "solo piano", Duration: 30, Seed: 42}},
		{`{"prompt":"한국어 발라드","language":"KO","lyrics":"한 줄\n두 줄","seed":0,"duration_seconds":1,"bpm":100}`, musicRequest{Prompt: "한국어 발라드", Duration: 1, Seed: 0, Lyrics: "한 줄\n두 줄", Language: "ko"}},
	} {
		call := llm.ToolCall{Function: llm.FunctionCall{Name: "music_generate", Arguments: tc.args}}
		result, err := reg.execute(context.Background(), call, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		got := <-requests
		if got.Model != musicModelID || got.Duration != tc.want.Duration || got.Seed != tc.want.Seed || got.Prompt != tc.want.Prompt || got.Lyrics != tc.want.Lyrics || got.Language != tc.want.Language || (got.Language == "ko" && (got.BPM == nil || *got.BPM != 100)) {
			t.Errorf("wrong request: %+v", got)
		}
		if len(result.Attachments) != 1 || result.Attachments[0].MIME != "audio/wav" || !strings.Contains(result.Result, musicModelID) {
			t.Fatalf("missing Flash result: %+v", result)
		}
	}
	rec := httptest.NewRecorder()
	s.shortsAPI(rec, httptest.NewRequest("POST", "/api/shorts/music", strings.NewReader(`{"session_id":"session","music":{"prompt":"gentle piano","duration_seconds":120,"seed":42,"bpm":120}}`)))
	if rec.Code != 200 {
		t.Fatal(rec.Code, rec.Body.String())
	}
	got := <-requests
	if got.Model != musicModelID || got.Lyrics != "" || got.Language != "" || got.Duration != 120 || got.Seed != 42 || got.BPM == nil || *got.BPM != 120 {
		t.Errorf("wrong shorts request: %+v", got)
	}
	rec = httptest.NewRecorder()
	s.shortsAPI(rec, httptest.NewRequest("POST", "/api/shorts/music", strings.NewReader(`{"session_id":"session","music":{"prompt":"gentle piano","lyrics":"노래","language":"ko"}}`)))
	if rec.Code != http.StatusBadRequest || len(requests) != 0 {
		t.Fatalf("vocal short accepted: %d", rec.Code)
	}
}

func TestMusicFlashRejectsWrongWorkerOrVocalMode(t *testing.T) {
	var count atomic.Int32
	s, reg := musicFixture(t, func(w http.ResponseWriter, r *http.Request) {
		meta := map[string]any{"model": musicModelID, "backend": "ace-music", "config": "ACE-Music-V1-Flash", "instrumental": true}
		switch count.Add(1) {
		case 1:
			meta["model"] = "old-model"
		case 2:
			meta["backend"] = "other"
		case 3:
			meta["config"] = "other"
		case 4:
			meta["instrumental"] = false
		case 5:
			delete(meta, "instrumental")
		case 6:
			meta["sha256"] = strings.Repeat("0", 64)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"audio": "YWJj", "mime_type": "audio/wav", "metadata": meta})
	})
	for range 5 {
		if out, err := s.generateMusic(context.Background(), musicRequest{Prompt: "solo piano"}); err == nil || out.Audio != "" {
			t.Error("accepted wrong service or vocal mode")
		}
	}
	call := llm.ToolCall{Function: llm.FunctionCall{Name: "music_generate", Arguments: `{"prompt":"piano music"}`}}
	if result, err := reg.execute(context.Background(), call, nil, nil); err == nil || !strings.Contains(err.Error(), "해시") || len(result.Attachments) > 0 {
		t.Fatalf("altered audio attached: %+v, %v", result, err)
	}
}

func TestMusicQualityRejectionReachesShortsAndTool(t *testing.T) {
	const detail = "MUSIC_QUALITY_REJECTED Silent music"
	var n atomic.Int32
	s, reg := musicFixture(t, func(w http.ResponseWriter, r *http.Request) {
		n.Add(1)
		w.WriteHeader(http.StatusBadGateway)
		_ = json.NewEncoder(w).Encode(map[string]string{"detail": detail + "\nworker log"})
	})
	call := llm.ToolCall{Function: llm.FunctionCall{Name: "music_generate", Arguments: `{"prompt":"piano music"}`}}
	if result, err := reg.execute(context.Background(), call, nil, nil); err == nil || err.Error() != detail || len(result.Attachments) > 0 {
		t.Fatalf("tool rejection: %+v, %v", result, err)
	}
	rec := httptest.NewRecorder()
	s.shortsAPI(rec, httptest.NewRequest("POST", "/api/shorts/music", strings.NewReader(`{"session_id":"session","music":{"prompt":"instrumental music"}}`)))
	if rec.Code != http.StatusBadGateway || strings.TrimSpace(rec.Body.String()) != detail || n.Load() != 2 {
		t.Fatalf("bridge rejection: status %d, body %q, calls %d", rec.Code, rec.Body.String(), n.Load())
	}
}

func TestMusicToolProgress(t *testing.T) {
	var id atomic.Value
	_, reg := musicFixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "GET" {
			if r.URL.Path != "/v1/runtime/progress/"+fmt.Sprint(id.Load()) {
				t.Error("request mismatch")
			}
			fmt.Fprint(w, `{"next":1,"events":[{"kind":"music","stage":"vae","detail":"오디오 디코딩","step":71,"total":100}]}`)
			return
		}
		key := r.Header.Get("X-SparkTalk-Request-ID")
		if len(key) != 32 {
			t.Error("missing correlation id")
		}
		id.Store(key)
		http.Error(w, "test error", 502)
	})
	var seen []generationProgress
	call := llm.ToolCall{ID: "song", Function: llm.FunctionCall{Name: "music_generate", Arguments: `{"prompt":"piano music"}`}}
	_, err := reg.execute(context.Background(), call, nil, func(event string, data any) error {
		if event == "tool_output" {
			m := data.(map[string]any)
			if m["id"] != "song" {
				t.Error("wrong tool id")
			}
			seen = append(seen, m["progress"].(generationProgress))
		}
		return nil
	})
	if err == nil || len(seen) != 2 || seen[0].Stage != "preparing" || seen[1].Step == nil || *seen[1].Step != 71 {
		t.Fatalf("%v %+v", err, seen)
	}
}
