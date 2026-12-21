package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"sparktalk/internal/config"
	"sparktalk/internal/orchestrator"
)

func externalMusicTestServer(t *testing.T, worker http.HandlerFunc) *Server {
	t.Helper()
	backend := httptest.NewServer(worker)
	t.Cleanup(backend.Close)
	return &Server{cfg: config.Config{Runtime: config.RuntimeConfig{
		Mode: "managed",
		Catalog: &orchestrator.Catalog{Components: []orchestrator.Component{
			{ID: "extra-music-ace", Endpoint: backend.URL},
		}},
	}}}
}

func externalTestWAV(seconds int) []byte {
	raw := make([]byte, 44+seconds*loopRate*loopFrame)
	copy(raw, "RIFF....WAVEfmt ")
	le := binary.LittleEndian
	le.PutUint32(raw[4:], uint32(len(raw)-8))
	le.PutUint32(raw[16:], 16)
	le.PutUint16(raw[20:], 1)
	le.PutUint16(raw[22:], 2)
	le.PutUint32(raw[24:], loopRate)
	le.PutUint32(raw[28:], loopRate*loopFrame)
	le.PutUint16(raw[32:], 6)
	le.PutUint16(raw[34:], 24)
	copy(raw[36:], "data")
	le.PutUint32(raw[40:], uint32(len(raw)-44))
	for i := 44; i < len(raw); i += 3 {
		raw[i+2] = byte(12 + i%16)
	}
	return raw
}

func TestExternalMusicGeneratesValidatedWAVWithoutSession(t *testing.T) {
	wav := externalTestWAV(1)
	var got musicRequest
	s := externalMusicTestServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "GET" {
			writeJSON(w, 200, map[string]any{"events": []any{}, "next": 0})
			return
		}
		if r.Method != "POST" || r.URL.Path != "/v1/music/generate" {
			t.Errorf("unexpected worker request %s %s", r.Method, r.URL.Path)
			http.Error(w, "unexpected", http.StatusNotFound)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Error(err)
			return
		}
		metadata := map[string]any{
			"model": musicModelID, "backend": "ace-music", "config": "ACE-Music-V1-Flash",
			"instrumental": true, "sha256": fmt.Sprintf("%x", sha256.Sum256(wav)),
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"audio": base64.StdEncoding.EncodeToString(wav), "mime_type": "audio/wav", "metadata": metadata,
		})
	})
	h := http.NewServeMux()
	s.registerExternal(h)
	direct := externalRequest(t, h, "POST", "/v1/music/generations", `{"prompt":"calm solo piano","duration_seconds":12,"seed":7,"stream":false}`, 200)
	if !bytes.Equal(direct.Body.Bytes(), wav) || direct.Header().Get("Content-Type") != "audio/wav" || direct.Header().Get("Location") != "" || !strings.Contains(direct.Header().Get("Content-Disposition"), ".wav") {
		t.Fatal(direct.Header())
	}
	var stages []string
	out, mime, err := s.apiMusic(context.Background(), json.RawMessage(`{"prompt":"calm solo piano","duration_seconds":12,"seed":7}`), func(stage string, pct int) {
		stages = append(stages, fmt.Sprintf("%s:%d", stage, pct))
	})
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(out, wav) || mime != "audio/wav" {
		t.Fatalf("mime=%q bytes=%d", mime, len(out))
	}
	if got.Model != musicModelID || got.Prompt != "calm solo piano" || got.Duration != 12 || got.Seed != 7 || got.Lyrics != "" || got.Language != "" {
		t.Fatalf("wrong worker request: %+v", got)
	}
	if len(stages) == 0 || stages[len(stages)-1] != "completed:100" {
		t.Fatalf("missing progress: %v", stages)
	}
}

func TestExternalMusicRejectsInvalidInputAndBadWorkerWAV(t *testing.T) {
	var calls atomic.Int32
	s := externalMusicTestServer(t, func(w http.ResponseWriter, r *http.Request) {
		metadata := map[string]any{"model": musicModelID, "backend": "ace-music", "config": "ACE-Music-V1-Flash", "instrumental": true}
		audio := "YWJj"
		switch calls.Add(1) {
		case 1:
			metadata["sha256"] = fmt.Sprintf("%x", sha256.Sum256([]byte("abc")))
		case 2:
			metadata["sha256"] = "wrong"
		default:
			audio = "!!!"
			metadata["sha256"] = strings.Repeat("0", 64)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"audio": audio, "mime_type": "audio/wav", "metadata": metadata})
	})
	for _, raw := range []string{``, `not-json`, `{"prompt":"calm piano","unknown":true}`, `{"prompt":"a"}`, `{"prompt":"calm piano","duration_seconds":121}`} {
		if out, mime, err := s.apiMusic(context.Background(), json.RawMessage(raw), nil); err == nil || out != nil || mime != "" {
			t.Errorf("invalid request accepted: %s", raw)
		}
	}
	if calls.Load() != 0 {
		t.Fatalf("invalid requests reached worker %d times", calls.Load())
	}
	// Matching hash alone is insufficient for invalid audio.
	if _, _, err := s.apiMusic(context.Background(), json.RawMessage(`{"prompt":"calm piano"}`), nil); err == nil {
		t.Fatal("non-WAV accepted")
	}
	// Mismatched metadata hash.
	if _, _, err := s.apiMusic(context.Background(), json.RawMessage(`{"prompt":"calm piano"}`), nil); err == nil {
		t.Fatal("hash mismatch accepted")
	}
	// Invalid base64 audio.
	if _, _, err := s.apiMusic(context.Background(), json.RawMessage(`{"prompt":"calm piano"}`), nil); err == nil {
		t.Fatal("invalid base64 accepted")
	}
}

func TestExternalLoopEditsInlineWAVWithoutSession(t *testing.T) {
	s := &Server{}
	raw := externalTestWAV(3)
	body, _ := json.Marshal(map[string]any{"audio": base64.StdEncoding.EncodeToString(raw), "start_seconds": 0.5, "end_seconds": 2.0, "crossfade_ms": 80})
	want, _, err := loopWAV(raw, loopArgs{Start: 0.5, End: 2.0, Fade: 80})
	if err != nil {
		t.Fatal(err)
	}
	out, mime, err := s.apiLoop(context.Background(), body, nil)
	if err != nil {
		t.Fatal(err)
	}
	if mime != "audio/wav" || !bytes.Equal(out, want) || len(out) != 44+int(1.5*loopRate)*loopFrame {
		t.Fatalf("mime=%q bytes=%d want=%d", mime, len(out), len(want))
	}
	if binary.LittleEndian.Uint32(out[40:]) != uint32(len(out)-44) || binary.LittleEndian.Uint32(out[4:]) != uint32(len(out)-8) {
		t.Fatal("loop WAV headers were not updated")
	}
}

func TestExternalLoopRejectsMalformedRequests(t *testing.T) {
	s := &Server{}
	raw := externalTestWAV(2)
	valid := base64.StdEncoding.EncodeToString(raw)
	var stages []string
	body, _ := json.Marshal(map[string]any{"audio": valid, "start_seconds": 0, "end_seconds": 1.5, "crossfade_ms": 80})
	if out, mime, err := s.apiLoop(context.Background(), body, func(stage string, pct int) { stages = append(stages, stage) }); err != nil || mime != "audio/wav" || len(out) != 44+int(1.5*loopRate)*loopFrame {
		t.Fatalf("valid loop failed: mime=%q err=%v", mime, err)
	}
	if len(stages) == 0 || stages[len(stages)-1] != "completed" {
		t.Fatalf("missing loop progress: %v", stages)
	}
	cases := []json.RawMessage{
		json.RawMessage(`{}`),
		json.RawMessage(`{"audio":"` + valid + `","unknown":1}`),
		json.RawMessage(`{"audio":"not-base64!"}`),
		json.RawMessage(`{"audio":"` + base64.StdEncoding.EncodeToString([]byte("RIFFshort")) + `"}`),
		json.RawMessage(`{"audio":"` + valid + `","start_seconds":1.5,"end_seconds":1.6}`),
		json.RawMessage(`{"audio":"` + valid + `","start_seconds":0,"end_seconds":10}`),
		json.RawMessage(`{"audio":"` + valid + `","crossfade_ms":999}`),
	}
	for _, raw := range cases {
		if out, mime, err := s.apiLoop(context.Background(), raw, nil); err == nil || out != nil || mime != "" {
			t.Errorf("malformed loop accepted: %s", raw)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := s.apiLoop(ctx, body, nil); err == nil {
		t.Fatal("canceled context accepted")
	}
}
