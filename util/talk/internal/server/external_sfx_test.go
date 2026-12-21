package server

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"sparktalk/internal/orchestrator"
)

const sfxRoute = "/v1/sfx/generations"

func externalSFXServer(t *testing.T, worker http.HandlerFunc) (*Server, http.Handler) {
	t.Helper()
	s := externalMusicTestServer(t, worker)
	s.cfg.Runtime.Catalog.Components[0].ID = "extra-sfx"
	s.cfg.Runtime.Bundle = "test"
	s.cfg.Runtime.Catalog.Bundles = []orchestrator.Bundle{{ID: "test", Components: []string{"extra-sfx"}}}
	h := http.NewServeMux()
	s.registerExternal(h)
	return s, h
}

func TestExternalSFXDirectAndJob(t *testing.T) {
	wav := make([]byte, 44+4410*4)
	copy(wav, "RIFF....WAVEfmt ")
	copy(wav[36:], "data")
	le := binary.LittleEndian
	le.PutUint32(wav[4:], uint32(len(wav)-8))
	le.PutUint32(wav[16:], 16)
	le.PutUint16(wav[20:], 1)
	le.PutUint16(wav[22:], 2)
	le.PutUint32(wav[24:], 44100)
	le.PutUint32(wav[28:], 176400)
	le.PutUint16(wav[32:], 4)
	le.PutUint16(wav[34:], 16)
	le.PutUint32(wav[40:], uint32(len(wav)-44))
	s, h := externalSFXServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "GET" {
			writeJSON(w, 200, map[string]any{"next": 0})
			return
		}
		if r.Method != "POST" || r.URL.Path != "/v1/sfx/generate" || len(r.Header.Get("X-SparkTalk-Request-ID")) != 32 {
			t.Errorf("worker request %v", r)
		}
		var got sfxRequest
		dec := json.NewDecoder(r.Body)
		dec.DisallowUnknownFields()
		if err := dec.Decode(&got); err != nil {
			t.Error(err)
		}
		want := sfxRequest{Model: "stable-audio-3-medium", Prompt: "click", Duration: 0.1, Seed: 0}
		if got != want {
			t.Errorf("got %+v", got)
		}
		w.Header().Set("Content-Type", "audio/wav")
		w.Write(wav)
	})
	const input = `{"prompt":"click","duration_seconds":0.1,"seed":0`
	direct := externalRequest(t, h, "POST", sfxRoute, input+`,"stream":false}`, 200)
	queued := externalRequest(t, h, "POST", sfxRoute, input+"}", 202)
	job := externalWait(t, h, queued.Header().Get("Location"), "completed")
	defer s.external.expire(s.external.jobs[job.ID])
	if job.Kind != "sfx/generations" || job.Progress != 100 {
		t.Fatal(job)
	}
	result := externalRequest(t, h, "GET", job.Result, "", 200)
	for _, res := range []*http.Response{direct.Result(), result.Result()} {
		data, _ := io.ReadAll(res.Body)
		res.Body.Close()
		if !bytes.Equal(data, wav) || res.Header.Get("Content-Type") != "audio/wav" || !strings.Contains(res.Header.Get("Content-Disposition"), ".wav") {
			t.Fatal(res.Header)
		}
	}
}

func TestExternalSFXProgressAndCancel(t *testing.T) {
	cancelled := make(chan struct{})
	id := make(chan string, 1)
	_, h := externalSFXServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "GET" {
			select {
			case token := <-id:
				if r.URL.Path != "/v1/runtime/progress/"+token || r.URL.Query().Get("after") != "0" {
					t.Errorf("progress URL %s", r.URL)
				}
				io.WriteString(w, `{"events":[{"kind":"sfx","stage":"sample","step":1,"total":5}],"next":1}`)
			default:
				writeJSON(w, 200, map[string]any{"next": 1})
			}
			return
		}
		var a sfxRequest
		if err := json.NewDecoder(r.Body).Decode(&a); err != nil || a.Duration != 3 || a.Seed != 42 {
			t.Errorf("defaults %+v %v", a, err)
		}
		id <- r.Header.Get("X-SparkTalk-Request-ID")
		select {
		case <-r.Context().Done():
			close(cancelled)
		case <-time.After(6 * time.Second):
			t.Error("worker not cancelled")
		}
	})
	url := externalRequest(t, h, "POST", sfxRoute, `{"prompt":"rain"}`, 202).Header().Get("Location")
	for deadline := time.Now().Add(4 * time.Second); ; time.Sleep(20 * time.Millisecond) {
		job := externalWait(t, h, url, "running")
		if job.Progress == 19 && strings.Contains(job.Stage, "1/5") {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal(job)
		}
	}
	externalRequest(t, h, "POST", url+"/cancel", "", 200)
	externalWait(t, h, url, "cancelled")
	select {
	case <-cancelled:
	case <-time.After(time.Second):
		t.Fatal("worker still running")
	}
}

func TestExternalSFXValidation(t *testing.T) {
	_, h := externalSFXServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "GET" {
			return
		}
		var req sfxRequest
		json.NewDecoder(r.Body).Decode(&req)
		if req.Prompt == "broken" {
			w.Header().Set("Content-Type", "audio/wav")
			w.Write(externalTestWAV(1))
			return
		}
		writeJSON(w, 503, map[string]string{"detail": "offline"})
	})
	for _, raw := range []string{`{}`, `{"prompt":" "}`, `{"prompt":"` + strings.Repeat("한", 1001) + `"}`, `{"prompt":"x","seed":-1}`, `{"prompt":"x","seed":2147483648}`, `{"prompt":"x","duration_seconds":0}`, `{"prompt":"x","duration_seconds":120.1}`, `{"prompt":"x","model":"other"}`, `{"prompt":"x","unknown":true}`, `{"prompt":"x","stream":true}`} {
		externalRequest(t, h, "POST", sfxRoute, raw, 400)
	}
	externalRequest(t, h, "POST", sfxRoute, `{"prompt":"broken","stream":false}`, 502)
	bad := externalRequest(t, h, "POST", sfxRoute, `{"prompt":"rain","stream":false}`, 502)
	if !strings.Contains(bad.Body.String(), "offline") {
		t.Fatal(bad.Body.String())
	}
}

func TestExternalSFXRequiresOptIn(t *testing.T) {
	s, h := externalSFXServer(t, func(w http.ResponseWriter, r *http.Request) {
		t.Error("disabled worker received a request")
	})
	s.cfg.Runtime.Catalog.Bundles[0].Components = nil
	res := externalRequest(t, h, "POST", sfxRoute, `{"prompt":"click","stream":false}`, 502)
	if !strings.Contains(res.Body.String(), "효과음") {
		t.Fatal(res.Body.String())
	}
}
