package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sparktalk/internal/orchestrator"
	"strings"
	"testing"
)

func TestExternalShorts(t *testing.T) {
	id := "abcdef0123456789abcdef0123456789"
	s, _ := testImageServer(t)
	session := make(chan string, 1)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.Write([]byte(`{"status":"ok"}`))
		case "/v1/projects":
			var a shortsRequest
			if json.NewDecoder(r.Body).Decode(&a) != nil || !strings.HasPrefix(a.SessionID, "api-") || a.DurationSeconds != 60 || !a.BGM || a.NarrationEnabled == nil || *a.NarrationEnabled {
				t.Error("bad project")
			}
			if _, ok := s.external.callbacks.Load(a.SessionID); !ok {
				t.Error("missing callback")
			}
			session <- a.SessionID
			json.NewEncoder(w).Encode(shortsJob{ID: id, SessionID: a.SessionID, Status: "completed", OutputReady: true})
		case "/v1/projects/" + id + "/files/final.mp4":
			w.Write([]byte("0000ftypisom"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer worker.Close()
	cat, _ := orchestrator.LoadCatalog()
	for i := range cat.Components {
		if cat.Components[i].ID == "extra-shorts" {
			cat.Components[i].Endpoint = worker.URL
			cat.Components[i].HealthURL = worker.URL + "/health"
			cat.Components[i].Controller = "external"
			cat.Components[i].AutoAddress = false
		}
	}
	runtime, err := orchestrator.NewControllerWithCatalog(cat)
	if err != nil {
		t.Fatal(err)
	}
	defer runtime.Close()
	s.runtime = runtime
	s.cfg.Runtime.Mode = "managed"
	s.cfg.Runtime.ActiveBundle = "qwen38fn_exl3"
	s.cfg.Runtime.Catalog = &cat

	b, m, err := s.apiShorts(context.Background(), json.RawMessage(`{"brief":"도시의 새벽","narration_enabled":false}`), func(string, int) {})
	if err != nil || len(b) != 12 || m != "video/mp4" {
		t.Fatal(err, m)
	}
	key := <-session
	if _, ok := s.external.callbacks.Load(key); ok {
		t.Fatal("callback retained")
	}
	externalRequest(t, http.HandlerFunc(s.shortsAPI), "POST", "/api/shorts/plan", `{"session_id":"`+key+`"}`, 404)
}
