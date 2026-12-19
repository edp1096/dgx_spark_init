package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sparktalk/internal/config"
	"sparktalk/internal/orchestrator"
	"testing"
)

func TestMediaRuntimeUsesConfiguredService(t *testing.T) {
	calls := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if r.URL.RequestURI() != "/v1/runtime/yt-dlp?check=1" {
			t.Errorf("unexpected URL: %s", r.URL)
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"current":"test"}`))
	}))
	defer upstream.Close()
	s := &Server{cfg: config.Config{Extra: config.ExtraConfig{MediaEndpoint: upstream.URL}}}
	w := httptest.NewRecorder()
	s.mediaRuntime(w, httptest.NewRequest("GET", "/api/media/yt-dlp?check=1", nil))
	if w.Code != 200 || calls != 1 {
		t.Fatalf("response %d %s, calls %d", w.Code, w.Body.String(), calls)
	}
	r := httptest.NewRequest("POST", "http://local/api/media/yt-dlp/update", nil)
	r.Header.Set("Origin", "http://other")
	w = httptest.NewRecorder()
	s.mediaRuntime(w, r)
	if w.Code != 403 || calls != 1 {
		t.Fatalf("cross-origin mutation forwarded: %d", w.Code)
	}
}

func TestMediaStorageReadOnly(t *testing.T) {
	dir := t.TempDir()
	catalog, err := orchestrator.LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	host := catalog.Hosts["local"]
	host.DataDir = dir
	host.ModelCache = dir
	catalog.Hosts["local"] = host
	runtime, err := orchestrator.NewControllerWithCatalog(catalog)
	if err != nil {
		t.Fatal(err)
	}
	s := &Server{runtime: runtime}
	s.cfg.Runtime.Mode = "managed"
	s.cfg.Runtime.ActiveBundle = "qwen38fn_exl3"
	bin := filepath.Join(dir, "extra", "media", "bin")
	get := func() map[string]any {
		w := httptest.NewRecorder()
		s.mediaStorage(w, httptest.NewRequest("GET", "/api/media/yt-dlp/storage", nil))
		var d map[string]any
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &d) != nil {
			t.Fatal(w.Code)
		}
		return d
	}
	if d := get(); d["directory"] != bin || d["local"] != true {
		t.Fatal(d)
	}
	if _, err := os.Stat(bin); !os.IsNotExist(err) {
		t.Fatal("unexpected folder creation")
	}
	if err := os.MkdirAll(bin, 0700); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"yt-dlp", "yt-dlp.previous", "unrelated"} {
		if err := os.WriteFile(filepath.Join(bin, f), []byte("test"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	sizes := get()["sizes"].(map[string]any)
	if len(sizes) != 2 || sizes["yt-dlp"] != float64(4) || sizes["yt-dlp.previous"] != float64(4) {
		t.Fatal(sizes)
	}
	s.cfg.Runtime.Mode = "external"
	if d := get(); d["managed"] != false || d["directory"] != nil {
		t.Fatal(d)
	}
}
