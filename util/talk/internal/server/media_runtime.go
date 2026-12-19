package server

import (
	"context"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

func (s *Server) mediaRuntime(w http.ResponseWriter, r *http.Request) {
	path := "/v1/runtime/yt-dlp"
	if r.Method == http.MethodGet {
		if r.URL.Query().Get("check") == "1" {
			path += "?check=1"
		}
	} else if r.Method == http.MethodPost {
		if origin := r.Header.Get("Origin"); origin != "" {
			u, e := url.Parse(origin)
			if e != nil || u.Host != r.Host {
				http.Error(w, "cross-origin update rejected", 403)
				return
			}
		}
		switch strings.TrimPrefix(r.URL.Path, "/api/media/yt-dlp/") {
		case "update":
			path += "/update"
		case "rollback":
			path += "/rollback"
		default:
			http.NotFound(w, r)
			return
		}
	} else {
		methodNotAllowed(w)
		return
	}
	cfg, _ := s.snapshot()
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Minute)
	defer cancel()
	release, err := s.acquireWorkload(ctx, "extra-media")
	if err != nil {
		http.Error(w, err.Error(), 503)
		return
	}
	completed := false
	defer func() {
		if !completed {
			cancel()
		}
		_ = release()
	}()
	req, err := http.NewRequestWithContext(ctx, r.Method, strings.TrimRight(cfg.SupportEndpoint("media"), "/")+path, nil)
	if err != nil {
		http.Error(w, err.Error(), 502)
		return
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		http.Error(w, err.Error(), 502)
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode == 404 {
		http.Error(w, "현재 미디어 서비스가 yt-dlp 업데이트 API를 제공하지 않습니다. 미디어 서비스를 갱신하세요.", 502)
		return
	}
	data, readErr := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	resp.Body.Close()
	finishWorkload(release, &readErr)
	if readErr != nil {
		http.Error(w, readErr.Error(), 502)
		return
	}
	completed = true
	w.Header().Set("Content-Type", resp.Header.Get("Content-Type"))
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(resp.StatusCode)
	w.Write(data)
}

// The settings dialog must not acquire a GPU workload or run a downloaded
// binary just to show the storage location. Only inspect the two known files.
func (s *Server) mediaStorage(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	cfg, _ := s.snapshot()
	if cfg.Runtime.Mode != "managed" || s.runtime == nil {
		writeJSON(w, 200, map[string]any{"managed": false})
		return
	}
	bundle := cfg.Runtime.ActiveBundle
	if bundle == "" {
		bundle = cfg.Runtime.Bundle
	}
	host, dir, local := s.runtime.MediaBinPath(bundle)
	if dir == "" {
		writeJSON(w, 200, map[string]any{"managed": false})
		return
	}
	out := map[string]any{"managed": true, "host": host, "directory": dir, "local": local}
	if local {
		sizes := map[string]int64{}
		for _, name := range []string{"yt-dlp", "yt-dlp.previous"} {
			info, err := os.Lstat(filepath.Join(dir, name))
			if os.IsNotExist(err) {
				continue
			}
			if err != nil || !info.Mode().IsRegular() {
				out["unavailable"] = true
				continue
			}
			sizes[name] = info.Size()
		}
		out["sizes"] = sizes
	}
	writeJSON(w, 200, out)
}
