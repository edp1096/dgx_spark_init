package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

func (s *Server) extractionAPI(w http.ResponseWriter, r *http.Request) {
	session := r.URL.Query().Get("session_id")
	if session == "" {
		http.Error(w, "session_id is required", 400)
		return
	}
	if _, err := s.db.Session(session); err != nil {
		http.Error(w, "session not found", 404)
		return
	}
	parts := strings.Split(strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/document-extractions"), "/"), "/")
	if parts[0] == "" && r.Method == http.MethodGet {
		jobs, err := s.db.Extractions(session, false)
		if err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		views := []map[string]any{}
		for _, j := range jobs {
			views = append(views, extractionView(j))
		}
		writeJSON(w, 200, views)
		return
	}
	if len(parts) == 2 && parts[1] == "document.zip" && r.Method == http.MethodGet {
		job, err := s.db.Extraction(session, parts[0])
		if err != nil {
			http.Error(w, "job not found", 404)
			return
		}
		response, err := s.extractionRequest(r.Context(), job, http.MethodGet, "/document.zip", nil)
		if err != nil {
			http.Error(w, err.Error(), 502)
			return
		}
		defer response.Body.Close()
		w.Header().Set("Content-Type", "application/zip")
		w.Header().Set("Content-Disposition", `attachment; filename="digitized-document.zip"`)
		if size := response.Header.Get("Content-Length"); size != "" {
			w.Header().Set("Content-Length", size)
		}
		_, _ = io.Copy(w, response.Body)
		return
	}
	var a extractionStart
	ctx := r.Context()
	if r.Method == http.MethodGet && len(parts) == 1 && parts[0] != "" {
		a.Action = "status"
		a.ID = parts[0]
	} else if r.Method == http.MethodPost {
		var input struct {
			extractionStart
			Instructions string `json:"instructions"`
		}
		decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, 32<<10))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&input); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		if decoder.Decode(&struct{}{}) != io.EOF {
			http.Error(w, "expected one JSON object", 400)
			return
		}
		a = input.extractionStart
		if parts[0] != "" {
			a.ID = parts[0]
		}
		if len(parts) == 2 {
			a.Action = parts[1]
		}
		ctx = context.WithValue(ctx, sessionTitleRequestKey{}, input.Instructions)
	} else {
		methodNotAllowed(w)
		return
	}
	job, err := s.extractionAction(ctx, session, a)
	if err != nil {
		http.Error(w, fmt.Sprint(err), 400)
		return
	}
	writeJSON(w, 200, extractionView(job))
}
