package server

import (
	_ "embed"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"sparktalk/internal/db"
)

//go:embed series_tags.json
var seriesTags []byte

type seriesTag struct{ Audience, Tone, Subject string }

// Only the local catalog may assign provenance. Never trust a client supplied label.
type seriesReading struct {
	db.Topic
	Body string `json:"body,omitempty"`
}
type seriesLibrary struct {
	Stories    []seriesReading
	References []seriesReading
	bySource   map[string]seriesReading
}

func (s *Server) loadReadings() error {
	var lib seriesLibrary
	b, e := os.ReadFile(filepath.Join(s.seriesDir(), "readings.json"))
	if e != nil && !errors.Is(e, os.ErrNotExist) {
		return e
	}
	if e == nil {
		if e = json.Unmarshal(b, &lib); e != nil {
			return e
		}
	}
	lib.bySource = make(map[string]seriesReading)
	for _, items := range [][]seriesReading{lib.Stories, lib.References} {
		for _, item := range items {
			if item.Source == "" || item.Brief == "" || item.Title == "" || item.Subject == "" || item.Tone == "" || item.Audience == "" {
				return errors.New("쇼츠 자료 분류 누락")
			}
			if _, ok := lib.bySource[item.Source]; ok {
				return errors.New("쇼츠 자료 출처 키 중복")
			}
			lib.bySource[item.Source] = item
		}
	}
	var tags map[string]seriesTag
	if e = json.Unmarshal(seriesTags, &tags); e != nil {
		return e
	}
	var original []db.Topic
	if e = json.Unmarshal(seriesSeed, &original); e != nil {
		return e
	}
	healing, e := healingCatalog()
	if e != nil {
		return e
	}
	for _, h := range healing {
		original = append(original, h.topic())
	}
	for _, item := range original {
		tag, ok := tags[item.Title]
		if !ok {
			return errors.New("기본 쇼츠 분류 누락 · " + item.Title)
		}
		item.Audience, item.Tone, item.Subject = tag.Audience, tag.Tone, tag.Subject
		lib.bySource[item.Source] = seriesReading{Topic: item}
	}
	s.series.library = lib
	return nil
}
func (s *Server) reading(t db.Topic) (seriesReading, bool) {
	v, ok := s.series.library.bySource[t.Source]
	return v, ok && v.Title == t.Title && v.Brief == t.Brief && v.Category == t.Category
}
func (s *Server) references(w http.ResponseWriter, r *http.Request) {
	p := r.URL.Query()
	offset, _ := strconv.Atoi(p.Get("offset"))
	query := strings.ToLower(strings.TrimSpace(p.Get("keyword")))
	rows := []db.Topic{}
	n := 0
	for _, v := range s.series.library.References {
		if p.Get("audience") != "" && p.Get("audience") != v.Audience || p.Get("tone") != "" && p.Get("tone") != v.Tone || p.Get("subject") != "" && p.Get("subject") != v.Subject || p.Get("origin") != "" && p.Get("origin") != v.Category {
			continue
		}
		if query != "" && !strings.Contains(strings.ToLower(v.Title+" "+v.Brief+" "+v.Source), query) {
			continue
		}
		if n >= offset && len(rows) < 20 {
			rows = append(rows, v.Topic)
		}
		n++
	}
	writeJSON(w, 200, map[string]any{"total": n, "rows": rows})
}
