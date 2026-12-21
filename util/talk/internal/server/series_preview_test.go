package server

import (
	"encoding/binary"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSeriesPreviewArtifacts(t *testing.T) {
	s := testSeries(t)
	job := strings.Repeat("a", 32)
	root := filepath.Join(s.cfg.Runtime.DataDir, "shorts", job)
	for _, dir := range []string{root, s.seriesDir()} {
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
	}
	if err := ytWrite(s.seriesFile(1)+".job.json", seriesReceipt{ID: job, Session: "api-test"}); err != nil {
		t.Fatal(err)
	}
	write := func(name, body string) {
		if err := os.WriteFile(filepath.Join(root, name), []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("storyboard.json", `{"music":{"enabled":true},"scenes":[{"narration":"첫 장면"},{"narration":"새 문장"}]}`)
	get := func(path string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		r := httptest.NewRequest("GET", path, nil)
		if strings.Contains(path, ".wav") {
			r.Header.Set("Range", "bytes=0-3")
		}
		s.seriesPreviewAPI(w, r)
		return w
	}
	const base = "/api/series/preview/1"
	preview := func() seriesPreview {
		var v seriesPreview
		w := get(base)
		if err := json.Unmarshal(w.Body.Bytes(), &v); err != nil || len(v.Scenes) != 2 {
			t.Fatal(w.Body.String())
		}
		return v
	}
	if preview().Scenes[0].Audio != "" {
		t.Fatal("early audio")
	}
	write("speech.json", `{"items":[{"text":"[차분하게] 첫 장면"},{"text":"이전 문장"}]}`)
	wav := make([]byte, 72)
	copy(wav, "RIFF")
	binary.LittleEndian.PutUint32(wav[4:], 64)
	copy(wav[8:], "WAVE")
	for _, name := range []string{"voice-0.wav", "voice-1.wav", "narration.wav", "bgm.wav"} {
		write(name, string(wav))
	}
	v := preview()
	if v.Scenes[1].Audio != "" || v.Narration != "" || v.Music == "" || v.Scenes[0].Audio == "" {
		t.Fatal(v)
	}
	if res := get(v.Scenes[0].Audio); res.Code != 206 || res.Body.String() != "RIFF" {
		t.Fatal(res.Code)
	}
	write("voice-0.wav", string(wav[:50]))
	if preview().Scenes[0].Audio != "" {
		t.Fatal("partial file")
	}
	for _, path := range []string{base + "/speech.json", base + "/../worker.log", base + "/voice-0-raw.wav", base + "/bgm.wav?v=old"} {
		if get(path).Code != 404 {
			t.Fatal(path)
		}
	}
}

func TestSeriesPreviewLocalReadOnly(t *testing.T) {
	dir := os.Getenv("SPARKTALK_TEST_SERIES_LOCAL")
	if dir == "" {
		t.Skip("optional local artifact check")
	}
	s := testSeries(t)
	s.cfg.Server.Database = filepath.Join(dir, "sparktalk.db")
	home := os.Getenv("SPARKTALK_TEST_HOME")
	s.cfg.Runtime.DataDir = filepath.Join(home, ".local/share/sparktalk")
	w := httptest.NewRecorder()
	s.seriesPreviewAPI(w, httptest.NewRequest("GET", "/api/series/preview/"+os.Getenv("SPARKTALK_TEST_TOPIC"), nil))
	var v seriesPreview
	if json.Unmarshal(w.Body.Bytes(), &v) != nil || len(v.Scenes) == 0 {
		t.Fatal(w.Code)
	}
	n := 0
	for _, item := range v.Scenes {
		if item.Audio == "" {
			continue
		}
		w = httptest.NewRecorder()
		s.seriesPreviewAPI(w, httptest.NewRequest("GET", item.Audio, nil))
		if w.Code != 200 || w.Body.Len() <= 44 {
			t.Fatal(w.Code)
		}
		n++
	}
	t.Logf("%d scenes, %d playable", len(v.Scenes), n)
	if n == 0 {
		t.Fatal("no audio")
	}
}
