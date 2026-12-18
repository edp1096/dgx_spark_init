package asr

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"sparktalk/internal/config"
	"testing"
)

func TestShortsDiarizeAdmissionAndMultipart(t *testing.T) {
	input := []byte("test WAV bytes")
	admitted := false
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/audio/diarizations" || r.FormValue("mode") != "streaming" {
			t.Error("wrong diarization request")
		}
		f, _, err := r.FormFile("file")
		if err != nil {
			t.Error(err)
			return
		}
		defer f.Close()
		b, _ := io.ReadAll(f)
		if string(b) != string(input) {
			t.Error("lost audio")
		}
		io.WriteString(w, `{"segments":[{"speaker":2,"start":0,"end":1.2}]}`)
	}))
	defer server.Close()
	c := New(config.ASRConfig{Endpoint: server.URL}).WithAdmission(func(_ context.Context, n int64, diarize bool) error {
		admitted = n == int64(len(input)) && diarize
		return nil
	})
	segments, err := c.DiarizeWAV(context.Background(), input)
	if !admitted || err != nil || len(segments) != 1 || segments[0].Speaker != 2 {
		t.Fatal(admitted, segments, err)
	}
}
