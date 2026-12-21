package server

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func externalRequest(t *testing.T, h http.Handler, method, path, body string, code int) *httptest.ResponseRecorder {
	t.Helper()
	w := httptest.NewRecorder()
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	h.ServeHTTP(w, r)
	if w.Code != code {
		t.Fatalf("%s %s got %d: %.250s", method, path, w.Code, w.Body.String())
	}
	return w
}
func externalWait(t *testing.T, h http.Handler, url string, want string) externalStatus {
	t.Helper()
	var st externalStatus
	for range 500 {
		w := externalRequest(t, h, "GET", url, "", 200)
		if err := json.Unmarshal(w.Body.Bytes(), &st); err != nil {
			t.Fatal(err)
		}
		if st.Status == want {
			return st
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("%+v", st)
	return st
}
func TestExternalJobsLifecycle(t *testing.T) {
	s := &Server{}
	h := http.NewServeMux()
	s.registerExternal(h)
	externalRequest(t, h, "POST", "/v1/music/loops", "{}", 400)
	externalRequest(t, h, "GET", "/v1/jobs/bogus", "", 404)
	body := `{"audio":"` + base64.StdEncoding.EncodeToString(externalTestWAV(3)) + `","end_seconds":2}`
	w := externalRequest(t, h, "POST", "/v1/music/loops", body, 202)
	url := w.Header().Get("Location")
	st := externalWait(t, h, url, "completed")
	if st.Progress != 100 || st.Result != url+"/content" {
		t.Fatal(st)
	}
	b := externalRequest(t, h, "GET", st.Result, "", 200)
	if b.Header().Get("Content-Type") != "audio/wav" || b.Body.Len() != 44+2*loopRate*loopFrame {
		t.Fatal(b.Body.Len())
	}
	externalRequest(t, h, "POST", url+"/retry", "", 409)
	s.external.expire(s.external.jobs[st.ID])
	externalRequest(t, h, "GET", st.Result, "", 404)
}
func TestExternalCancelAndRetry(t *testing.T) {
	s := &Server{}
	h := http.NewServeMux()
	s.registerExternal(h)
	enqueue := func(run externalRunner) string {
		w := httptest.NewRecorder()
		s.enqueueExternal(w, "test", json.RawMessage("{}"), run, nil)
		return w.Header().Get("Location")
	}
	a := enqueue(func(ctx context.Context, _ json.RawMessage, p func(string, int)) ([]byte, string, error) {
		p("waiting", 42)
		<-ctx.Done()
		return nil, "", ctx.Err()
	})
	b := enqueue(func(context.Context, json.RawMessage, func(string, int)) ([]byte, string, error) {
		return nil, "", errors.New("bad")
	})
	externalWait(t, h, a, "running")
	externalWait(t, h, b, "queued")
	externalRequest(t, h, "GET", a+"/content", "", 409)
	externalRequest(t, h, "DELETE", b, "", 200)
	externalWait(t, h, b, "cancelled")
	externalRequest(t, h, "POST", a+"/cancel", "", 200)
	externalWait(t, h, a, "cancelled")
	retry := externalRequest(t, h, "POST", b+"/retry", "", 202).Header().Get("Location")
	if retry == b || externalWait(t, h, retry, "failed").Error != "bad" {
		t.Fatal(retry)
	}
}

func TestExternalDirectDisconnect(t *testing.T) {
	s := &Server{}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	started, done := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(done)
		s.enqueueExternal(httptest.NewRecorder(), "test", nil, func(ctx context.Context, _ json.RawMessage, _ func(string, int)) ([]byte, string, error) {
			close(started)
			<-ctx.Done()
			return nil, "", ctx.Err()
		}, ctx)
	}()
	<-started
	queued, stop := context.WithCancel(context.Background())
	stop()
	s.enqueueExternal(httptest.NewRecorder(), "test", nil, func(context.Context, json.RawMessage, func(string, int)) ([]byte, string, error) {
		t.Error("cancelled job executed")
		return nil, "", nil
	}, queued)
	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("request blocked")
	}
	deadline, release := context.WithTimeout(context.Background(), time.Second)
	defer release()
	if err := s.tasks.Wait(deadline); err != nil {
		t.Fatal(err)
	}
	s.external.mu.Lock()
	defer s.external.mu.Unlock()
	if len(s.external.jobs) != 0 || len(s.external.pending) != 0 {
		t.Fatal("cancelled job retained")
	}
}
func TestExternalDirectErrors(t *testing.T) {
	s := &Server{}
	h := http.NewServeMux()
	s.registerExternal(h)
	for _, v := range []string{"true", "null", `"false"`} {
		externalRequest(t, h, "POST", "/v1/music/loops", `{"audio":"invalid","stream":`+v+`}`, 400)
	}
	w := externalRequest(t, h, "POST", "/v1/music/loops", `{"audio":"invalid","stream":false}`, 502)
	if w.Header().Get("Content-Disposition") != "" || !json.Valid(w.Body.Bytes()) {
		t.Fatal("expected JSON error")
	}
}
