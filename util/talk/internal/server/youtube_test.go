package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sparktalk/internal/db"
	"strings"
	"testing"
	"time"
)

func TestYouTubeApproval(t *testing.T) {
	s, _ := testImageServer(t)
	s.cfg.Runtime.DataDir = t.TempDir()
	item, err := s.media.SaveReader(bytes.NewReader(importTestVideo), "short.mp4", "video/mp4", 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = s.db.AddMessage("session", "assistant", "video", "", nil, []db.Attachment{item}); err != nil {
		t.Fatal(err)
	}
	s.youtube.client = ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Path {
		case "/token":
			return ytOAuthResponse(200, `{"access_token":"AT","refresh_token":"RT","expires_in":3600}`), nil
		case "/youtube/v3/channels":
			if r.URL.Query().Get("part") != "id,snippet" {
				t.Error("missing snippet")
			}
			return ytOAuthResponse(200, `{"items":[{"id":"chan","snippet":{"title":"Channel"}}]}`), nil
		case "/upload/youtube/v3/videos":
			res := ytOAuthResponse(200, "")
			res.Header.Set("Location", "https://www.googleapis.com/resume")
			return res, nil
		case "/resume":
			b, _ := io.ReadAll(r.Body)
			if !bytes.Equal(b, importTestVideo) {
				t.Error("wrong file")
			}
			return ytOAuthResponse(201, `{"id":"abc"}`), nil
		default:
			t.Errorf("unexpected path %s", r.URL.Path)
			return ytOAuthResponse(403, ""), nil
		}
	})
	var cookie *http.Cookie
	call := func(op string, body any, code int) *httptest.ResponseRecorder {
		t.Helper()
		data, _ := json.Marshal(body)
		method := "POST"
		if strings.HasPrefix(op, "callback") {
			method = "GET"
		}
		r := httptest.NewRequest(method, "http://localhost:8585/api/youtube/"+op, bytes.NewReader(data))
		r.Header.Set("Origin", "http://localhost:8585")
		r.Header.Set("X-Talk-YouTube", "1")
		if cookie != nil {
			r.AddCookie(cookie)
		}
		w := httptest.NewRecorder()
		s.youtubeAPI(w, r)
		if w.Code != code || strings.Contains(w.Body.String(), "secret-key") {
			t.Fatal(op, w.Code, w.Body.String())
		}
		return w
	}
	w := call("connect", map[string]string{"ID": "test.apps.googleusercontent.com", "Secret": "secret-key"}, 200)
	cookie = w.Result().Cookies()[0]
	var result map[string]string
	json.Unmarshal(w.Body.Bytes(), &result)
	u, _ := url.Parse(result["url"])
	call("callback?code=test&state=x", nil, 403)
	cb := "callback?code=test&state=" + u.Query().Get("state")
	call(cb, nil, 200)
	call(cb, nil, 403)
	post := ytPost{ID: item.ID, Session: "session", Privacy: "private", Title: "example", Channel: "chan"}
	call("upload", post, 403)
	post.Approve = true
	post.Session = "other"
	call("upload", post, 404)
	post.Session = "session"
	call("upload", post, 202)
	out := ""
	for i := 0; i < 200; i++ {
		out = call("progress", post, 200).Body.String()
		if !strings.Contains(out, "uploading") {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if !strings.Contains(out, `"Video":"abc"`) || strings.Contains(out, "googleapis") {
		t.Fatal(out)
	}
	call("upload", post, 409)
	cookie = nil
	call("upload", post, 403)
	call("connect", map[string]string{"ID": "other.apps.googleusercontent.com", "Secret": "wrong"}, 403)
	w = call("connect", map[string]string{"ID": "test.apps.googleusercontent.com", "Secret": "secret-key"}, 200)
	cookie = w.Result().Cookies()[0]
	json.Unmarshal(w.Body.Bytes(), &result)
	u, _ = url.Parse(result["url"])
	call("callback?code=test&state="+u.Query().Get("state"), nil, 200)
	call("upload", post, 409)
}
func TestYouTubeResume(t *testing.T) {
	calls := 0
	c := ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
		calls++
		if calls == 1 {
			if r.Header.Get("Content-Range") != "bytes */6" {
				t.Fatal(r.Header)
			}
			res := ytOAuthResponse(308, "")
			res.Header.Set("Range", "bytes=0-2")
			return res, nil
		}
		raw, _ := io.ReadAll(r.Body)
		if string(raw) != "def" || r.Header.Get("Content-Range") != "bytes 3-5/6" {
			t.Fatal(string(raw), r.Header)
		}
		return ytOAuthResponse(200, `{"id":"ok"}`), nil
	})
	id, err := ytTransfer(context.Background(), c, func(context.Context) (string, error) { return "access", nil }, strings.NewReader("abcdef"), 6, "video/mp4", nil, "https://www.googleapis.com/test", nil, func(int64) {})
	if err != nil || id != "ok" || calls != 2 {
		t.Fatal(id, err, calls)
	}
}
func TestYouTubeIntentAndSchedule(t *testing.T) {
	if !ytIntent("방금 만든 쇼츠 유튜브에 올려라") || ytIntent("유튜브에 올려도 되냐?") {
		t.Fatal("intent")
	}
	p := ytPost{Title: "hi", Privacy: "scheduled", PublishAt: time.Now().Add(time.Hour).Format(time.RFC3339)}
	b, err := p.metadata(false)
	if err != nil || !strings.Contains(string(b), `"privacyStatus":"private"`) {
		t.Fatal(err, string(b))
	}
}

func TestYouTubeLANSharing(t *testing.T) {
	s := &Server{}
	dir := t.TempDir()
	s.cfg.Runtime.DataDir = dir
	path := dir + "/credentials/youtube/account.json"
	if err := ytWrite(path, ytAccount{Channel: "demo", BrowserHash: ytHash("local")}); err != nil {
		t.Fatal(err)
	}
	local := "http://localhost:8585"
	lan := "http://192.168.100.61:8585"
	auth := &http.Cookie{Name: "talk_yt", Value: "local"}
	call := func(origin, op, body string, c *http.Cookie, status int) *httptest.ResponseRecorder {
		t.Helper()
		r := httptest.NewRequest("POST", origin+ytBase+op, strings.NewReader(body))
		r.RemoteAddr = "192.168.100.81:35891"
		r.Header.Set("Origin", origin)
		r.Header.Set("X-Talk-YouTube", "1")
		if c != nil {
			r.AddCookie(c)
		}
		w := httptest.NewRecorder()
		s.youtubeAPI(w, r)
		if w.Code != status {
			t.Fatal(op, w.Code, w.Body.String())
		}
		return w
	}
	call(lan, "upload", "{}", auth, 403)
	call(lan, "connect", "{}", nil, 403)
	call(lan, "pair", "{}", nil, 403)
	call(local, "pair", "{}", nil, 403)
	if err := ytWrite(path, map[string]string{"Channel": "demo", "BrowserHash": ytHash("local"), "LANOrigin": lan, "LANHash": "legacy"}); err != nil {
		t.Fatal(err)
	}
	for _, c := range []*http.Cookie{nil, {Name: "talk_yt_lan", Value: "old"}} {
		if !strings.Contains(call(lan, "status", "{}", c, 200).Body.String(), `"connected":true`) {
			t.Fatal("LAN sharing failed")
		}
		call(lan, "progress", `{"ID":"vid","Session":"test"}`, c, 200)
		for _, op := range []string{"disconnect", "unpair", "share", "connect", "claim"} {
			call(lan, op, "{}", c, 403)
		}
	}
	call("http://192.168.100.60:8585", "progress", "{}", nil, 403)
	r := httptest.NewRequest("POST", lan+ytBase+"status", nil)
	r.RemoteAddr = "203.0.113.10:12345"
	if ytSharedLAN(r, lan, ytAccount{Channel: "demo", LANOrigin: lan}) {
		t.Fatal("external peer accepted")
	}
	call(local, "unpair", "{}", auth, 200)
	call(lan, "progress", "{}", nil, 403)
}
