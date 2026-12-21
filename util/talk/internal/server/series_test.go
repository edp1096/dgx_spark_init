package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sparktalk/internal/knowledge"
	"strings"
	"testing"
	"time"
)

func testSeries(t *testing.T) *Server {
	s, _ := testImageServer(t)
	dir := t.TempDir()
	s.cfg.Server.Database = filepath.Join(dir, "db")
	s.cfg.Runtime.DataDir = dir
	var e error
	s.knowledge, e = knowledge.New(s.cfg.Server.Database)
	if e != nil {
		t.Fatal(e)
	}
	if e = s.seriesInit(); e != nil {
		t.Fatal(e)
	}
	return s
}
func TestSeriesSeed(t *testing.T) {
	s := testSeries(t)
	p, e := s.db.SeriesList()
	if e != nil || len(p) != 1 {
		t.Fatal(e)
	}
	ts, e := s.db.SeriesTopics(p[0].ID)
	if e != nil || len(ts) != 265 {
		t.Fatal(e, len(ts))
	}
	cats := map[string]int{}
	srcs := 0
	for _, x := range ts {
		cats[x.Category]++
		if strings.Contains(x.Source, "https://") || strings.Contains(x.Source, "http://beopjeong.clean94.or.kr/") {
			srcs++
		}
	}
	if len(cats) < 3 || srcs != 265 {
		t.Fatal(cats, srcs)
	}
	hits, e := s.db.SearchKnowledge(ts[0].Title, p[0].Collection, 10)
	if e != nil || len(hits) == 0 {
		t.Fatal(e, "missing index")
	}
	if err := s.expandSeries(p[0]); err != nil {
		t.Fatal(err)
	}
	again, err := s.db.SeriesTopics(p[0].ID)
	if err != nil || len(again) != len(ts) || again[0].ID != ts[0].ID {
		t.Fatal("reimport changed existing records")
	}
	ids := []int64{ts[0].ID, ts[1].ID}
	if e = s.db.SeriesMove(p[0].ID, ids, []string{"unused"}, "queued"); e != nil {
		t.Fatal(e)
	}
	if s.db.SeriesMove(p[0].ID, []int64{ts[2].ID, ts[0].ID}, []string{"unused"}, "queued") == nil {
		t.Fatal("double booking")
	}
	s.db.SeriesRecover()
	ts, _ = s.db.SeriesTopics(p[0].ID)
	if ts[0].Status != "queued" || ts[2].Status != "unused" {
		t.Fatal("rollback/recovery")
	}
	if s.seriesDuplicate(context.Background(), ts[0], ts) == nil {
		t.Fatal("duplicate")
	}
}
func TestSeriesScheduleApproval(t *testing.T) {
	s := testSeries(t)
	p, _ := s.db.SeriesList()
	ts, _ := s.db.SeriesTopics(p[0].ID)
	topic := ts[0]
	os.MkdirAll(s.seriesDir(), 0700)
	os.WriteFile(s.seriesFile(topic.ID), []byte("video-test"), 0600)
	topic.Hash, _ = seriesHash(s.seriesFile(topic.ID))
	topic.Status = "ready"
	if e := s.db.SeriesSet(topic, "unused"); e != nil {
		t.Fatal(e)
	}
	y := &s.youtube
	y.client = ytOAuthFakeClient(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Path {
		case "/youtube/v3/channels":
			return ytOAuthResponse(200, `{"items":[{"id":"channel","contentDetails":{"relatedPlaylists":{"uploads":"playlist"}}}]}`), nil
		case "/youtube/v3/playlistItems":
			return ytOAuthResponse(200, `{"items":[]}`), nil
		case "/upload/youtube/v3/videos":
			var payload struct {
				Snippet struct {
					Title, Description string
					Tags               []string
				}
			}
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil || payload.Snippet.Title != topic.Title || payload.Snippet.Description != "#Shorts" || len(payload.Snippet.Tags) != 0 {
				t.Errorf("unexpected upload metadata: %+v %v", payload, err)
			}
			res := ytOAuthResponse(200, "")
			res.Header.Set("Location", "https://www.googleapis.com/resume")
			return res, nil
		case "/resume":
			return ytOAuthResponse(201, `{"id":"done"}`), nil
		default:
			t.Errorf("unexpected %s", r.URL.Path)
			return ytOAuthResponse(400, ""), nil
		}
	})
	a := ytAccount{Channel: "channel", Tokens: ytTokens{Access: "ok", Expiry: time.Now().Add(time.Hour)}}
	in := seriesBatch{Project: p[0].ID, IDs: []int64{topic.ID}, Channel: a.Channel, Clock: "09:00"}
	call := func(action string, code int) string {
		b, _ := json.Marshal(in)
		w := httptest.NewRecorder()
		r := httptest.NewRequest("POST", "/", strings.NewReader(string(b)))
		y.mu.Lock()
		s.seriesSchedule(w, r, action, a, filepath.Join(s.seriesDir(), "account.json"))
		y.mu.Unlock()
		if w.Code != code {
			t.Fatal(w.Code, w.Body.String())
		}
		return w.Body.String()
	}
	var preview struct{ Posts []ytPost }
	if e := json.Unmarshal([]byte(call("calendar", 200)), &preview); e != nil || len(preview.Posts) != 1 {
		t.Fatal(e)
	}
	if got := preview.Posts[0]; got.Tags != "" || got.Description != "#Shorts" || got.Title != topic.Title {
		t.Fatalf("unexpected calendar metadata: %+v", got)
	}
	in.Posts = preview.Posts
	call("schedule", 403)
	in.Approve = true
	in.Clock = "10:00"
	call("schedule", 409)
	in.Clock = "09:00"
	call("schedule", 202)
	for i := 0; i < 100; i++ {
		y.mu.Lock()
		busy := y.busy
		y.mu.Unlock()
		if !busy {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	ts, _ = s.db.SeriesTopics(0)
	if ts[0].Video != "done" || ts[0].Status != "scheduled" {
		t.Fatal(ts[0])
	}
	call("schedule", 409)
}

func TestSeriesFileDelivery(t *testing.T) {
	s := testSeries(t)
	if err := os.MkdirAll(s.seriesDir(), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(s.seriesFile(9), []byte("video"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, method := range []string{"HEAD", "GET"} {
		r := httptest.NewRequest(method, "/api/series/video/9", nil)
		w := httptest.NewRecorder()
		s.seriesAPI(w, r)
		if w.Code != 200 || w.Header().Get("Content-Length") != "5" || w.Header().Get("Content-Type") != "video/mp4" || (method == "HEAD" && w.Body.Len() != 0) {
			t.Fatal(w.Code, w.Header())
		}
	}
}

func TestSeriesMonthlyAndBulk(t *testing.T) {
	s := testSeries(t)
	for q, n := range map[string]int{"쇼츠 프로젝트 순차로 7편 제작": 7, "쇼츠 한 달치 만들어라": 30, "쇼츠 1개월치 예약": 30, "쇼츠 일주일치 제작": 7, "쇼츠 프로젝트 한 달치 중 4편 제작": 4} {
		if !seriesIntent(q) {
			t.Fatal(q)
		}
		var got int
		_, err := s.seriesChat(q, func(name string, data any) error {
			if name == "shorts_series" {
				got = data.(map[string]any)["count"].(int)
				if data.(map[string]any)["sequential"] != strings.Contains(q, "순차") {
					t.Fatal(q, data)
				}
			}
			return nil
		})
		if err != nil || got != n {
			t.Fatal(q, got, err)
		}
	}
	input := seriesRequest{Action: "bulk", Project: 1, Entries: []seriesEntry{{Category: "테스트", Title: "가나다라", Brief: "하나"}, {Category: "테스트", Title: "가나 다라", Brief: "둘"}}}
	if s.seriesAction(context.Background(), input) == nil {
		t.Fatal("duplicate accepted")
	}
	topics, _ := s.db.SeriesTopics(1)
	if len(topics) != 265 {
		t.Fatal("partial insert")
	}
	input.Entries[1].Title = "새로운 테스트"
	if err := s.seriesAction(context.Background(), input); err != nil {
		t.Fatal(err)
	}
}

func TestSeriesUnlink(t *testing.T) {
	s := testSeries(t)
	projects, _ := s.db.SeriesList()
	topics, _ := s.db.SeriesTopics(projects[0].ID)
	x := topics[0]
	before := x.Status
	x.Status, x.Video, x.Hash, x.Scheduled = "scheduled", "youtube1234", "filehash", "2027-01-01"
	if err := s.db.SeriesSet(x, before); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(s.seriesDir(), 0700); err != nil {
		t.Fatal(err)
	}
	paths := []string{s.seriesFile(x.ID)}
	for _, p := range paths {
		if err := os.WriteFile(p, []byte("test"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	req := seriesRequest{Action: "unlink", State: x.Status, Project: x.Project, IDs: []int64{x.ID}, Video: "stale"}
	if s.seriesAction(context.Background(), req) == nil {
		t.Fatal("stale request")
	}
	for _, p := range paths {
		if _, err := os.Stat(p); err != nil {
			t.Fatal(err)
		}
	}
	req.Video = x.Video
	if err := s.seriesAction(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	for _, p := range paths {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Fatal("stale file", p)
		}
	}
	topics, _ = s.db.SeriesTopics(x.Project)
	for _, row := range topics {
		if row.ID == x.ID {
			if row.Status != "unused" || row.Video != "" || row.Hash != "" || row.Scheduled != "" || row.Document != x.Document {
				t.Fatal(row)
			}
			return
		}
	}
	t.Fatal("lost topic")
}

func TestSeriesQueueSlots(t *testing.T) {
	s := testSeries(t)
	ts, _ := s.db.SeriesTopics(0)
	p := ts[0].Project
	a, b, c, d := ts[0].ID, ts[1].ID, ts[2].ID, ts[3].ID
	// Hold the consumer while simulating a long-running first job.
	s.series.running = true
	act := func(action string, ids ...int64) {
		t.Helper()
		if err := s.seriesAction(context.Background(), seriesRequest{Project: p, Action: action, IDs: ids}); err != nil {
			t.Fatal(err)
		}
	}
	next := func(id int64) {
		t.Helper()
		x, e := s.db.SeriesNext()
		if e != nil || x.ID != id {
			t.Fatalf("want %d got %d (%v)", id, x.ID, e)
		}
	}
	act("produce", c, a)
	next(c)
	if e := s.db.SeriesMove(p, []int64{c}, []string{"queued"}, "producing"); e != nil {
		t.Fatal(e)
	}
	act("produce", d, b)
	next(a)
	act("reorder", b, a)
	next(b)
	act("reorder", b, d)
	next(a)
	act("cancel", a)
	next(d)
	if err := s.db.SeriesReorder(p, d, a); err == nil {
		t.Fatal("stale slot accepted")
	}
	for range 2 {
		if err := s.db.SeriesRecover(); err != nil {
			t.Fatal(err)
		}
	}
	next(c)
	act("cancel", c)
	next(d)
	act("cancel", d)
	next(b)
	act("cancel", b)
	next(0)
}

func TestSeriesQueueDrainAfterRestart(t *testing.T) {
	s := testSeries(t)
	// Deliberately disable generation. A failed first job must not strand later slots.
	s.cfg.Runtime.Mode = "external"
	s.cfg.Embedding.Enabled = false
	ts, _ := s.db.SeriesTopics(0)
	ids := []int64{ts[2].ID, ts[0].ID}
	if err := s.seriesAction(context.Background(), seriesRequest{Project: ts[0].Project, Action: "enqueue", IDs: ids}); err != nil {
		t.Fatal(err)
	}
	checkIdle := func() {
		t.Helper()
		s.series.mu.Lock()
		defer s.series.mu.Unlock()
		next, err := s.db.SeriesNext()
		if err != nil || s.series.running || next.ID != ids[0] {
			t.Fatal("queue started without explicit start", err)
		}
	}
	checkIdle()
	s.series.initialized = false
	if err := s.seriesInit(); err != nil {
		t.Fatal(err)
	}
	checkIdle()
	start := func(id int64) error {
		return s.seriesAction(context.Background(), seriesRequest{Project: ts[0].Project, Action: "start", IDs: []int64{id}})
	}
	if start(ids[1]) == nil {
		t.Fatal("stale start")
	}
	if err := start(ids[0]); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	for {
		s.series.mu.Lock()
		running := s.series.running
		s.series.mu.Unlock()
		if !running {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		case <-time.After(time.Millisecond * 10):
		}
	}
	if err := s.tasks.Wait(ctx); err != nil {
		t.Fatal(err)
	}
	ts, _ = s.db.SeriesTopics(0)
	for _, i := range []int{0, 2} {
		if ts[i].Status != "failed" || !strings.Contains(ts[i].Stage, "꺼져") {
			t.Fatalf("slot %d: %s %s", i, ts[i].Status, ts[i].Stage)
		}
	}
}

func TestSeriesHealingQuotes(t *testing.T) {
	entries, err := healingCatalog()
	if err != nil || len(entries) != 160 {
		t.Fatal(err, len(entries))
	}
	seen := map[string]bool{}
	counts := map[string]int{}
	for _, entry := range entries {
		topic := entry.topic()
		q := healingQuote(topic)
		key := seriesKey(entry.Text)
		if len(q) != 1 || q[0].Speaker != entry.Speaker || q[0].Text != entry.Text || len(entry.SHA256) != 64 || seen[key] || len([]rune(entry.Text)) > 92 || len([]rune(entry.Text)) < 7 || entry.URL == "" {
			t.Fatal(entry.Title)
		}
		seen[key] = true
		counts[entry.Speaker]++
		topic.Source += "!"
		if len(healingQuote(topic)) != 0 {
			t.Fatal("unverified source", entry.Title)
		}
	}
	if len(counts) != 13 || counts["성철스님"] != 12 || counts["법륜스님"] != 16 || counts["법상스님"] != 21 || counts["김수환 추기경"] != 16 {
		t.Fatal(counts)
	}
}

func TestSeriesReadings(t *testing.T) {
	s := testSeries(t)
	if err := os.MkdirAll(s.seriesDir(), 0700); err != nil {
		t.Fatal(err)
	}
	story := map[string]string{"category": "따뜻한 하루", "title": "테스트 원문", "source": "https://www.onday.or.kr/?p=1", "brief": "본문 요지", "body": "별도의 본문과 해설", "audience": "노년", "tone": "조용한 위로", "subject": "자기 수용"}
	ref := map[string]string{"category": "다음 카페 어록", "title": "자료실 테스트", "source": "원전 미확인 https://cafe.daum.net/lockout/8pFT/1", "brief": "검토용 문장", "body": "테스트 자료", "audience": "청년", "tone": "힘찬 응원", "subject": "도전"}
	raw, _ := json.Marshal(map[string]any{"stories": []any{story}, "references": []any{ref}})
	if err := os.WriteFile(filepath.Join(s.seriesDir(), "readings.json"), raw, 0600); err != nil {
		t.Fatal(err)
	}
	s.series.initialized = false
	if err := s.seriesInit(); err != nil {
		t.Fatal(err)
	}
	ts, _ := s.db.SeriesTopics(1)
	if len(ts) != 266 {
		t.Fatal(len(ts))
	}
	for _, topic := range ts {
		if _, ok := s.reading(topic); !ok {
			t.Fatal(topic.Title)
		}
	}
	text, err := s.db.SeriesContent(ts[len(ts)-1])
	if err != nil || !strings.Contains(text, story["body"]) || !strings.Contains(text, "노년 · 조용한 위로") {
		t.Fatal(err, text)
	}
	for key, n := range map[string]int{"청년": 1, "노년": 0} {
		w := httptest.NewRecorder()
		s.seriesAPI(w, httptest.NewRequest("GET", "/api/series?library=quotes&audience="+key, nil))
		var v struct {
			Total int
			Rows  []seriesReading
		}
		if json.Unmarshal(w.Body.Bytes(), &v) != nil || v.Total != n || len(v.Rows) != n {
			t.Fatal(w.Body.String())
		}
		if n == 1 {
			x := v.Rows[0].Topic
			if len(healingQuote(x)) > 0 {
				t.Fatal("unverified attribution")
			}
			x.Brief += "변조"
			if _, ok := s.reading(x); ok {
				t.Fatal("spoofed provenance")
			}
		}
	}
	for q, want := range map[string]string{"노년의 위로": "노년조용한 위로", "젊은이에게 힘찬 응원": "청년힘찬 응원", "중년에게 희망": "중년희망과 재출발"} {
		a, b := seriesFacets(q)
		if a+b != want {
			t.Fatal(q, a, b)
		}
	}
}
