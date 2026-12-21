package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"testing"
	"time"
)

type rtFunc func(*http.Request) (*http.Response, error)

func (f rtFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func fakeResponse(status int, body string) *http.Response {
	return &http.Response{
		StatusCode: status,
		Body:       io.NopCloser(strings.NewReader(body)),
		Header:     make(http.Header),
	}
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestYtCalendarCollectsFuturePrivateMatchingChannel(t *testing.T) {
	now := time.Now().UTC()
	const token = "secret-access-token-123"
	const channelID = "UC_target"

	// 105 uploads forces three videos.list calls (50, 50, 5).
	allIDs := make([]string, 0, 105)
	for i := 0; i < 105; i++ {
		allIDs = append(allIDs, fmt.Sprintf("vid%03d", i))
	}
	playlistPages := map[string]struct {
		ids  []string
		next string
	}{
		"":       {ids: allIDs[:42], next: "page-2"},
		"page-2": {ids: allIDs[42:90], next: "page-3"},
		"page-3": {ids: allIDs[90:], next: ""},
	}

	type videoSpec struct {
		title     string
		channelID string
		privacy   string
		publishAt string
	}
	videos := make(map[string]videoSpec)
	for _, id := range allIDs {
		videos[id] = videoSpec{title: "public " + id, channelID: channelID, privacy: "public"}
	}
	early := now.Add(1 * time.Hour).Truncate(time.Second)
	late := now.Add(2 * time.Hour).Truncate(time.Second)
	videos["vid005"] = videoSpec{title: "Late private", channelID: channelID, privacy: "private", publishAt: late.Format(time.RFC3339)}
	videos["vid060"] = videoSpec{title: "Early private", channelID: channelID, privacy: "private", publishAt: early.Format(time.RFC3339)}
	videos["vid100"] = videoSpec{title: "Past private", channelID: channelID, privacy: "private", publishAt: now.Add(-time.Hour).Format(time.RFC3339)}
	videos["vid101"] = videoSpec{title: "Public future", channelID: channelID, privacy: "public", publishAt: now.Add(3 * time.Hour).Format(time.RFC3339)}
	videos["vid102"] = videoSpec{title: "Unlisted future", channelID: channelID, privacy: "unlisted", publishAt: now.Add(3 * time.Hour).Format(time.RFC3339)}
	videos["vid103"] = videoSpec{title: "Private no date", channelID: channelID, privacy: "private"}
	videos["vid104"] = videoSpec{title: "Other channel", channelID: "UC_other", privacy: "private", publishAt: now.Add(4 * time.Hour).Format(time.RFC3339)}

	var calls []string
	var batchSizes []int
	var playlistPagesSeen []string
	rt := rtFunc(func(r *http.Request) (*http.Response, error) {
		if r.Method != http.MethodGet {
			t.Errorf("method = %s, want GET", r.Method)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer "+token {
			t.Errorf("Authorization = %q", got)
		}
		if strings.Contains(r.URL.String(), token) {
			t.Errorf("access token leaked into URL: %s", r.URL.String())
		}
		path := r.URL.Path
		q := r.URL.Query()
		calls = append(calls, path)
		switch path {
		case "/youtube/v3/channels":
			if q.Get("mine") != "true" {
				t.Errorf("channels mine = %q", q.Get("mine"))
			}
			if !strings.Contains(q.Get("part"), "contentDetails") || !strings.Contains(q.Get("part"), "snippet") {
				t.Errorf("channels part = %q", q.Get("part"))
			}
			return fakeResponse(200, mustJSON(t, map[string]any{
				"items": []any{
					map[string]any{
						"id": "UC_other",
						"contentDetails": map[string]any{
							"relatedPlaylists": map[string]any{"uploads": "UU_other"},
						},
					},
					map[string]any{
						"id":      channelID,
						"snippet": map[string]any{"title": "Target"},
						"contentDetails": map[string]any{
							"relatedPlaylists": map[string]any{"uploads": "UU_target"},
						},
					},
				},
			})), nil
		case "/youtube/v3/playlistItems":
			if q.Get("playlistId") != "UU_target" {
				t.Errorf("playlistId = %q", q.Get("playlistId"))
			}
			if q.Get("maxResults") != "50" {
				t.Errorf("playlist maxResults = %q", q.Get("maxResults"))
			}
			page, ok := playlistPages[q.Get("pageToken")]
			if !ok {
				t.Fatalf("unexpected pageToken %q", q.Get("pageToken"))
			}
			playlistPagesSeen = append(playlistPagesSeen, q.Get("pageToken"))
			items := make([]any, 0, len(page.ids))
			for _, id := range page.ids {
				items = append(items, map[string]any{
					"snippet": map[string]any{
						"resourceId": map[string]any{"videoId": id},
					},
					"contentDetails": map[string]any{"videoId": id},
				})
			}
			return fakeResponse(200, mustJSON(t, map[string]any{
				"items":         items,
				"nextPageToken": page.next,
			})), nil
		case "/youtube/v3/videos":
			if q.Get("part") != "status,snippet" {
				t.Errorf("videos part = %q", q.Get("part"))
			}
			ids := strings.Split(q.Get("id"), ",")
			batchSizes = append(batchSizes, len(ids))
			if len(ids) > 50 {
				t.Errorf("videos batch has %d ids, want <= 50", len(ids))
			}
			items := make([]any, 0, len(ids))
			for _, id := range ids {
				spec, ok := videos[id]
				if !ok {
					t.Errorf("videos.list requested unknown id %q", id)
					continue
				}
				status := map[string]any{"privacyStatus": spec.privacy}
				if spec.publishAt != "" {
					status["publishAt"] = spec.publishAt
				}
				items = append(items, map[string]any{
					"id":      id,
					"snippet": map[string]any{"title": spec.title, "channelId": spec.channelID},
					"status":  status,
				})
			}
			return fakeResponse(200, mustJSON(t, map[string]any{"items": items})), nil
		default:
			t.Errorf("unexpected request path %q", path)
			return fakeResponse(404, `{}`), nil
		}
	})

	slots, err := ytCalendar(context.Background(), &http.Client{Transport: rt}, token, channelID)
	if err != nil {
		t.Fatalf("ytCalendar error: %v", err)
	}
	if len(slots) != 2 {
		t.Fatalf("got %d slots, want 2: %+v", len(slots), slots)
	}
	if slots[0].ID != "vid060" || slots[0].Title != "Early private" || !slots[0].At.Equal(early) {
		t.Errorf("slot[0] = %+v, want vid060 at %v", slots[0], early)
	}
	if slots[1].ID != "vid005" || slots[1].Title != "Late private" || !slots[1].At.Equal(late) {
		t.Errorf("slot[1] = %+v, want vid005 at %v", slots[1], late)
	}
	if len(playlistPagesSeen) != 3 {
		t.Errorf("playlist pages fetched = %d, want 3", len(playlistPagesSeen))
	}
	if len(batchSizes) != 3 || batchSizes[0] != 50 || batchSizes[1] != 50 || batchSizes[2] != 5 {
		t.Errorf("video batch sizes = %v, want [50 50 5]", batchSizes)
	}
	if len(calls) != 7 {
		t.Errorf("total API calls = %d, want 7", len(calls))
	}
}

func TestYtCalendarMatchesChannelHandle(t *testing.T) {
	const token = "tok"
	const title = "My Channel"
	future := time.Now().Add(24 * time.Hour).UTC().Format(time.RFC3339)
	rt := rtFunc(func(r *http.Request) (*http.Response, error) {
		switch r.URL.Path {
		case "/youtube/v3/channels":
			return fakeResponse(200, mustJSON(t, map[string]any{
				"items": []any{map[string]any{
					"id":      "UC_abc",
					"snippet": map[string]any{"title": title, "customUrl": "@mychannel"},
					"contentDetails": map[string]any{
						"relatedPlaylists": map[string]any{"uploads": "UU_abc"},
					},
				}},
			})), nil
		case "/youtube/v3/playlistItems":
			return fakeResponse(200, mustJSON(t, map[string]any{
				"items": []any{map[string]any{
					"contentDetails": map[string]any{"videoId": "v1"},
				}},
			})), nil
		case "/youtube/v3/videos":
			return fakeResponse(200, mustJSON(t, map[string]any{
				"items": []any{map[string]any{
					"id":      "v1",
					"snippet": map[string]any{"title": "Scheduled", "channelId": "UC_abc"},
					"status":  map[string]any{"privacyStatus": "private", "publishAt": future},
				}},
			})), nil
		}
		return fakeResponse(404, `{}`), nil
	})
	for _, channel := range []string{"UC_abc", title, "@mychannel", "mychannel"} {
		slots, err := ytCalendar(context.Background(), &http.Client{Transport: rt}, token, channel)
		if err != nil {
			t.Fatalf("channel %q: %v", channel, err)
		}
		if len(slots) != 1 || slots[0].ID != "v1" {
			t.Fatalf("channel %q: slots = %+v", channel, slots)
		}
	}
}

func TestYtCalendarFailuresNeverExposeToken(t *testing.T) {
	const token = "super-secret-token-xyz"

	tests := []struct {
		name    string
		channel string
		client  func(*testing.T) *http.Client
		body    string
		status  int
	}{
		{
			name:    "channels forbidden echo token in body",
			channel: "UC_target",
			status:  403,
			body:    `{"error":{"code":403,"message":"bad token ` + token + `"}}`,
		},
		{
			name:    "channels api error envelope with 200",
			channel: "UC_target",
			status:  200,
			body:    `{"error":{"code":403,"message":"` + token + ` lacks permission"}}`,
		},
		{
			name:    "channels invalid json containing token",
			channel: "UC_target",
			status:  200,
			body:    `{"token":"` + token + `"`,
		},
		{
			name:    "channels channel mismatch",
			channel: "UC_wrong",
			status:  200,
			body: mustJSON(t, map[string]any{
				"items": []any{map[string]any{
					"id": "UC_target",
					"contentDetails": map[string]any{
						"relatedPlaylists": map[string]any{"uploads": "UU_target"},
					},
				}},
			}),
		},
		{
			name:    "channels missing uploads",
			channel: "UC_target",
			status:  200,
			body: mustJSON(t, map[string]any{
				"items": []any{map[string]any{"id": "UC_target"}},
			}),
		},
		{
			name:    "channels empty items",
			channel: "UC_target",
			status:  200,
			body:    `{"items":[]}`,
		},
		{
			name:    "transport error includes token",
			channel: "UC_target",
			client: func(t *testing.T) *http.Client {
				return &http.Client{Transport: rtFunc(func(*http.Request) (*http.Response, error) {
					return nil, errors.New("dial failed for bearer " + token)
				})}
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var c *http.Client
			if tc.client != nil {
				c = tc.client(t)
			} else {
				c = &http.Client{Transport: rtFunc(func(*http.Request) (*http.Response, error) {
					return fakeResponse(tc.status, tc.body), nil
				})}
			}
			slots, err := ytCalendar(context.Background(), c, token, tc.channel)
			if err == nil {
				t.Fatalf("expected error, got slots %+v", slots)
			}
			if strings.Contains(err.Error(), token) {
				t.Fatalf("error exposes token: %v", err)
			}
			if slots != nil {
				t.Fatalf("expected nil slots on failure, got %+v", slots)
			}
		})
	}
}

func TestYtCalendarLaterStageFailures(t *testing.T) {
	const token = "later-stage-secret"
	const channelID = "UC_target"

	tests := []struct {
		name        string
		playlist    func(*http.Request) (*http.Response, error)
		videos      func(*http.Request) (*http.Response, error)
		wantTimeout bool
	}{
		{
			name: "playlist forbidden",
			playlist: func(*http.Request) (*http.Response, error) {
				return fakeResponse(403, `{"error":{"message":"`+token+`"}}`), nil
			},
		},
		{
			name: "playlist transport error",
			playlist: func(*http.Request) (*http.Response, error) {
				return nil, errors.New("boom " + token)
			},
		},
		{
			name: "playlist repeated page token",
			playlist: func(r *http.Request) (*http.Response, error) {
				return fakeResponse(200, `{"items":[],"nextPageToken":"same"}`), nil
			},
		},
		{
			name: "videos forbidden",
			playlist: func(*http.Request) (*http.Response, error) {
				return fakeResponse(200, `{"items":[{"contentDetails":{"videoId":"v1"}}]}`), nil
			},
			videos: func(*http.Request) (*http.Response, error) {
				return fakeResponse(403, `{"error":{"message":"`+token+`"}}`), nil
			},
		},
		{
			name: "videos api error envelope",
			playlist: func(*http.Request) (*http.Response, error) {
				return fakeResponse(200, `{"items":[{"contentDetails":{"videoId":"v1"}}]}`), nil
			},
			videos: func(*http.Request) (*http.Response, error) {
				return fakeResponse(200, `{"error":{"code":403,"message":"`+token+`"}}`), nil
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var videoCalls int
			rt := rtFunc(func(r *http.Request) (*http.Response, error) {
				switch r.URL.Path {
				case "/youtube/v3/channels":
					return fakeResponse(200, `{"items":[{"id":"UC_target","contentDetails":{"relatedPlaylists":{"uploads":"UU_target"}}}]}`), nil
				case "/youtube/v3/playlistItems":
					return tc.playlist(r)
				case "/youtube/v3/videos":
					videoCalls++
					if tc.videos == nil {
						t.Fatal("videos.list should not be called")
					}
					return tc.videos(r)
				}
				return fakeResponse(404, `{}`), nil
			})
			slots, err := ytCalendar(context.Background(), &http.Client{Transport: rt}, token, channelID)
			if err == nil {
				t.Fatalf("expected error, got %+v", slots)
			}
			if strings.Contains(err.Error(), token) {
				t.Fatalf("error exposes token: %v", err)
			}
			if tc.name == "videos forbidden" && videoCalls != 1 {
				t.Fatalf("videos calls = %d, want 1", videoCalls)
			}
		})
	}
}

func TestYtCalendarInputValidationAndNoRequests(t *testing.T) {
	noCalls := &http.Client{Transport: rtFunc(func(r *http.Request) (*http.Response, error) {
		t.Fatal("unexpected live request")
		return nil, errors.New("unexpected")
	})}
	if _, err := ytCalendar(context.Background(), noCalls, "", "UC_target"); err == nil {
		t.Fatal("expected error for empty token")
	}
	if _, err := ytCalendar(context.Background(), noCalls, "tok", ""); err == nil {
		t.Fatal("expected error for empty channel")
	}
	if _, err := ytCalendar(context.Background(), nil, "tok", "UC_target"); err == nil {
		t.Fatal("expected error for nil client")
	}
}

func TestYtCalendarContextCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	rt := rtFunc(func(r *http.Request) (*http.Response, error) {
		return nil, r.Context().Err()
	})
	_, err := ytCalendar(ctx, &http.Client{Transport: rt}, "tok", "UC_target")
	if err == nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

func kst(y int, m time.Month, d, hh, mm int) time.Time {
	return time.Date(y, m, d, hh, mm, 0, 0, time.FixedZone("KST", 9*3600))
}

func TestYtNextDates(t *testing.T) {
	tests := []struct {
		name  string
		now   time.Time
		slots []ytSlot
		clock string
		count int
		want  []time.Time
	}{
		{
			name:  "no slots before clock today",
			now:   time.Date(2026, 12, 21, 0, 30, 0, 0, time.UTC), // 09:30 KST
			clock: "10:00",
			count: 2,
			want:  []time.Time{kst(2026, 12, 21, 10, 0), kst(2026, 12, 22, 10, 0)},
		},
		{
			name:  "no slots after clock tomorrow",
			now:   time.Date(2026, 12, 21, 0, 30, 0, 0, time.UTC), // 09:30 KST
			clock: "09:00",
			count: 2,
			want:  []time.Time{kst(2026, 12, 22, 9, 0), kst(2026, 12, 23, 9, 0)},
		},
		{
			name:  "no slots exactly at clock is not future",
			now:   kst(2026, 12, 21, 9, 0),
			clock: "09:00",
			count: 1,
			want:  []time.Time{kst(2026, 12, 22, 9, 0)},
		},
		{
			name: "after last scheduled ignoring gaps unsorted",
			now:  kst(2026, 12, 21, 12, 0),
			slots: []ytSlot{
				{ID: "a", At: kst(2026, 12, 25, 20, 0)},
				{ID: "b", At: kst(2026, 12, 22, 7, 0)},
				{ID: "c", At: kst(2026, 12, 23, 7, 0)},
			},
			clock: "08:15",
			count: 3,
			want: []time.Time{
				kst(2026, 12, 26, 8, 15),
				kst(2026, 12, 27, 8, 15),
				kst(2026, 12, 28, 8, 15),
			},
		},
		{
			name: "past slots ignored",
			now:  kst(2026, 12, 21, 12, 0),
			slots: []ytSlot{
				{ID: "old", At: kst(2026, 12, 20, 20, 0)},
				{ID: "older", At: kst(2026, 12, 10, 20, 0)},
			},
			clock: "13:00",
			count: 2,
			want:  []time.Time{kst(2026, 12, 21, 13, 0), kst(2026, 12, 22, 13, 0)},
		},
		{
			name:  "korea date differs from utc date",
			now:   time.Date(2026, 12, 21, 16, 0, 0, 0, time.UTC), // Dec 22 01:00 KST
			clock: "00:30",
			count: 2,
			want:  []time.Time{kst(2026, 12, 23, 0, 30), kst(2026, 12, 24, 0, 30)},
		},
		{
			name:  "year rollover",
			now:   kst(2026, 12, 31, 10, 0),
			slots: []ytSlot{{ID: "x", At: kst(2026, 12, 31, 23, 30)}},
			clock: "09:00",
			count: 2,
			want:  []time.Time{kst(2027, 1, 1, 9, 0), kst(2027, 1, 2, 9, 0)},
		},
		{
			name:  "count zero",
			now:   kst(2026, 12, 21, 12, 0),
			clock: "09:00",
			count: 0,
			want:  []time.Time{},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ytNextDates(tc.now, tc.slots, tc.clock, tc.count)
			if err != nil {
				t.Fatalf("ytNextDates error: %v", err)
			}
			if len(got) != len(tc.want) {
				t.Fatalf("got %d dates, want %d: %v", len(got), len(tc.want), got)
			}
			for i := range got {
				if !got[i].Equal(tc.want[i]) {
					t.Errorf("date[%d] = %v, want %v", i, got[i], tc.want[i])
				}
				_, offset := got[i].Zone()
				if offset != 9*3600 {
					t.Errorf("date[%d] offset = %d, want +9h", i, offset)
				}
				if got[i].Hour() != tc.want[i].Hour() || got[i].Minute() != tc.want[i].Minute() {
					t.Errorf("date[%d] clock = %v, want %v", i, got[i], tc.want[i])
				}
				if i > 0 {
					prevY, prevM, prevD := got[i-1].Date()
					y, m, d := got[i].Date()
					nextDay := time.Date(prevY, prevM, prevD+1, 0, 0, 0, 0, got[i].Location())
					if y != nextDay.Year() || m != nextDay.Month() || d != nextDay.Day() {
						t.Errorf("date[%d] = %v is not one calendar day after %v", i, got[i], got[i-1])
					}
				}
			}
		})
	}
}

func TestYtNextDatesValidation(t *testing.T) {
	now := kst(2026, 12, 21, 12, 0)
	for _, clock := range []string{"", "9:00", "09:0", "24:00", "23:60", "ab:cd", "12-00", "12:00:00", " 9:00"} {
		if got, err := ytNextDates(now, nil, clock, 1); err == nil {
			t.Errorf("clock %q: expected error, got %v", clock, got)
		}
	}
	if got, err := ytNextDates(now, nil, "09:00", -1); err == nil {
		t.Errorf("negative count: expected error, got %v", got)
	}
	got, err := ytNextDates(now, nil, "23:59", 1)
	if err != nil || len(got) != 1 || !got[0].Equal(kst(2026, 12, 21, 23, 59)) {
		t.Errorf("valid clock: got %v, err %v", got, err)
	}
	// URL query parsing sanity for the request builder assumptions.
	if _, err := url.Parse(ytAPIBase); err != nil {
		t.Fatal(err)
	}
}
