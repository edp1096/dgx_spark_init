package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"time"
)

const (
	ytAPIBase          = "https://www.googleapis.com/youtube/v3"
	ytBatchSize        = 50
	ytMaxPages         = 10000
	ytMaxResponseBytes = 16 << 20
)

// ytSlot is a scheduled (private) YouTube upload.
type ytSlot struct {
	ID    string
	Title string
	At    time.Time
}

type ytAPIError struct {
	Code int `json:"code"`
}

type ytChannelList struct {
	Items []struct {
		ID      string `json:"id"`
		Snippet struct {
			Title     string `json:"title"`
			CustomURL string `json:"customUrl"`
		} `json:"snippet"`
		ContentDetails struct {
			RelatedPlaylists struct {
				Uploads string `json:"uploads"`
			} `json:"relatedPlaylists"`
		} `json:"contentDetails"`
	} `json:"items"`
	Error *ytAPIError `json:"error"`
}

type ytPlaylistItemList struct {
	Items []struct {
		Snippet struct {
			ResourceID struct {
				VideoID string `json:"videoId"`
			} `json:"resourceId"`
		} `json:"snippet"`
		ContentDetails struct {
			VideoID string `json:"videoId"`
		} `json:"contentDetails"`
	} `json:"items"`
	NextPageToken string      `json:"nextPageToken"`
	Error         *ytAPIError `json:"error"`
}

type ytVideoList struct {
	Items []struct {
		ID      string `json:"id"`
		Snippet struct {
			Title     string `json:"title"`
			ChannelID string `json:"channelId"`
		} `json:"snippet"`
		Status struct {
			PrivacyStatus string `json:"privacyStatus"`
			PublishAt     string `json:"publishAt"`
		} `json:"status"`
	} `json:"items"`
	Error *ytAPIError `json:"error"`
}

type ytRedactedError struct {
	msg string
	err error
}

func (e *ytRedactedError) Error() string { return e.msg }
func (e *ytRedactedError) Unwrap() error { return e.err }

func ytRedact(err error, access string) error {
	if err == nil {
		return nil
	}
	msg := err.Error()
	if access != "" {
		msg = strings.ReplaceAll(msg, access, "[REDACTED]")
		msg = strings.ReplaceAll(msg, url.QueryEscape(access), "[REDACTED]")
		msg = strings.ReplaceAll(msg, url.PathEscape(access), "[REDACTED]")
	}
	return &ytRedactedError{msg: msg, err: err}
}

func ytGetJSON(ctx context.Context, c *http.Client, access, rawURL, op string, out any) error {
	if c == nil {
		return fmt.Errorf("youtube %s: nil http client", op)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return ytRedact(fmt.Errorf("youtube %s: build request: %w", op, err), access)
	}
	req.Header.Set("Authorization", "Bearer "+access)
	req.Header.Set("Accept", "application/json")

	resp, err := c.Do(req)
	if err != nil {
		return ytRedact(fmt.Errorf("youtube %s: request failed: %w", op, err), access)
	}
	if resp == nil {
		return fmt.Errorf("youtube %s: empty response", op)
	}
	if resp.Body == nil {
		return fmt.Errorf("youtube %s: empty response", op)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("youtube %s: http status %d", op, resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, ytMaxResponseBytes+1))
	if err != nil {
		return ytRedact(fmt.Errorf("youtube %s: read response: %w", op, err), access)
	}
	if len(body) > ytMaxResponseBytes {
		return fmt.Errorf("youtube %s: response too large", op)
	}
	if err := json.Unmarshal(body, out); err != nil {
		return fmt.Errorf("youtube %s: invalid json response", op)
	}
	return nil
}

func ytCheckAPIError(op string, apiErr *ytAPIError) error {
	if apiErr == nil {
		return nil
	}
	return fmt.Errorf("youtube %s: api error (code %d)", op, apiErr.Code)
}

func ytChannelMatches(want, id, title, customURL string) bool {
	want = strings.TrimSpace(want)
	if want == "" {
		return false
	}
	if id != "" && want == id {
		return true
	}
	if title != "" && want == title {
		return true
	}
	customURL = strings.TrimSpace(customURL)
	if customURL != "" {
		wHandle := strings.TrimPrefix(want, "@")
		cHandle := strings.TrimPrefix(customURL, "@")
		if strings.EqualFold(wHandle, cHandle) {
			return true
		}
	}
	return false
}

// ytCalendar returns future, private, scheduled uploads for the requested
// channel, sorted by publish time ascending.
func ytCalendar(ctx context.Context, c *http.Client, access, channel string) ([]ytSlot, error) {
	return ytReadCalendar(ctx, c, access, channel, nil)
}
func ytReadCalendar(ctx context.Context, c *http.Client, access, channel string, published map[string]bool) ([]ytSlot, error) {
	now := time.Now()
	if strings.TrimSpace(access) == "" {
		return nil, errors.New("youtube: missing access token")
	}
	if strings.TrimSpace(channel) == "" {
		return nil, errors.New("youtube: missing channel")
	}
	if c == nil {
		return nil, errors.New("youtube: nil http client")
	}

	// channels.list: identify the authorized channel and its uploads playlist.
	q := url.Values{}
	q.Set("part", "snippet,contentDetails")
	q.Set("mine", "true")
	var channels ytChannelList
	if err := ytGetJSON(ctx, c, access, ytAPIBase+"/channels?"+q.Encode(), "channels.list", &channels); err != nil {
		return nil, err
	}
	if err := ytCheckAPIError("channels.list", channels.Error); err != nil {
		return nil, err
	}

	var channelID, uploads string
	matched := false
	for _, item := range channels.Items {
		if ytChannelMatches(channel, item.ID, item.Snippet.Title, item.Snippet.CustomURL) {
			channelID = item.ID
			uploads = item.ContentDetails.RelatedPlaylists.Uploads
			matched = true
			break
		}
	}
	if !matched || channelID == "" {
		return nil, errors.New("youtube channels.list: requested channel not found")
	}
	if uploads == "" {
		return nil, errors.New("youtube channels.list: missing uploads playlist")
	}

	// playlistItems.list: paginate the complete uploads playlist.
	var videoIDs []string
	seenIDs := make(map[string]bool)
	seenTokens := make(map[string]bool)
	pageToken := ""
	for page := 0; ; page++ {
		if page >= ytMaxPages {
			return nil, errors.New("youtube playlistItems.list: too many pages")
		}
		pq := url.Values{}
		pq.Set("part", "snippet,contentDetails")
		pq.Set("playlistId", uploads)
		pq.Set("maxResults", "50")
		if pageToken != "" {
			pq.Set("pageToken", pageToken)
		}
		var playlist ytPlaylistItemList
		if err := ytGetJSON(ctx, c, access, ytAPIBase+"/playlistItems?"+pq.Encode(), "playlistItems.list", &playlist); err != nil {
			return nil, err
		}
		if err := ytCheckAPIError("playlistItems.list", playlist.Error); err != nil {
			return nil, err
		}
		for _, item := range playlist.Items {
			id := item.ContentDetails.VideoID
			if id == "" {
				id = item.Snippet.ResourceID.VideoID
			}
			if id != "" && !seenIDs[id] {
				seenIDs[id] = true
				videoIDs = append(videoIDs, id)
			}
		}
		next := playlist.NextPageToken
		if next == "" {
			break
		}
		if seenTokens[next] || next == pageToken {
			return nil, errors.New("youtube playlistItems.list: repeated page token")
		}
		seenTokens[next] = true
		pageToken = next
	}

	// videos.list: fetch status and snippet in batches of at most 50 IDs.
	slots := make([]ytSlot, 0)
	for start := 0; start < len(videoIDs); start += ytBatchSize {
		end := start + ytBatchSize
		if end > len(videoIDs) {
			end = len(videoIDs)
		}
		vq := url.Values{}
		vq.Set("part", "status,snippet")
		vq.Set("id", strings.Join(videoIDs[start:end], ","))
		vq.Set("maxResults", "50")
		var videos ytVideoList
		if err := ytGetJSON(ctx, c, access, ytAPIBase+"/videos?"+vq.Encode(), "videos.list", &videos); err != nil {
			return nil, err
		}
		if err := ytCheckAPIError("videos.list", videos.Error); err != nil {
			return nil, err
		}
		for _, video := range videos.Items {
			if video.ID == "" || video.Snippet.ChannelID != channelID {
				continue
			}
			if published != nil && video.Status.PrivacyStatus == "public" {
				published[video.ID] = true
			}
			if video.Status.PrivacyStatus != "private" || video.Status.PublishAt == "" {
				continue
			}
			at, err := time.Parse(time.RFC3339, video.Status.PublishAt)
			if err != nil {
				return nil, errors.New("예약시각 형식이 올바르지 않습니다")
			}
			if !at.After(now) {
				continue
			}
			slots = append(slots, ytSlot{ID: video.ID, Title: video.Snippet.Title, At: at})
		}
	}

	sort.Slice(slots, func(i, j int) bool {
		if !slots[i].At.Equal(slots[j].At) {
			return slots[i].At.Before(slots[j].At)
		}
		return slots[i].ID < slots[j].ID
	})
	return slots, nil
}

var ytKoreaZone = time.FixedZone("KST", 9*60*60)

func ytParseClock(clock string) (int, int, error) {
	if len(clock) != 5 || clock[2] != ':' {
		return 0, 0, errors.New("clock must be HH:MM")
	}
	for _, i := range []int{0, 1, 3, 4} {
		if clock[i] < '0' || clock[i] > '9' {
			return 0, 0, errors.New("clock must be HH:MM")
		}
	}
	hour := int(clock[0]-'0')*10 + int(clock[1]-'0')
	minute := int(clock[3]-'0')*10 + int(clock[4]-'0')
	if hour > 23 || minute > 59 {
		return 0, 0, errors.New("clock must be HH:MM")
	}
	return hour, minute, nil
}

// ytNextDates computes upcoming daily publish dates at clock (HH:MM, UTC+9).
// With upcoming slots, it starts the day after the last scheduled slot's
// Korea calendar date (ignoring gaps). Otherwise it starts at the next future
// occurrence of clock.
func ytNextDates(now time.Time, slots []ytSlot, clock string, count int) ([]time.Time, error) {
	if count < 0 {
		return nil, errors.New("count must not be negative")
	}
	hour, minute, err := ytParseClock(clock)
	if err != nil {
		return nil, err
	}
	dates := make([]time.Time, 0, count)
	if count == 0 {
		return dates, nil
	}

	loc := ytKoreaZone
	var last time.Time
	haveLast := false
	for _, slot := range slots {
		if !slot.At.After(now) {
			continue
		}
		if !haveLast || slot.At.After(last) {
			last = slot.At
			haveLast = true
		}
	}

	var first time.Time
	if haveLast {
		k := last.In(loc)
		y, m, d := k.Date()
		first = time.Date(y, m, d+1, hour, minute, 0, 0, loc)
	} else {
		k := now.In(loc)
		y, m, d := k.Date()
		first = time.Date(y, m, d, hour, minute, 0, 0, loc)
		if !first.After(now) {
			first = time.Date(y, m, d+1, hour, minute, 0, 0, loc)
		}
	}

	fy, fm, fd := first.Date()
	for i := 0; i < count; i++ {
		dates = append(dates, time.Date(fy, fm, fd+i, hour, minute, 0, 0, loc))
	}
	return dates, nil
}
