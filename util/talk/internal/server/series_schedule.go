package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"sparktalk/internal/db"
)

type seriesBatch struct {
	Project int64
	IDs     []int64
	Clock   string
	Channel string
	Approve bool
	Posts   []ytPost
}

// Called with the account lock. Refresh and re-read the calendar at approval
// so an intervening Studio reservation cannot silently change the preview.
func (s *Server) seriesSchedule(w http.ResponseWriter, r *http.Request, action string, a ytAccount, path string) {
	y := &s.youtube
	var in seriesBatch
	if json.NewDecoder(http.MaxBytesReader(w, r.Body, 512<<10)).Decode(&in) != nil || len(in.IDs) > seriesBatchLimit || in.Project < 1 || in.Channel != a.Channel {
		http.Error(w, "프로젝트와 채널을 확인하세요", 400)
		return
	}
	if y.busy {
		http.Error(w, "다른 업로드 진행 중", 409)
		return
	}
	if time.Until(a.Tokens.Expiry) < time.Minute {
		tok, e := ytRefresh(r.Context(), y.client, a.ID, a.Secret, a.Tokens.Refresh)
		if e != nil {
			http.Error(w, "Google 재인증 필요", 401)
			return
		}
		a.Tokens = tok
		if ytWrite(path, a) != nil {
			http.Error(w, "인증 저장 실패", 500)
			return
		}
	}
	published := map[string]bool{}
	slots, e := ytReadCalendar(r.Context(), ytOAuthNoRedirectClient(y.client), a.Tokens.Access, a.Channel, published)
	if e != nil {
		http.Error(w, e.Error(), 502)
		return
	}
	all, e := s.db.SeriesTopics(in.Project)
	if e != nil {
		http.Error(w, e.Error(), 500)
		return
	}
	scheduled := map[string]string{}
	for _, slot := range slots {
		scheduled[slot.ID] = slot.At.Format(time.RFC3339)
	}
	byID := map[int64]db.Topic{}
	for _, t := range all {
		if t.Video != "" && (t.Status == "scheduled" || t.Status == "published") {
			before := t
			if published[t.Video] {
				t.Status = "published"
				t.Stage = "YouTube 공개 확인"
			} else if at, ok := scheduled[t.Video]; ok {
				t.Status = "scheduled"
				t.Scheduled = at
				t.Stage = "YouTube 예약 확인"
			} else if t.Status == "scheduled" {
				t.Stage = "공개 상태를 YouTube Studio에서 확인하세요"
			}
			if t != before {
				if e := s.db.SeriesSet(t, before.Status); e != nil {
					http.Error(w, e.Error(), 409)
					return
				}
			}
		}
		byID[t.ID] = t
	}
	dates, e := ytNextDates(time.Now(), slots, in.Clock, len(in.IDs))
	if e != nil {
		http.Error(w, e.Error(), 400)
		return
	}
	posts := []ytPost{}
	selected := []db.Topic{}
	for i, id := range in.IDs {
		t, ok := byID[id]
		delete(byID, id)
		if !ok || t.Status != "ready" || t.Hash == "" {
			http.Error(w, "완성된 미게시 영상만 선택하세요.", 409)
			return
		}
		post := ytPost{ID: t.Hash, Session: fmt.Sprintf("series-%d", t.Project), Title: t.Title, Description: "#Shorts", Privacy: "scheduled", Channel: a.Channel, PublishAt: dates[i].Format(time.RFC3339), Synthetic: true}
		if action == "schedule" {
			if !in.Approve || len(in.Posts) != len(in.IDs) {
				http.Error(w, "일괄 승인이 필요합니다", 403)
				return
			}
			approved := in.Posts[i]
			post.Title = approved.Title
			post.Description = approved.Description
			post.Tags = approved.Tags
			post.Kids = approved.Kids
			post.Synthetic = approved.Synthetic
			if approved != post {
				http.Error(w, "예약 일정이나 영상이 변경되었습니다. 다시 조회하세요.", 409)
				return
			}
			if _, e = post.metadata(false); e != nil {
				http.Error(w, e.Error(), 400)
				return
			}
			if hash, e := seriesHash(s.seriesFile(id)); e != nil || hash != t.Hash {
				http.Error(w, "원본 변경 또는 누락", 409)
				return
			}
		}
		posts = append(posts, post)
		selected = append(selected, t)
	}
	if action == "calendar" {
		writeJSON(w, 200, map[string]any{"slots": slots, "posts": posts})
		return
	}
	if len(selected) == 0 {
		http.Error(w, "영상 선택 필요", 400)
		return
	}
	ctx, finish, e := s.tasks.Track(context.Background())
	if e != nil {
		http.Error(w, "서비스 종료 중", 503)
		return
	}
	s.series.mu.Lock()
	e = s.db.SeriesMove(in.Project, in.IDs, []string{"ready"}, "uploading")
	s.series.mu.Unlock()
	if e != nil {
		finish()
		http.Error(w, e.Error(), 409)
		return
	}
	ctx, cancel := context.WithCancel(ctx)
	y.busy = true
	y.cancel = cancel
	go func() {
		defer finish()
		defer cancel()
		defer func() { y.mu.Lock(); y.busy = false; y.cancel = nil; y.current = nil; y.mu.Unlock() }()
		for i, t := range selected {
			e := s.seriesSend(ctx, a, path, &t, posts[i])
			if e != nil {
				t.Stage = e.Error()
				t.Status = "ready"
				_ = s.db.SeriesSet(t, "uploading")
				if i+1 < len(selected) {
					_ = s.db.SeriesMove(in.Project, in.IDs[i+1:], []string{"uploading"}, "ready")
				}
				return
			}
		}
	}()
	writeJSON(w, 202, true)
}
func (s *Server) seriesSend(ctx context.Context, a ytAccount, path string, t *db.Topic, p ytPost) error {
	if e := ctx.Err(); e != nil {
		return e
	}
	y := &s.youtube
	jobPath := filepath.Join(filepath.Dir(path), ytHash(a.Channel+"/"+t.Hash)+".json")
	j := &ytJob{}
	if e := ytRead(jobPath, j); e != nil && !os.IsNotExist(e) {
		return errors.New("전송 기록 읽기 실패")
	}
	if j.Status != "completed" {
		if j.URL != "" && j.Input != p {
			return errors.New("기존 전송의 일정과 메타데이터를 확인하세요")
		}
		file, e := os.Open(s.seriesFile(t.ID))
		if e != nil {
			return errors.New("영상 열기 실패")
		}
		defer file.Close()
		stat, e := file.Stat()
		if e != nil {
			return e
		}
		meta, e := p.metadata(false)
		if e != nil {
			return e
		}
		j.Input = p
		j.Size = stat.Size()
		j.Status = "uploading"
		j.Problem = ""
		y.mu.Lock()
		y.current = j
		y.mu.Unlock()
		y.transfer(ctx, a, path, j, jobPath, file, "video/mp4", meta)
		if j.Status != "completed" {
			return fmt.Errorf("예약 중단 · %s", j.Problem)
		}
	}
	t.Video = j.Video
	t.Status = "scheduled"
	t.Scheduled = j.Input.PublishAt
	t.Stage = "YouTube 예약 완료"
	t.Progress = 100
	return s.db.SeriesSet(*t, "uploading")
}
