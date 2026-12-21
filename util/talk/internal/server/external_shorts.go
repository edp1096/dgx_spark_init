package server

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// The shorts worker calls Talk back for individual stages. Grant a fresh,
// unguessable callback namespace per submission, never a user's chat ID.
func (s *Server) apiShorts(ctx context.Context, raw json.RawMessage, progress func(string, int)) ([]byte, string, error) {
	var in struct {
		Title     string `json:"title"`
		Brief     string `json:"brief"`
		Duration  int    `json:"duration_seconds"`
		BGM       *bool  `json:"bgm"`
		Narration *bool  `json:"narration_enabled"`
		Voice     string `json:"voice_preset"`
	}
	if err := decodeExternalJSON(raw, &in); err != nil {
		return nil, "", err
	}
	if in.Duration == 0 {
		in.Duration = 60
	}
	if in.Title == "" {
		in.Title = "SparkTalk Shorts"
	}
	if in.Duration < 15 || in.Duration > 120 || strings.TrimSpace(in.Brief) == "" || customVoiceID.MatchString(in.Voice) {
		return nil, "", errors.New("제작 요청과 길이 또는 기본 음성을 확인하세요")
	}
	cfg, _ := s.snapshot()
	if !cfg.SupportEnabled("shorts") {
		return nil, "", errors.New("쇼츠 기능이 꺼져 있습니다")
	}
	progress("제작 조건 확인", 1)
	quotes, err := s.prepareShortsQuotes(ctx, cfg.Tools.Enabled, in.Brief, in.Duration, "", nil)
	if err != nil {
		return nil, "", err
	}
	if err = s.ensureShorts(ctx); err != nil {
		return nil, "", err
	}
	var key [16]byte
	rand.Read(key[:])
	session := "api-" + hex.EncodeToString(key[:])
	s.external.callbacks.Store(session, true)
	defer s.external.callbacks.Delete(session)
	request := shortsRequest{SessionID: session, Title: in.Title, Brief: in.Brief, DurationSeconds: in.Duration, BGM: in.BGM == nil || *in.BGM, NarrationEnabled: in.Narration, VoicePreset: in.Voice, VerifiedQuotes: quotes}
	data, code, err := s.shortsCall(ctx, "POST", "/v1/projects", request)
	if err != nil {
		return nil, "", err
	}
	var job shortsJob
	if code/100 != 2 || json.Unmarshal(data, &job) != nil || job.SessionID != session || !validShortsJobID(job.ID) {
		return nil, "", fmt.Errorf("쇼츠 작업 생성 실패 (HTTP %d)", code)
	}
	path := "/v1/projects/" + job.ID
	defer func() {
		if job.Status == "completed" || job.Status == "failed" || job.Status == "canceled" {
			return
		}
		stop, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_, _, _ = s.shortsCall(stop, "POST", path+"/cancel", nil)
	}()
	for job.Status == "queued" || job.Status == "running" {
		progress(job.Stage, int(job.Progress))
		select {
		case <-ctx.Done():
			return nil, "", ctx.Err()
		case <-time.After(2 * time.Second):
		}
		data, code, err = s.shortsCall(ctx, "GET", path, nil)
		if err != nil {
			return nil, "", err
		}
		var next shortsJob
		if code != 200 || json.Unmarshal(data, &next) != nil || next.ID != job.ID || next.SessionID != session {
			return nil, "", fmt.Errorf("쇼츠 작업 조회 실패 (HTTP %d)", code)
		}
		job = next
	}
	if job.Status != "completed" || !job.OutputReady {
		return nil, "", fmt.Errorf("쇼츠 제작 실패: %s", job.Error)
	}
	progress("결과 다운로드", 99)
	req, err := http.NewRequestWithContext(ctx, "GET", s.shortsEndpoint()+path+"/files/final.mp4", nil)
	if err != nil {
		return nil, "", err
	}
	resp, err := (&http.Client{Timeout: 5 * time.Minute}).Do(req)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, "", fmt.Errorf("쇼츠 파일 HTTP %d", resp.StatusCode)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, (256<<20)+1))
	if err != nil {
		return nil, "", err
	}
	if len(b) > 256<<20 || len(b) < 12 || string(b[4:8]) != "ftyp" {
		return nil, "", errors.New("잘못된 쇼츠 파일 또는 256MiB 초과")
	}
	return b, "video/mp4", nil
}
