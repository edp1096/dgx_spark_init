package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"
)

const sfxModelID = "stable-audio-3-medium"

type sfxRequest struct {
	Model    string  `json:"model"`
	Prompt   string  `json:"prompt"`
	Duration float64 `json:"duration_seconds"`
	Seed     int     `json:"seed"`
}

func parseSFXRequest(raw json.RawMessage) (sfxRequest, error) {
	var input struct {
		sfxRequest
		Stream json.RawMessage `json:"stream"`
	}
	input.sfxRequest = sfxRequest{Model: sfxModelID, Duration: 3, Seed: 42}
	if err := decodeExternalJSON(raw, &input); err != nil {
		return sfxRequest{}, err
	}
	input.Prompt = strings.TrimSpace(input.Prompt)
	switch {
	case input.Model != sfxModelID:
		return sfxRequest{}, errors.New("unsupported SFX model")
	case input.Prompt == "" || utf8.RuneCountInString(input.Prompt) > 1000:
		return sfxRequest{}, errors.New("prompt must contain 1–1000 characters")
	case input.Duration < 0.1 || input.Duration > 120:
		return sfxRequest{}, errors.New("duration_seconds must be 0.1–120")
	case input.Seed < 0 || input.Seed > 2147483647:
		return sfxRequest{}, errors.New("seed must be 0–2147483647")
	}
	return input.sfxRequest, nil
}

func (s *Server) apiSFX(ctx context.Context, raw json.RawMessage, progress func(string, int)) (data []byte, contentType string, err error) {
	return s.runSFX(ctx, raw, progress, "external-sfx", externalGenerationEmitter(ctx, progress))
}

func (s *Server) runSFX(ctx context.Context, raw json.RawMessage, progress func(string, int), callID string, emit eventEmitter) (data []byte, contentType string, err error) {
	a, err := parseSFXRequest(raw)
	if err != nil {
		return nil, "", err
	}
	cfg, _ := s.snapshot()
	if cfg.Runtime.Catalog == nil || !cfg.SupportEnabled("sfx") {
		return nil, "", errors.New("현재 모델 세트에서는 효과음 생성을 사용할 수 없습니다")
	}
	reportExternalProgress(progress, "preparing", 0)
	release, err := s.acquireWorkload(ctx, "extra-sfx")
	if err != nil {
		return nil, "", err
	}
	defer finishWorkload(release, &err)
	cfg, _ = s.snapshot()
	endpoint := strings.TrimRight(cfg.SupportEndpoint("sfx"), "/")
	body, err := json.Marshal(a)
	if err != nil {
		return nil, "", err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint+"/v1/sfx/generate", bytes.NewReader(body))
	if err != nil {
		return nil, "", err
	}
	id, stop := startGenerationProgress(ctx, endpoint, callID, "sfx", emit)
	defer stop()
	req.Header.Set("Content-Type", "application/json")
	if id != "" {
		req.Header.Set("X-SparkTalk-Request-ID", id)
	}
	resp, err := (&http.Client{Timeout: 31 * time.Minute}).Do(req)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		var failure struct {
			Detail string `json:"detail"`
		}
		_ = json.NewDecoder(io.LimitReader(resp.Body, 8000)).Decode(&failure)
		return nil, "", fmt.Errorf("효과음 생성 HTTP %d: %s", resp.StatusCode, failure.Detail)
	}
	const maxSize = 44 + 120*44100*4
	data, err = io.ReadAll(io.LimitReader(resp.Body, maxSize+1))
	if err != nil {
		return nil, "", err
	}
	stop()
	if err = ctx.Err(); err != nil {
		return nil, "", err
	}
	reportExternalProgress(progress, "validating", 98)
	mediaType, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if mediaType != "audio/wav" || len(data) > maxSize || !validSFXWAV(data) {
		return nil, "", errors.New("효과음 WAV 응답 오류")
	}
	reportExternalProgress(progress, "completed", 100)
	return data, "audio/wav", nil
}

// The worker writes a canonical PCM16 stereo WAV with a 44-byte header.
func validSFXWAV(b []byte) bool {
	le := binary.LittleEndian
	return len(b) > 44 && len(b)%4 == 0 && string(b[:4]) == "RIFF" && le.Uint32(b[4:]) == uint32(len(b)-8) &&
		string(b[8:16]) == "WAVEfmt " && le.Uint32(b[16:]) == 16 && le.Uint16(b[20:]) == 1 &&
		le.Uint16(b[22:]) == 2 && le.Uint32(b[24:]) == 44100 && le.Uint32(b[28:]) == 44100*4 &&
		le.Uint16(b[32:]) == 4 && le.Uint16(b[34:]) == 16 && string(b[36:40]) == "data" && le.Uint32(b[40:]) == uint32(len(b)-44)
}
