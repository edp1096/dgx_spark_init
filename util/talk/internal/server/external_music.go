package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
)

// externalLoopRequest is the session-free loop editing payload used by the
// external HTTP API. The source WAV travels inline as base64.
type externalLoopRequest struct {
	Audio string  `json:"audio"`
	Start float64 `json:"start_seconds"`
	End   float64 `json:"end_seconds"`
	Fade  int     `json:"crossfade_ms"`
}

func reportExternalProgress(progress func(string, int), stage string, percent int) {
	if progress != nil {
		progress(stage, percent)
	}
}

func decodeExternalJSON(raw json.RawMessage, dst any) error {
	if len(bytes.TrimSpace(raw)) == 0 {
		return fmt.Errorf("요청 본문이 비어 있습니다")
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	var trailing any
	if err := dec.Decode(&trailing); !errors.Is(err, io.EOF) {
		if err == nil {
			return fmt.Errorf("요청 본문에 하나의 JSON 객체만 허용됩니다")
		}
		return err
	}
	return nil
}

func externalGenerationEmitter(ctx context.Context, progress func(string, int)) eventEmitter {
	var emit eventEmitter
	if progress != nil {
		emit = func(_ string, data any) error {
			if m, ok := data.(map[string]any); ok {
				if p, ok := m["progress"].(generationProgress); ok {
					pct := 0
					if p.Step != nil && p.Total != nil && *p.Total > 0 {
						pct = 95 * *p.Step / *p.Total
					}
					progress(p.label(), pct)
				}
			}
			return ctx.Err()
		}
	}
	return emit
}

// apiMusic generates music without touching conversation sessions and returns
// the validated WAV bytes together with their MIME type.
func (s *Server) apiMusic(ctx context.Context, raw json.RawMessage, progress func(string, int)) ([]byte, string, error) {
	var a musicRequest
	if err := decodeExternalJSON(raw, &a); err != nil {
		return nil, "", err
	}
	reportExternalProgress(progress, "generating", 0)
	emit := externalGenerationEmitter(ctx, progress)
	result, err := s.generateMusicWithProgress(ctx, a, "external-music", emit)
	if err != nil {
		return nil, "", err
	}
	if err := ctx.Err(); err != nil {
		return nil, "", err
	}
	reportExternalProgress(progress, "validating", 90)
	data, err := base64.StdEncoding.DecodeString(result.Audio)
	if err != nil || len(data) < 44 || len(data) > maxMusicWAVBytes || string(data[:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, "", fmt.Errorf("음악 WAV 응답 오류")
	}
	var metadata struct {
		SHA256 string `json:"sha256"`
	}
	if json.Unmarshal(result.Metadata, &metadata) != nil || metadata.SHA256 == "" || metadata.SHA256 != fmt.Sprintf("%x", sha256.Sum256(data)) {
		return nil, "", fmt.Errorf("생성한 음악의 WAV 파일 해시가 일치하지 않습니다")
	}
	reportExternalProgress(progress, "completed", 100)
	return data, "audio/wav", nil
}

// apiLoop edits an inline source WAV into a loop without reading or writing
// conversation attachments. It returns the new WAV bytes and their MIME type.
func (s *Server) apiLoop(ctx context.Context, raw json.RawMessage, progress func(string, int)) ([]byte, string, error) {
	if err := ctx.Err(); err != nil {
		return nil, "", err
	}
	var req externalLoopRequest
	if err := decodeExternalJSON(raw, &req); err != nil {
		return nil, "", err
	}
	if req.Audio == "" || base64.StdEncoding.DecodedLen(len(req.Audio)) > maxMusicWAVBytes+2 {
		return nil, "", fmt.Errorf("ACE Music 48kHz 스테레오 PCM24 WAV가 필요합니다")
	}
	reportExternalProgress(progress, "decoding", 0)
	source, err := base64.StdEncoding.DecodeString(req.Audio)
	if err != nil || len(source) == 0 || len(source) > maxMusicWAVBytes {
		return nil, "", fmt.Errorf("audio는 유효한 base64 WAV여야 합니다")
	}
	reportExternalProgress(progress, "looping", 50)
	out, _, err := loopWAV(source, loopArgs{Start: req.Start, End: req.End, Fade: req.Fade})
	if err != nil {
		return nil, "", err
	}
	if err := ctx.Err(); err != nil {
		return nil, "", err
	}
	reportExternalProgress(progress, "completed", 100)
	return out, "audio/wav", nil
}
