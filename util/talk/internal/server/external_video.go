package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"

	"sparktalk/internal/db"
	"sparktalk/internal/llm"
)

const externalVideoMaxPromptBytes = 8192

// apiVideo generates a standalone text-to-video MP4 without creating or
// touching chat sessions. It reuses the normal video tool so runtime
// admission, backend validation and MP4 persistence checks stay identical.
func (s *Server) apiVideo(ctx context.Context, raw json.RawMessage, progress func(string, int)) ([]byte, string, error) {
	if s == nil || s.media == nil {
		return nil, "", fmt.Errorf("video media storage is unavailable")
	}
	var request struct {
		Prompt     string `json:"prompt"`
		Resolution string `json:"resolution"`
		Seed       *int64 `json:"seed"`
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&request); err != nil {
		return nil, "", fmt.Errorf("invalid video request: %w", err)
	}
	var trailing any
	if err := decoder.Decode(&trailing); err != io.EOF {
		return nil, "", fmt.Errorf("invalid video request: unexpected trailing data")
	}
	if strings.TrimSpace(request.Prompt) == "" {
		return nil, "", fmt.Errorf("video prompt is required")
	}
	if len(request.Prompt) > externalVideoMaxPromptBytes {
		return nil, "", fmt.Errorf("video prompt must be at most %d bytes", externalVideoMaxPromptBytes)
	}
	if request.Resolution == "" {
		request.Resolution = "480p"
	}
	if request.Resolution != "480p" && request.Resolution != "720p" {
		return nil, "", fmt.Errorf("video resolution must be 480p or 720p")
	}
	if request.Seed != nil && *request.Seed < 0 {
		return nil, "", fmt.Errorf("video seed must be non-negative")
	}
	if err := ctx.Err(); err != nil {
		return nil, "", err
	}

	cfg, _ := s.snapshot()
	if endpoint, ok := videoRuntime(cfg); !ok || endpoint == "" {
		return nil, "", fmt.Errorf("video generation is unavailable")
	}

	arguments := map[string]any{
		"prompt":     request.Prompt,
		"resolution": request.Resolution,
	}
	if request.Seed != nil {
		arguments["seed"] = *request.Seed
	}
	encoded, err := json.Marshal(arguments)
	if err != nil {
		return nil, "", err
	}

	var attachment db.Attachment
	sink := func(item db.Attachment) error {
		attachment = item
		return nil
	}
	registry := completionToolRegistry{sessionID: "", handlers: map[string]registeredToolHandler{}}
	// Supply an empty attachment context so the video tool cannot inspect or
	// create database sessions while building its prompt catalog.
	toolCtx := withRequestAttachments(ctx, "", nil)
	s.registerVideoTool(toolCtx, &registry, cfg, sink)
	handler := registry.handlers["video_generate"]
	if handler == nil {
		return nil, "", fmt.Errorf("video generation is unavailable")
	}
	call := llm.ToolCall{ID: "external-video", Function: llm.FunctionCall{Name: "video_generate", Arguments: string(encoded)}}
	_, callErr := handler(toolCtx, call, nil, externalVideoProgressEmitter(progress))
	if attachment.ID == "" {
		if callErr != nil {
			return nil, "", callErr
		}
		return nil, "", fmt.Errorf("video generation returned no output")
	}
	if callErr != nil {
		s.discardExternalVideo(attachment)
		return nil, "", callErr
	}
	data, mimeType, err := s.readExternalVideo(attachment)
	if err != nil {
		return nil, "", err
	}
	if progress != nil {
		progress("생성 완료", 100)
	}
	return data, mimeType, nil
}

// readExternalVideo copies the generated file into memory and removes only
// that generated attachment. The file name comes from the media store's own
// validated handle, never from request input.
func (s *Server) readExternalVideo(item db.Attachment) ([]byte, string, error) {
	file, err := s.media.Open(item)
	if err != nil {
		return nil, "", err
	}
	defer func() {
		_ = file.Close()
		_ = os.Remove(file.Name())
	}()
	limit := s.media.Limits().MaxBytes()
	info, err := file.Stat()
	if err != nil {
		return nil, "", err
	}
	if info.Size() < 1 || info.Size() > limit {
		return nil, "", fmt.Errorf("generated video has an invalid size")
	}
	data, err := io.ReadAll(io.LimitReader(file, limit+1))
	if err != nil {
		return nil, "", err
	}
	if len(data) == 0 || int64(len(data)) > limit {
		return nil, "", fmt.Errorf("generated video has an invalid size")
	}
	if item.MIME != "video/mp4" {
		return nil, "", fmt.Errorf("video service did not return an MP4")
	}
	return data, "video/mp4", nil
}

func (s *Server) discardExternalVideo(item db.Attachment) {
	file, err := s.media.Open(item)
	if err != nil {
		return
	}
	name := file.Name()
	_ = file.Close()
	_ = os.Remove(name)
}

func externalVideoProgressEmitter(progress func(string, int)) eventEmitter {
	if progress == nil {
		return nil
	}
	var mu sync.Mutex
	last := -1
	report := func(text string, percent int) {
		text = strings.TrimSpace(text)
		if text == "" {
			text = "영상 생성 중"
		}
		percent = max(0, min(100, percent))
		mu.Lock()
		defer mu.Unlock()
		if percent < last {
			percent = last
		}
		last = percent
		progress(text, percent)
	}
	return func(event string, payload any) error {
		if event != "tool_output" {
			return nil
		}
		fields, ok := payload.(map[string]any)
		if !ok {
			return nil
		}
		if state, ok := fields["progress"].(generationProgress); ok {
			if state.Event == "failed" {
				return nil
			}
			report(state.label(), externalVideoPercent(state))
			return nil
		}
		if delta, ok := fields["delta"].(string); ok && strings.TrimSpace(delta) != "" {
			mu.Lock()
			current := max(0, last)
			mu.Unlock()
			report(delta, current)
		}
		return nil
	}
}

func externalVideoPercent(state generationProgress) int {
	stepPercent := -1
	if state.Step != nil && state.Total != nil && *state.Total > 0 {
		step := max(0, min(*state.Step, *state.Total))
		stepPercent = step * 100 / *state.Total
	}
	span := func(low, high int) int {
		if stepPercent < 0 {
			return low
		}
		return low + (high-low)*stepPercent/100
	}
	switch state.Stage {
	case "queued":
		return 2
	case "preparing":
		return 5
	case "encode":
		return span(10, 20)
	case "release_encoder":
		return 22
	case "sample":
		return span(25, 75)
	case "release_sample_workspace":
		return 78
	case "decode_video":
		return 82
	case "release_video_vae":
		return 85
	case "decode_audio":
		return 88
	case "release_audio_vae":
		return 91
	case "save":
		return 94
	case "attaching":
		return 96
	case "attached":
		return 99
	}
	if state.Event == "idle" {
		return 99
	}
	return 5
}
