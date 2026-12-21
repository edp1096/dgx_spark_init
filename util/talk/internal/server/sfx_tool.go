package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
)

func (s *Server) registerSFXTool(reg *completionToolRegistry) {
	cfg, _ := s.snapshot()
	if s.media == nil || reg.sessionID == "" || cfg.Runtime.Mode != "managed" || !cfg.SupportEnabled("sfx") {
		return
	}
	reg.register(llm.Tool{Type: "function", Function: llm.ToolFunction{Name: "sfx_generate", Description: "Create a standalone sound effect or ambience WAV. Describe the sound in English, translating the user's request. Use music_generate for songs.", Parameters: json.RawMessage(`{"type":"object","properties":{"prompt":{"type":"string","minLength":1,"maxLength":1000},"duration_seconds":{"type":"number","minimum":0.1,"maximum":120,"default":3},"seed":{"type":"integer","minimum":0,"maximum":2147483647,"default":42}},"required":["prompt"],"additionalProperties":false}`)}}, func(ctx context.Context, call llm.ToolCall, _ []llm.Message, emit eventEmitter) (registeredToolResult, error) {
		data, _, err := s.runSFX(ctx, json.RawMessage(call.Function.Arguments), nil, call.ID, emit)
		if err != nil {
			return registeredToolResult{}, err
		}
		file, err := s.media.SaveReader(bytes.NewReader(data), "Generated-SFX.wav", "audio/wav", 44+120*44100*4)
		if err != nil {
			return registeredToolResult{}, err
		}
		return registeredToolResult{Result: fmt.Sprintf(`{"duration_seconds":%.4f,"sample_rate":44100,"channels":2}`, float64(len(data)-44)/176400), Attachments: []db.Attachment{file}}, nil
	})
}
