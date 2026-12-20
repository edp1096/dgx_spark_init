package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strings"
	"time"

	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"sparktalk/internal/orchestrator"
)

const musicModelID = orchestrator.ACEMusicV1Flash

// Allow a 120-second stereo PCM24 master at 48 kHz and room for WAV headers.
const maxMusicWAVBytes = 120*48000*2*3 + (64 << 10)

var musicLanguage = regexp.MustCompile(`^[a-z]{2,3}$`)

type musicRequest struct {
	Model    string `json:"model"`
	Prompt   string `json:"prompt"`
	Duration int    `json:"duration_seconds"`
	Seed     int    `json:"seed"`
	BPM      *int   `json:"bpm,omitempty"`
	Lyrics   string `json:"lyrics,omitempty"`
	Language string `json:"language,omitempty"`
}

type musicResponse struct {
	Audio    string          `json:"audio"`
	MIME     string          `json:"mime_type"`
	Metadata json.RawMessage `json:"metadata"`
}

func (s *Server) generateMusic(ctx context.Context, a musicRequest) (result musicResponse, resultErr error) {
	return s.generateMusicWithProgress(ctx, a, "", nil)
}

func (s *Server) generateMusicWithProgress(ctx context.Context, a musicRequest, callID string, emit eventEmitter) (result musicResponse, resultErr error) {
	cfg, _ := s.snapshot()
	if cfg.SupportDisabled("music-ace") {
		return result, fmt.Errorf("현재 모델 세트에서는 음악 생성을 제외했습니다")
	}
	if a.Model == "" {
		a.Model = musicModelID
	}
	if a.Duration == 0 {
		a.Duration = 30
	}
	if a.Model != musicModelID {
		return result, fmt.Errorf("지원하지 않는 음악 모델")
	}
	a.Prompt = strings.TrimSpace(a.Prompt)
	a.Lyrics = strings.TrimSpace(a.Lyrics)
	a.Language = strings.ToLower(strings.TrimSpace(a.Language))
	if a.Language != "" && !musicLanguage.MatchString(a.Language) {
		return result, fmt.Errorf("가사 언어는 ko, en 같은 2~3자리 언어 코드로 지정하세요")
	}
	if a.Lyrics == "" {
		a.Language = ""
	}
	if n := len([]rune(a.Prompt)); n < 5 || n > 2000 || n+len([]rune(a.Lyrics)) > 4096 {
		return result, fmt.Errorf("음악 설명은 5~2000자, 설명과 가사는 합계 4096자 이내로 입력하세요")
	}
	if a.Duration < 1 || a.Duration > 120 || a.Seed < 0 || a.Seed > 2147483647 || (a.BPM != nil && (*a.BPM < 30 || *a.BPM > 300)) {
		return result, fmt.Errorf("음악 입력·길이·시드·BPM을 확인하세요")
	}
	id, stop := startGenerationProgress(ctx, strings.TrimRight(cfg.SupportEndpoint("music-ace"), "/"), callID, "music", emit)
	defer stop()
	release, err := s.acquireWorkload(ctx, "extra-music-ace")
	if err != nil {
		return result, err
	}
	defer finishWorkload(release, &resultErr)
	cfg, _ = s.snapshot()
	raw, _ := json.Marshal(a)
	req, err := http.NewRequestWithContext(ctx, "POST", strings.TrimRight(cfg.SupportEndpoint("music-ace"), "/")+"/v1/music/generate", bytes.NewReader(raw))
	if err != nil {
		return result, err
	}
	if id != "" {
		req.Header.Set("X-SparkTalk-Request-ID", id)
	}
	req.Header.Set("Content-Type", "application/json")
	response, err := (&http.Client{Timeout: 31 * time.Minute}).Do(req)
	if err != nil {
		return result, err
	}
	defer response.Body.Close()
	if response.StatusCode != 200 {
		raw, _ := io.ReadAll(io.LimitReader(response.Body, 8000))
		var body struct {
			Detail string `json:"detail"`
		}
		if response.StatusCode == http.StatusBadGateway && json.Unmarshal(raw, &body) == nil && strings.HasPrefix(body.Detail, "MUSIC_QUALITY_REJECTED ") {
			// Only this explicit worker rejection allows a new shorts candidate.
			line, _, _ := strings.Cut(body.Detail, "\n")
			return result, fmt.Errorf("%s", strings.TrimSpace(line))
		}
		return result, fmt.Errorf("음악 생성 HTTP %d: %s", response.StatusCode, raw)
	}
	if err = json.NewDecoder(io.LimitReader(response.Body, 48<<20)).Decode(&result); err != nil {
		return musicResponse{}, err
	}
	var meta struct {
		Model        string `json:"model"`
		Backend      string `json:"backend"`
		Config       string `json:"config"`
		Instrumental *bool  `json:"instrumental"`
	}
	if result.MIME != "audio/wav" || result.Audio == "" || json.Unmarshal(result.Metadata, &meta) != nil ||
		meta.Model != musicModelID || meta.Backend != "ace-music" || meta.Config != "ACE-Music-V1-Flash" ||
		meta.Instrumental == nil || *meta.Instrumental != (a.Lyrics == "") {
		return musicResponse{}, fmt.Errorf("음악 생성 응답이 요청과 일치하지 않습니다")
	}
	return result, nil
}

func (s *Server) registerMusicTool(reg *completionToolRegistry) {
	cfg, _ := s.snapshot()
	if cfg.SupportDisabled("music-ace") {
		return
	}
	reg.addToolPrompt("music_generate", "Use music_generate for requested standalone instrumentals, BGM or songs. Omit lyrics and language for instrumentals. Only include lyrics for requested singing. Preserve supplied lyrics and line breaks, and set language to the vocal language (ko for Korean). Keep prompt and lyrics within 4096 characters combined. Report measured duration. Mention the music model only when explicitly asked. Do not add credits, watermarks or promotional links. Audio metrics cannot guarantee vocal quality or absence of vocals. For video BGM use shorts tools with music.kind=generated, model="+musicModelID+" and an instrumental prompt. Respect music opt-outs. Never substitute another model or synthetic notes.")
	reg.register(llm.Tool{Type: "function", Function: llm.ToolFunction{Name: "music_generate", Description: "Generate and attach WAV audio. Defaults to a 30-second instrumental. Add lyrics for a song with vocals. Wait for completion without submitting duplicate calls.", Parameters: json.RawMessage(`{"type":"object","properties":{"model":{"type":"string","enum":["` + musicModelID + `"]},"prompt":{"type":"string","minLength":5,"maxLength":2000},"duration_seconds":{"type":"integer","minimum":1,"maximum":120},"seed":{"type":"integer","minimum":0,"maximum":2147483647},"bpm":{"type":"integer","minimum":30,"maximum":300},"lyrics":{"type":"string","maxLength":4091,"description":"Only for vocals. Combined prompt and lyrics limit is 4096 characters."},"language":{"type":"string","pattern":"^[a-z]{2,3}$","description":"Vocal language code, e.g. ko or en."}},"required":["prompt"],"additionalProperties":false}`)}}, func(ctx context.Context, call llm.ToolCall, _ []llm.Message, emit eventEmitter) (registeredToolResult, error) {
		a := musicRequest{Seed: 42}
		decoder := json.NewDecoder(strings.NewReader(call.Function.Arguments))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&a); err != nil {
			return registeredToolResult{}, err
		}
		result, err := s.generateMusicWithProgress(ctx, a, call.ID, emit)
		if err != nil {
			return registeredToolResult{}, err
		}
		data, err := base64.StdEncoding.DecodeString(result.Audio)
		if err != nil || len(data) > maxMusicWAVBytes {
			return registeredToolResult{}, fmt.Errorf("음악 WAV 응답 오류")
		}
		var metadata struct {
			SHA256 string `json:"sha256"`
		}
		if json.Unmarshal(result.Metadata, &metadata) != nil || metadata.SHA256 != fmt.Sprintf("%x", sha256.Sum256(data)) {
			return registeredToolResult{}, fmt.Errorf("생성한 음악의 WAV 파일 해시가 일치하지 않습니다")
		}
		attachment, err := s.media.SaveReader(bytes.NewReader(data), "Generated-music.wav", "audio/wav", maxMusicWAVBytes)
		if err != nil {
			return registeredToolResult{}, err
		}
		return registeredToolResult{Result: string(result.Metadata), Attachments: []db.Attachment{attachment}}, nil
	})
}
