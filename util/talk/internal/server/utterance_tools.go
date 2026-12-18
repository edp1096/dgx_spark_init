package server

import (
	"context"
	"strings"
	"unicode/utf8"

	"sparktalk/internal/llm"
	"sparktalk/internal/modelidentity"
)

type skipVisualGenerationKey struct{}

// An isolated "…해 봐" can be mistaken for an image request when generation
// skills are advertised. Limit the guard to short EXL3 opening turns. Preserve
// explicit media requests, attachment edits, selected skills and follow-ups.
func turnToolContext(ctx context.Context, model string, messages []llm.Message) context.Context {
	if modelidentity.CanonicalID(model) != modelidentity.Qwen38FNEXL3 || len(messages) == 0 {
		return ctx
	}
	if _, stage := ctx.Value(workflowStageKey{}).(*workflowStage); stage || ctx.Value(steeringContinuationKey{}) == true {
		return ctx
	}
	last := messages[len(messages)-1]
	if last.Role != "user" || last.ReferenceContext || len(requestedSkills(messages)) > 0 {
		return ctx
	}
	switch parts := last.Content.(type) {
	case string:
	case []map[string]any: // budget previews wrap plain text in a single part
		if len(parts) != 1 || parts[0]["type"] != "text" {
			return ctx
		}
	default:
		return ctx
	}
	for _, previous := range messages[:len(messages)-1] {
		if previous.Role != "system" {
			return ctx
		}
	}
	text := strings.ToLower(strings.TrimSpace(currentTitleRequestText(messages)))
	if utf8.RuneCountInString(text) > 64 || strings.ContainsAny(text, "\n\r") {
		return ctx
	}
	trimmed := strings.TrimRight(text, ".!?~。")
	head, joined := strings.CutSuffix(trimmed, "해봐")
	words := len(strings.Fields(head))
	if !shortUtterance(messages) && (!joined || words < 2 || words > 3) {
		return ctx
	}
	if standaloneImageRequest(text) || clipIntentCandidate(text) || shortsIntentCandidate(text) || voiceReferenceIntent(text) {
		return ctx
	}
	for _, word := range []string{
		"이어", "그리", "그려", "그림", "짤", "합성", "보정", "편집", "시각화", "생성", "제작", "만들",
		"디자인", "캐릭터", "렌더", "로고", "웹툰", "만화", "배경", "영상", "동화상", "움짤", "애니", "클립",
		"쇼츠", "음성", "목소리", "소리", "녹음", "노래", "음악", "오디오", "작곡", "더빙", "낭독", "합주",
		"tts", "voice", "music", "generate", "render", "edit", "video", "clip", "shorts", "animate",
		"artwork", "logo", "http://", "https://",
	} {
		if strings.Contains(text, word) {
			return ctx
		}
	}
	return context.WithValue(ctx, skipVisualGenerationKey{}, true)
}
