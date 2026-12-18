package server

import (
	"context"
	"strings"
	"testing"

	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"sparktalk/internal/modelidentity"
	"sparktalk/internal/orchestrator"
)

func TestEXL3SpeechRequestSkipsMediaOnlyOnOpeningTurn(t *testing.T) {
	model := modelidentity.Qwen38FNEXL3
	text := func(s string) llm.Message { return llm.Message{Role: "user", Content: s} }
	ctx := context.Background()
	skips := func(ctx context.Context, msg ...llm.Message) bool {
		return turnToolContext(ctx, model, msg).Value(skipVisualGenerationKey{}) == true
	}
	for _, phrase := range []string{"안녕하세요 해봐", "푸른 바다해봐", "좋은 아침이라고 말해 주세요", "가을 하늘 해 봐!", "안녕이라고 해줘"} {
		if !skips(ctx, llm.Message{Role: "system", Content: "history", ReferenceContext: true}, text(phrase)) {
			t.Errorf("media tools allowed for %q", phrase)
		}
	}
	for _, phrase := range []string{"오늘 주요뉴스", "고양이 그림 해봐", "저 사진 보정해봐", "새 로고 디자인해봐", "강아지 영상으로 해봐", "제주 여행 쇼츠 해봐", "내 목소리로 해봐", "노래 작곡해봐", "그려줘", "다시 해봐", "이어 해봐", "이거 계속 해봐", "바다 이미지 생성해봐", "영상으로 움직이게 해봐", "@skill:demo 안녕하세요 해봐", "이미지 만들어\n안녕 해봐", "make an image 해봐"} {
		if skips(ctx, text(phrase)) {
			t.Errorf("restricted delegated or media request %q", phrase)
		}
	}
	if !skips(ctx, llm.Message{Role: "user", Content: []map[string]any{{"type": "text", "text": "반가워 해봐"}}}) {
		t.Fatal("text-only context preview disagreed with generation")
	}
	ask := text("반가워 해봐")
	if skips(ctx, text("그림을 만들어"), llm.Message{Role: "assistant", Content: "어떤 그림?"}, ask) ||
		skips(ctx, llm.Message{Role: "user", Content: []map[string]any{{"type": "text", "text": "반가워 해봐"}, {"type": "image_url"}}}) ||
		skips(context.WithValue(ctx, workflowStageKey{}, &workflowStage{}), ask) ||
		skips(context.WithValue(ctx, steeringContinuationKey{}, true), ask) ||
		turnToolContext(ctx, "another-model", []llm.Message{ask}).Value(skipVisualGenerationKey{}) != nil {
		t.Fatal("guard leaked to follow-up, attachment, workflow, steering or unrelated model")
	}
}

func TestEXL3SpeechRequestPreservesWebAndExplicitImageTools(t *testing.T) {
	s, _ := testImageServer(t)
	catalog, err := orchestrator.LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	const model = modelidentity.Qwen38FNEXL3
	s.cfg = config.Config{Runtime: config.RuntimeConfig{Mode: "managed", ActiveBundle: model, Catalog: &catalog}}
	s.cfg.Image.Enabled = true
	s.cfg.Image.Mode = "reference"
	tools := config.ToolsConfig{Enabled: true, SkillsEnabled: true, SearchResults: 3, Timeout: "3s"}
	makeTools := func(request string) completionToolRegistry {
		ctx := turnToolContext(context.Background(), model, []llm.Message{{Role: "user", Content: request}})
		return newCompletionToolRegistryForContext(ctx, s, "session", tools, true, func(db.Attachment) error { return nil })
	}
	ordinary := makeTools("한라산을 그려줘")
	spoken := makeTools("한라산 최고해봐")
	for _, name := range []string{"image_generate", "video_generate", "clip_produce", "shorts_generate"} {
		if ordinary.handlers[name] == nil || spoken.handlers[name] != nil {
			t.Error("unexpected handler", name)
		}
		for _, def := range spoken.definitions {
			if def.Function.Name == name {
				t.Error("unexpected definition", name)
			}
		}
	}
	if strings.Contains(strings.Join(spoken.prompts, "\n"), "You can generate images, compose") {
		t.Fatal("image prompt remains")
	}
	for _, r := range []completionToolRegistry{ordinary, spoken, makeTools("오늘 주요뉴스")} {
		if r.err != nil || r.handlers["web_search"] == nil || r.handlers["web_fetch"] == nil {
			t.Fatal("web tools missing", r.err)
		}
	}
}
