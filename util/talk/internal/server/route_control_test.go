package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"sparktalk/internal/config"
	"sparktalk/internal/llm"
)

func TestTalkControlLoadsOnlyMissingFamily(t *testing.T) {
	s := titleTestServer(t)
	rounds := 0
	b := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Tools    []llm.Tool
			Messages []llm.Message
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		rounds++
		names := toolNames(req.Tools)
		has := func(n string) bool { return slices.Contains(names, n) }
		w.Header().Set("Content-Type", "text/event-stream")
		if rounds == 1 {
			if !has("talk_control") || has("session_title") || has("session_folder") {
				t.Error(names)
			}
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"discover","type":"function","function":{"name":"talk_control","arguments":"{\"family\":\"session\"}"}}]},"finish_reason":"tool_calls"}]}`)
		} else {
			if !has("session_title") || !has("session_folder") || has("conversation_search") || !has("web_search") {
				t.Error(names)
			}
			if !strings.Contains(fmt.Sprint(req.Messages[0].Content), "session_folder") || req.Messages[len(req.Messages)-1].Role != "tool" {
				t.Error("missing prompt or discovery result")
			}
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}`)
		}
		fmt.Fprintln(w, "data: [DONE]")
	}))
	defer b.Close()
	out, err := runCompletionLoopForSession(s, "current", context.Background(), llm.New(b.URL, "sample", ""), []llm.Message{{Role: "user", Content: "오늘 날씨"}}, "sample", "none", "", config.ToolsConfig{Enabled: true, Selection: "adaptive", MaxRounds: 1}, true, func(string, any) error { return nil })
	if err != nil || out.Content != "done" || rounds != 2 || len(out.ToolTrace) != 1 || out.ToolTrace[0].Error != "" {
		t.Fatalf("%+v %v", out, err)
	}
	if a, _ := s.db.Session("current"); a.Title != "새 대화" || a.GroupID != "" {
		t.Error("discovery changed session")
	}
}
func TestControlScopeAndMedia(t *testing.T) {
	s := titleTestServer(t)
	r := newCompletionToolRegistry(s, "current", config.ToolsConfig{}, false, nil)
	p := s.planTools(context.Background(), "adaptive", []llm.Message{{Role: "user", Content: "안녕"}}, r, false)
	p.apply(&r)
	for _, a := range []string{`{"family":"web"}`, `{"family":"ssh"}`, `{"family":"session","action":"delete"}`, `{}`} {
		if _, e := r.execute(context.Background(), llm.ToolCall{Function: llm.FunctionCall{Name: "talk_control", Arguments: a}}, nil, nil); e == nil {
			t.Error(a)
		}
	}
	n := p.withFamilies([]string{"media", "session"})
	if n.keep["web_search"] || p.keep["session_title"] || !n.keep["session_title"] {
		t.Fatal("permissions or plan mutated")
	}
	for _, tc := range []struct {
		text string
		want []string
		omit string
	}{
		{"검격 효과음 만들어", []string{"sfx_generate"}, "music_generate"},
		{"게임 BGM과 타격음 만들어", []string{"music_generate", "sfx_generate"}, "video_generate"},
		{"음악 만들어", []string{"music_generate"}, "video_generate"},
		{"게임 BGM 루핑용 음악 생성", []string{"music_generate", "music_loop"}, "video_generate"},
		{"이음매 루핑해줘", []string{"music_loop"}, "music_generate"},
		{"뉴스로 쇼츠 제작해", []string{"shorts_assets", "shorts_generate"}, "video_generate"},
		{"사진으로 영상 만들어", []string{"image_generate", "video_generate", "clip_produce"}, "music_generate"},
		{"영상과 음악을 만들어", []string{"music_generate", "video_generate", "shorts_generate"}, "image_generate"},
		{"https://example.com 영상 확인", routeFamilies["media"], ""},
		{"첨부 영상 편집", routeFamilies["media"], ""},
	} {
		keep := map[string]bool{}
		for _, n := range routeFamilies["media"] {
			keep[n] = true
		}
		focusMedia(tc.text, keep)
		for _, n := range tc.want {
			if !keep[n] {
				t.Errorf("%s missing %s", tc.text, n)
			}
		}
		if keep[tc.omit] {
			t.Error(tc)
		}
	}
}
