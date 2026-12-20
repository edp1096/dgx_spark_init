package server

import (
	"context"
	"reflect"
	"testing"

	"sparktalk/internal/llm"
)

func TestResumeSelection(t *testing.T) {
	var s *Server
	r := completionToolRegistry{sessionID: "current"}
	for _, n := range []string{"web_search", "web_fetch", "web_collect", "attachment_read", "image_generate", "session_folder", "session_title", "music_generate", "context_read"} {
		r.definitions = append(r.definitions, testToolDefinition(n))
	}
	for _, tc := range []struct{ q, want, omit string }{
		{"오늘 서울 날씨", "web_search", "web_collect"},
		{"대화 제목을 겨울 음악으로 바꿔", "session_title", "music_generate"},
		{"음악을 만들고 이 방을 음악 폴더로 이동해", "music_generate", "web_search"},
		{"웹에서 최근 소식을 조사해서 그림을 그려", "web_search", "session_title"},
		{"동적 페이지를 웹 검색으로 수집해", "web_collect", "session_folder"},
	} {
		m := []llm.Message{{Role: "user", Content: tc.q}, {Role: "assistant", Content: "작업 중"}, {Role: "user", Content: "계속"}}
		first := s.planTools(context.Background(), "adaptive", m[:1], r, false)
		if !first.keep[tc.want] || first.keep[tc.omit] {
			t.Errorf("%s %v", tc.q, first.keep)
		}
		if mediaNeedsContext.MatchString(tc.q) {
			continue
		}
		for i := 0; i < 2; i++ {
			next := s.planTools(context.Background(), "adaptive", m, r, false)
			if !reflect.DeepEqual(first.keep, next.keep) || currentTitleRequestText(m) != "계속" {
				t.Errorf("changed %s: %v", tc.q, next)
			}
			m = append(m, m[1:3]...)
		}
	}
}
func TestResumeGuard(t *testing.T) {
	plain := llm.Message{Role: "user", Content: "계속"}
	q := llm.Message{Role: "user", Content: "오늘 날씨"}
	a := llm.Message{Role: "assistant", Content: "답변"}
	source := "원문"
	for _, m := range [][]llm.Message{
		{plain}, {q, a, {Role: "user", Content: "계속 번역해"}},
		{q, {Role: "assistant", Content: "답변", ToolCalls: []llm.ToolCall{{}}}, plain},
		{{Role: "user", Content: "첨부 본문", UserRequest: &source}, a, plain},
		{{Role: "user", Content: "https://example.com"}, a, plain},
		{q, {Role: "assistant", Content: "자료", ReferenceContext: true}, plain},
		{q, a, {Role: "user", Content: "계속", UserRequest: &source}},
	} {
		if resumeQuery(m) != nil {
			t.Errorf("unsafe reuse %+v", m)
		}
	}
}
