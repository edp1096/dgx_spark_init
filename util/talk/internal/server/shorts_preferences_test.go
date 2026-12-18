package server

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sparktalk/internal/llm"
	"strings"
	"testing"
)

func TestShortsNarratorOptIn(t *testing.T) {
	for _, test := range []struct {
		request string
		want    int
	}{
		{"60대 건강에 관한 쇼츠. 부부가 걷는 장면과 운동하는 장면", 0},
		{"남자와 여자 두 명이 나온다. 나레이션은 여성 한 명으로", 0},
		{"나레이터는 여러 명 말고 한 명", 0},
		{"여러 명의 나레이터를 쓰지 마", 0},
		{"두 장면을 세 컷씩, 내레이션을 넣어", 0},
		{"내레이터 두 명이 번갈아 읽어 줘", 2},
		{"여러명의 나레이터가 번갈아 읽어", 2},
		{"두 명의 여성 성우로 번갈아 읽어", 2},
		{"여성, 남성 목소리로 번갈아 가면서 읽어", 2},
		{"목소리 3개로 진행", 3},
		{"화자 네 명으로 제작해 줘", 4},
		{"make a short with two different narrators", 2},
		{"No multiple narrators", 0},
		{"네 목소리로 진행해", 0},
		{"네 명의 성우가 번갈아 읽도록", 4},
		{"다중 화자 사용하지 말고", 0},
	} {
		if got := shortsNarrators(test.request, ""); len(got) != test.want {
			t.Errorf("%s = %v, want %d", test.request, got, test.want)
		}
	}
}

func TestShortsMusicOptOut(t *testing.T) {
	for _, text := range []string{"배경음악 없이", "BGM 없음", "배경음악 추가하지 마", "음악을 사용하지 말고", "브금 빼줘", "BGM 꺼", "배경 음악은 사용 안 해", "음악 없이 두 장면으로", "배경음악 끄기", "음악 넣지마", "목소리만", "내레이션만 넣어", "음악은 깔지 말고", "음악 제외", "No BGM", "without background music", "narration only", "turn off the music"} {
		if !musicOff.MatchString(text) {
			t.Errorf("missed opt-out %q", text)
		}
	}
	for _, text := range []string{"음악에 관한 영상 만들어", "기본 배경음악 넣어", "목소리만 바꿔", "배경음악은 작게", "BGM을 끄지 마", "음악 없이 말하는 사람을 보여주되 배경 음악은 꼭 넣어줘"} {
		if !shortsMusicEnabled(text) {
			t.Errorf("unexpected opt-out %q", text)
		}
	}
}

func TestShortsUsesLatestUserMusicAndCast(t *testing.T) {
	var got shortsRequest
	_, reg := shortsToolTestServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			io.WriteString(w, `{"status":"ok"}`)
			return
		}
		if r.Method == "POST" && r.URL.Path == "/v1/projects" {
			if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
				t.Error(err)
			}
			http.Error(w, "test capture", 422)
			return
		}
		http.NotFound(w, r)
	})
	for _, tc := range []struct {
		request string
		bgm     bool
		cast    int
	}{
		{"평범한 쇼츠 만들어", true, 0}, {"브금 빼고 쇼츠 만들어", false, 0}, {"내레이터 두 명으로 쇼츠 만들어", true, 2},
	} {
		got = shortsRequest{}
		args := llm.ToolCall{Function: llm.FunctionCall{Arguments: `{"title":"여행","brief":"화자 여러 명. 배경음악 없이.","bgm":false}`}}
		msgs := []llm.Message{{Role: "user", Content: tc.request}, {Role: "user", Content: "다중 화자", ReferenceContext: true}}
		_, _ = reg.handlers["shorts_generate"](context.Background(), args, msgs, func(string, any) error { return nil })
		if got.Title != "여행" || got.BGM != tc.bgm || len(got.Narrators) != tc.cast {
			t.Errorf("user %q got %+v", tc.request, got)
		}
	}
}

func TestShortsCaptionPreferences(t *testing.T) {
	for _, tc := range []struct {
		text         string
		voice, music bool
	}{
		{"나레이션 없이 자막과 음악만 제작은 필요하겠다.", false, true},
		{"자막과 음악만으로 30초 쇼츠 만들어줘", false, true},
		{"나레이션 없는 쇼츠 제작", false, true},
		{"목소리는 넣지 않고 자막과 배경 음악만 넣어줘", false, true},
		{"내레이션은 추가하지 마", false, true},
		{"남성 내레이션 없이 여성 목소리로", true, true},
		{"목소리 없이 쇼츠 만들어", false, true},
		{"음성 해설은 빼고", false, true},
		{"나레이션 넣지 말고 장면마다 설명을 자막으로 넣어", false, true},
		{"배경음악과 자막만", false, true},
		{"자막+BGM만 넣어서", false, true},
		{"remove narration", false, true},
		{"subtitles and music only", false, true},
		{"no voice-over", false, true},
		{"무음 영상으로 만들어 줘", false, false},
		{"자막만 넣어줘. 브금 없이", false, false},
		{"나레이션도 음악도 없이 만들어", false, false},
		{"음악과 내레이션을 모두 빼고", false, false},
		{"나레이션은 빼되 BGM은 유지해줘", false, true},
		{"내레이션만 넣어", true, false},
		{"나레이션 빼지 마", true, true},
		{"무음으로 하려다 바꿨어. 다시 내레이션 넣어줘. 배경음악도 넣어줘", true, true},
		{"자막만 변경해줘", true, true},
		{"목소리만 바꿔줘", true, true},
		{"나레이션은 여성 한 명", true, true},
		{"음악에 대한 쇼츠", true, true},
		{"제목 색상만 고쳐줘", true, true},
	} {
		a := shortsRequest{BGM: true, VoicePreset: "sohee", Narrators: []string{"sohee", "ryan"}}
		a.applyShortsAudio(tc.text)
		if (a.NarrationEnabled == nil || *a.NarrationEnabled) != tc.voice || a.BGM != tc.music || (!tc.voice && (a.VoicePreset != "" || len(a.Narrators) > 0)) {
			t.Errorf("request %q narration=%v music=%t cast=%v", tc.text, a.NarrationEnabled == nil || *a.NarrationEnabled, a.BGM, a.Narrators)
		}
	}
	if shortsNarrationPreference("자막만 조금 위로 올려") != nil {
		t.Fatal("visual-only edit reset narration preference")
	}
}

func TestShortsCaptionUserOverridesPlanner(t *testing.T) {
	var request map[string]any
	s, reg := shortsToolTestServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			io.WriteString(w, `{"status":"ok"}`)
			return
		}
		if r.URL.Path == "/v1/projects" || r.URL.Path == "/v1/project-tools" {
			request = nil
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
				t.Error(err)
			}
			http.Error(w, "captured", 422)
			return
		}
		http.NotFound(w, r)
	})
	for _, tc := range []struct{ tool, args string }{
		{"shorts_generate", `{"title":"산책","brief":"목소리는 남성으로","voice_preset":"ryan","narration_enabled":true,"bgm":false}`},
		{"shorts_project", `{"action":"draft","brief":"남자가 읽는다","narration_enabled":true,"plan":{"narration_enabled":true},"bgm":false}`},
	} {
		request = nil
		msgs := []llm.Message{{Role: "user", Content: "이전에는 남녀로"}, {Role: "user", Content: "나레이션 없이 자막과 음악만으로 쇼츠 만들어"}, {Role: "user", Content: "배경음악 빼고 내레이션 넣어줘", ReferenceContext: true}}
		_, _ = reg.handlers[tc.tool](context.Background(), llm.ToolCall{Function: llm.FunctionCall{Arguments: tc.args}}, msgs, func(string, any) error { return nil })
		if request["narration_enabled"] != false || request["bgm"] != true || request["voice_preset"] != nil {
			t.Errorf("user preferences lost %s %+v", tc.tool, request)
		}
		if plan, ok := request["plan"].(map[string]any); ok && plan["narration_enabled"] != nil {
			t.Error("model overrode production settings")
		}
	}
	request = nil
	a := llm.ToolCall{Function: llm.FunctionCall{Arguments: `{"title":"산책","brief":"자막과 음악만","narration_enabled":false}`}}
	_, _ = reg.handlers["shorts_generate"](context.Background(), a, []llm.Message{{Role: "user", Content: "산책 쇼츠 만들어줘"}}, func(string, any) error { return nil })
	if request["title"] != "산책" || request["narration_enabled"] == false {
		t.Errorf("planner silenced an ordinary short: %v", request)
	}
	w := httptest.NewRecorder()
	s.shortsAPI(w, httptest.NewRequest("POST", "/api/shorts?session_id=session", strings.NewReader(`{"title":"봄","brief":"산책 영상","narration_enabled":false,"voice_preset":"sohee","scenes":[{"title":"꽃","caption":"꽃이 핍니다."}]}`)))
	if request["title"] != "봄" || request["narration_enabled"] != false || request["bgm"] != true || request["voice_preset"] != nil {
		t.Errorf("direct POST lost mode: %s %v", w.Body.String(), request)
	}
}
