package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"sparktalk/internal/config"
	"sparktalk/internal/llm"
)

func TestRepeatDetector(t *testing.T) {
	for _, tt := range []struct {
		body string
		loop bool
	}{
		{strings.Repeat("ㅋ", 48), true},
		{"문장 뒤에 " + strings.Repeat("계속 다시 확인합니다. ", 18) + "그만", true},
		{strings.Repeat("\n        finishJob()\n", 4), false},
		{strings.Repeat(" ", 120), false},
		{strings.Repeat(" ", 2049), true},
		{strings.Repeat("-", 500), false},
		{strings.Repeat("|---:", 80), false},
		{strings.Repeat("ㅋㅋ", 8), false},
		{strings.Repeat("a", 400), true},
		{strings.Repeat("테스트\n", 12), false},
		{"✅" + strings.Repeat("👍😀hi", 45), true},
	} {
		var split, all repeatDetector
		found := false
		for _, r := range tt.body {
			if split.push(string(r)) {
				found = true
				break
			}
		}
		if found != tt.loop || all.push(tt.body) != tt.loop {
			t.Errorf("want %v for %.50q", tt.loop, tt.body)
		}
	}
}

func TestBrokenRepeatEnding(t *testing.T) {
	for _, tc := range []struct {
		content string
		broken  bool
	}{
		{strings.Repeat("ㅋ", 10), true},
		{strings.Repeat("ㅜ", 9), false},
		{strings.Repeat("ㅎ", 10) + "\n안녕하세요!", false},
		{strings.Repeat("ㅋ", 10) + "\n원문�const", true},
		{"코딩 시 대체 문자 �를 처리합니다", false},
		{strings.Repeat("-", 110), false},
		{strings.Repeat("🙂", 15), false},
	} {
		if brokenRepeatEnding(tc.content) != tc.broken {
			t.Error(tc.content)
		}
	}
}

func TestShortUtterance(t *testing.T) {
	for _, tc := range []struct {
		prompt string
		want   bool
	}{
		{"안녕 해봐.", true}, {"파란 하늘이라고 해 봐.", true}, {"‘문을 열어 주세요’라고 말해줘.", true},
		{"코드를 분석해봐", false}, {"주요 소식을 오늘 날짜 기준으로 검색해서 요약해 봐", false},
		{"문단을 번역해줘", false}, {"문단\n안녕 해봐", false}, {"해봐", false},
	} {
		m := []llm.Message{{Role: "user", Content: tc.prompt}}
		if shortUtterance(m) != tc.want {
			t.Error(tc.prompt)
		}
		if shortUtterance(append(m, llm.Message{Role: "tool", Content: "result"})) {
			t.Error("tool was treated as a literal request")
		}
	}
}

func TestRepetitionRecovery(t *testing.T) {
	for _, mode := range []string{"answer", "shortReply", "shortBroken", "reasoning", "afterTool", "continued", "twice", "cancel", "intentional", "otherModel", "partialTool", "unexpectedTool", "network", "emptyFinal"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			var n atomic.Int32
			loop := strings.Repeat("ㅋ", 48)
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req struct {
					Messages []llm.Message  `json:"messages"`
					Options  map[string]any `json:"chat_template_kwargs"`
					Tools    []llm.Tool     `json:"tools"`
				}
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
					return
				}
				i := n.Add(1)
				w.Header().Set("Content-Type", "text/event-stream")
				send := func(key, text, finish string) {
					fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{%q:%q},\"finish_reason\":%q}]}\n\n", key, text, finish)
				}
				tool := func() {
					fmt.Fprintln(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"one","type":"function","function":{"name":"web_fetch","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`)
				}
				if mode == "network" {
					send("content", "partial", "")
					return
				}
				defer fmt.Fprintln(w, "data: [DONE]")
				first := int32(1)
				switch mode {
				case "afterTool", "continued", "emptyFinal":
					first++
					if i == 1 {
						switch mode {
						case "afterTool":
							send("reasoning_content", "earlier", "")
							tool()
						case "continued":
							send("content", "prefix", "length")
						case "emptyFinal":
							send("reasoning_content", "earlier", "stop")
						}
						return
					}
				}
				if i == first || mode == "twice" {
					if mode == "shortBroken" {
						send("content", strings.Repeat("ㅋ", 10), "stop")
						return
					}
					if mode == "partialTool" {
						fmt.Fprintln(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"broken","type":"function","function":{"name":"web_fetch","arguments":"{"}}]}}]}`)
					}
					key := "content"
					if mode == "reasoning" {
						key = "reasoning_content"
					}
					send(key, strings.Repeat("ㅋ", 21), "")
					send(key, strings.Repeat("ㅋ", 27), "stop")
					return
				}
				if i > first+1 || len(req.Tools) > 0 || req.Options["thinking"] != (mode != "reasoning" && mode != "shortReply" && mode != "shortBroken") {
					t.Errorf("retry %d options=%v tools=%d", i, req.Options, len(req.Tools))
				}
				if mode == "shortReply" || mode == "shortBroken" {
					if len(req.Messages) != 2 || req.Messages[0].Content != "안녕 해봐." || req.Messages[1].Content != utteranceReminder {
						t.Errorf("lost original request or missed short reply reminder")
					}
				}
				raw, _ := json.Marshal(req.Messages)
				if strings.Contains(string(raw), "ㅋ") || strings.Contains(string(raw), "broken") {
					t.Error("abandoned generation sent back")
				}
				if mode == "afterTool" && !strings.Contains(string(raw), `"tool_call_id":"one"`) {
					t.Errorf("dropped tool evidence %s", raw)
				}
				if mode == "unexpectedTool" {
					tool()
					return
				}
				send("content", "ok", "stop")
			}))
			defer backend.Close()
			modelType, effort, user := "deepseek-v4", "off", "test"
			if mode == "shortReply" || mode == "shortBroken" {
				user = "안녕 해봐."
			}
			if mode == "otherModel" {
				modelType = "generic"
			}
			if mode == "intentional" {
				user = "ㅋ를 48번 반복해줘"
			}
			if mode == "reasoning" {
				effort = "max"
			}
			enabled := mode == "afterTool" || mode == "partialTool" || mode == "unexpectedTool"
			var discards, retries, started int
			result, err := runCompletionLoop(ctx, llm.New(backend.URL, "model", "", modelType), []llm.Message{{Role: "user", Content: user}}, "model", effort, "", config.ToolsConfig{Enabled: enabled, MaxRounds: 4, Timeout: "1s"}, enabled, func(kind string, p any) error {
				switch kind {
				case "generation_begin":
					if p.(map[string]bool)["retry"] {
						retries++
					}
				case "generation_discard":
					discards++
					if mode == "cancel" {
						cancel()
					}
				case "tool_start":
					started++
				}
				return nil
			})
			if mode == "afterTool" {
				if started != 1 || len(result.ToolTrace) != 1 || result.Reasoning != "earlier" {
					t.Fatalf("replayed/lost evidence: %+v", result)
				}
			} else if started != 0 {
				t.Fatal("unexpected tool execution")
			}
			switch mode {
			case "network":
				if err == nil || n.Load() != 1 || result.Content != "partial" {
					t.Fatalf("%+v %v", result, err)
				}
			case "intentional", "otherModel":
				if err != nil || n.Load() != 1 || result.Content != loop || discards != 0 {
					t.Fatalf("%+v %v", result, err)
				}
			case "twice":
				if !errors.Is(err, errRepetition) || n.Load() != 2 || discards != 2 || retries != 1 || result.Content != "" {
					t.Fatalf("%+v %v", result, err)
				}
			case "cancel":
				if !errors.Is(err, context.Canceled) || n.Load() != 1 {
					t.Fatal(err, n.Load())
				}
			case "unexpectedTool":
				if err == nil || n.Load() != 2 {
					t.Fatal(err, n.Load())
				}
			default:
				want := "ok"
				if mode == "continued" {
					want = "prefixok"
				}
				if err != nil || result.Content != want || retries != 1 || discards != 1 || strings.Contains(result.Reasoning, "ㅋ") {
					t.Fatalf("%+v %v retries=%d discards=%d", result, err, retries, discards)
				}
			}
		})
	}
}

func TestRepetitionBeforeBufferedText(t *testing.T) {
	const model = "DeepSeek-V4.1-Flash-TF"
	for _, tc := range []struct {
		kind           string
		input          string
		enabled, guard bool
	}{
		{"deepseek-v4", "말해 봐", true, true},
		{"deepseek-v4", "100번 반복해 줘", false, false},
		{"deepseek-v4", "ㅋ 100번 반복", false, false},
		{"deepseek-v4", "Hello 50회 반복", false, false},
		{"qwen38fn_exl3", "말해 봐", false, false},
	} {
		t.Run(tc.kind+tc.input, func(t *testing.T) {
			var n atomic.Int32
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req struct {
					Options map[string]any `json:"stream_options"`
				}
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
					return
				}
				if (req.Options["tensorfold_token_stream_version"] == float64(1)) != tc.enabled || req.Options["include_usage"] != true {
					t.Errorf("options: %v", req.Options)
				}
				w.Header().Set("Content-Type", "text/event-stream")
				if n.Add(1) == 1 {
					for i := 0; i < 24; i++ {
						fmt.Fprintln(w, `data: {"object":"tensorfold.token.chunk","token_ids":[151,89,151,89]}`)
					}
				}
				fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}`)
				fmt.Fprintln(w, "data: [DONE]")
			}))
			defer backend.Close()
			res, err := runCompletionLoop(context.Background(), llm.New(backend.URL, model, "", tc.kind), []llm.Message{{Role: "user", Content: tc.input}}, model, "off", "", config.ToolsConfig{}, false, func(string, any) error { return nil })
			if err != nil || res.Content != "done" || (n.Load() == 2) != tc.guard {
				t.Fatalf("calls=%d result=%+v err=%v", n.Load(), res, err)
			}
		})
	}
}

func TestDeepSeekTokenStreamFallback(t *testing.T) {
	const model = "DeepSeek-V4.1-Flash-TF"
	for _, tc := range []struct {
		name, model, detail string
		status              int
		fallback            bool
	}{
		{"badRequest", model, "unknown stream_options.tensorfold_token_stream_version", 400, true},
		{"validation", model, "extra input tensorfold_token_stream_version", 422, true},
		{"unrelated", model, "input too long", 400, false},
		{"server", model, "tensorfold_token_stream_version error", 500, false},
		{"unknownModel", "other", "tensorfold_token_stream_version", 400, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req struct {
					Options map[string]any `json:"stream_options"`
				}
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
					return
				}
				n := calls.Add(1)
				if (req.Options["tensorfold_token_stream_version"] == float64(1)) != (n == 1 && tc.model == model) || req.Options["include_usage"] != true {
					t.Errorf("request %d options=%v", n, req.Options)
				}
				if n == 1 {
					http.Error(w, tc.detail, tc.status)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				text := "ok"
				if n == 2 {
					text = strings.Repeat("ㅋ", 48)
				}
				fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", text)
			}))
			defer backend.Close()
			var discards int
			result, err := runCompletionLoop(context.Background(), llm.New(backend.URL, tc.model, "", "deepseek-v4"), []llm.Message{{Role: "user", Content: "test"}}, tc.model, "off", "", config.ToolsConfig{}, false, func(event string, _ any) error {
				if event == "generation_discard" {
					discards++
				}
				return nil
			})
			if tc.fallback {
				if err != nil || result.Content != "ok" || calls.Load() != 3 || discards != 1 {
					t.Fatalf("calls=%d discards=%d result=%+v err=%v", calls.Load(), discards, result, err)
				}
			} else if err == nil || calls.Load() != 1 || discards != 0 {
				t.Fatalf("retried an unrelated failure, calls=%d err=%v", calls.Load(), err)
			}
		})
	}
}

func TestDeepSeekChatPenalties(t *testing.T) {
	const model = "DeepSeek-V4.1-Flash-TF"
	for _, tc := range []struct {
		name, mode                     string
		repeat, unavailable, requested bool
		probes                         int32
		first, second                  bool
	}{
		{"normal", "retry", false, false, false, 0, false, false},
		{"recovery", "retry", true, false, false, 1, false, true},
		{"always", "always", true, false, false, 1, true, true},
		{"unsupported", "always", true, true, false, 1, false, false},
		{"off", "off", true, false, false, 0, false, false},
		{"requested", "always", false, false, true, 0, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var n, probes atomic.Int32
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Authorization") != "Bearer key" {
					t.Error("missing authorization")
				}
				if r.URL.Path == "/v1/models" {
					probes.Add(1)
					fmt.Fprintf(w, `{"data":[{"id":"other","capabilities":{"repetition_penalty":true,"penalties":true}},{"id":"%s","capabilities":{"repetition_penalty":%t,"penalties":%t}}]}`, model, !tc.unavailable, !tc.unavailable)
					return
				}
				var req map[string]any
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
					return
				}
				i := n.Add(1)
				want := tc.first
				if i > 1 {
					want = tc.second
				}
				if (req["repetition_penalty"] == 1.03) != want || (req["frequency_penalty"] == 0.08) != want || !want && (req["repetition_penalty"] != nil || req["frequency_penalty"] != nil) {
					t.Errorf("request %d got %v/%v", i, req["repetition_penalty"], req["frequency_penalty"])
				}
				if req["top_p"] != nil || req["seed"] != nil || req["top_k"] != nil || req["temperature"] != 0.7 {
					t.Errorf("overrode other settings")
				}
				text := "ok"
				if tc.repeat && i == 1 {
					text = strings.Repeat("ㅋ", 48)
				}
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", text)
			}))
			defer backend.Close()
			user := "주제 5개 출력해 줘"
			if tc.requested {
				user = "반가워를 100번 반복해 줘"
			}
			s := &Server{}
			s.cfg.Model.DeepSeekPenalties = config.DeepSeekPenalties{Mode: tc.mode, Repetition: 1.03, Frequency: 0.08}
			client := llm.New(backend.URL, model, "key", "deepseek-v4")
			res, err := runCompletionLoopForSessionWithMedia(s, "", context.Background(), client, []llm.Message{{Role: "user", Content: user}}, model, "off", "", config.ToolsConfig{}, false, func(string, any) error { return nil }, nil)
			want := int32(1)
			if tc.repeat {
				want++
			}
			if err != nil || res.Content != "ok" || n.Load() != want || probes.Load() != tc.probes {
				t.Errorf("calls=%d probes=%d result=%s error=%v", n.Load(), probes.Load(), res.Content, err)
			}
		})
	}
}

func TestGemma26ThinkingRecovery(t *testing.T) {
	const model = "edp1096/Huihui-Gemma-4-26B-A4B-it-NVFP4"
	for _, mode := range []string{"repeat", "cancel", "explicit", "answer", "partial"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			var requests atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				i := requests.Add(1)
				var req struct {
					Template struct {
						Enabled bool `json:"enable_thinking"`
					} `json:"chat_template_kwargs"`
					Params map[string]int `json:"custom_params"`
				}
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
					return
				}
				want := 256
				if mode == "explicit" {
					want = 768
				}
				if i > 1 {
					want = 0
				}
				if req.Template.Enabled != (i == 1) || req.Params["thinking_budget"] != want {
					t.Errorf("attempt %d: %+v", i, req)
				}
				send := func(key, text, finish string) {
					fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{%q:%q},\"finish_reason\":%q}]}\n\n", key, text, finish)
				}
				if i == 1 && mode != "explicit" {
					if mode == "partial" {
						send("content", "prefix", "")
					}
					key := "reasoning_content"
					if mode == "answer" {
						key = "content"
					}
					for j := 0; j < 4; j++ {
						send(key, strings.Repeat("1234567", 12), "")
					}
				}
				send("content", "ok", "stop")
				fmt.Fprintln(w, "data: [DONE]")
			}))
			defer srv.Close()
			client := llm.New(srv.URL, model, "", "gemma4")
			if mode == "explicit" {
				client.WithThinkingBudget(768)
			}
			g := repeatRecovery{client: client, emit: func(string, any) error { return nil }}
			result, err := g.stream(ctx, []llm.Message{{Role: "user", Content: "test"}}, model, "on", nil, func(kind, text string) error {
				if mode == "cancel" {
					cancel()
				}
				return nil
			})
			want := int32(1)
			if mode == "repeat" {
				want = 2
			}
			if requests.Load() != want {
				t.Fatalf("got %d requests, err=%v", requests.Load(), err)
			}
			switch mode {
			case "cancel":
				if !errors.Is(err, context.Canceled) {
					t.Fatal(err)
				}
			case "partial":
				if !errors.Is(err, errRepetition) {
					t.Fatal(err)
				}
			default:
				if err != nil || !strings.HasSuffix(result.Content, "ok") {
					t.Fatal(err)
				}
			}
		})
	}
}
