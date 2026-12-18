package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sparktalk/internal/config"
	"sparktalk/internal/llm"
	"strings"
	"sync/atomic"
	"testing"
)

func TestReasoningLimitRecovery(t *testing.T) {
	for _, mode := range []string{"complete", "summaryLimit", "unexpectedTool", "empty", "secondLimit", "filtered", "partialLimit", "overflow", "resume"} {
		t.Run(mode, func(t *testing.T) {
			var calls atomic.Int32
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req struct {
					Messages []llm.Message  `json:"messages"`
					Tools    []llm.Tool     `json:"tools"`
					Options  map[string]any `json:"chat_template_kwargs"`
					Limit    int            `json:"max_completion_tokens"`
				}
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
					return
				}
				n := calls.Add(1)
				if n > 1 && (len(req.Tools) != 0 || req.Options["thinking"] != (mode == "resume" && n == 3)) {
					t.Errorf("retry should disable tools and thinking")
				}
				w.Header().Set("Content-Type", "text/event-stream")
				defer fmt.Fprintln(w, "data: [DONE]")
				switch n {
				case 1:
					fmt.Fprintln(w, `data: {"choices":[{"delta":{"reasoning_content":"draft only"},"finish_reason":"length"}]}`)
				case 2:
					if req.Limit != 512 {
						t.Errorf("summary limit %d", req.Limit)
					}
					if mode == "resume" {
						fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"PARTIAL tentative result"},"finish_reason":"stop"}]}`)
						return
					}
					if mode == "summaryLimit" {
						fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"discard"},"finish_reason":"length"}]}`)
						return
					}
					fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"READY tentative result"},"finish_reason":"stop"}]}`)
				case 3:
					b, _ := json.Marshal(req.Messages)
					if !strings.Contains(string(b), "question") || strings.Contains(string(b), "draft only") || strings.Contains(string(b), "discard") || (mode != "summaryLimit" && !strings.Contains(string(b), "tentative result")) {
						t.Errorf("unexpected final input: %s", b)
					}
					switch mode {
					case "unexpectedTool":
						fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"<tool_call>bad</tool_call>"},"finish_reason":"stop"}]}`)
					case "empty":
						fmt.Fprintln(w, `data: {"choices":[{"delta":{},"finish_reason":"stop"}]}`)
					case "overflow":
						http.Error(w, "maximum context length exceeded", 400)
					case "filtered":
						fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"blocked"},"finish_reason":"content_filter"}]}`)
					case "partialLimit":
						fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"length"}]}`)
					case "secondLimit":
						fmt.Fprintln(w, `data: {"choices":[{"delta":{"reasoning_content":"more"},"finish_reason":"length"}]}`)
					default:
						fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}`)
					}
				case 4:
					if mode != "overflow" || strings.Contains(fmt.Sprint(req.Messages), "tentative result") {
						t.Error("unexpected fallback")
					}
					fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}`)
				default:
					t.Errorf("unbounded retry %d", n)
				}
			}))
			defer backend.Close()
			var text strings.Builder
			msgs := []llm.Message{{Role: "user", Content: "question"}}
			if mode == "overflow" {
				msgs = append(msgs, llm.Message{Role: "tool", Content: "verified evidence", ToolCallID: "id"})
			}
			result, err := runCompletionLoop(context.Background(), llm.New(backend.URL, "model", "", "deepseek-v4"), msgs, "model", "high", "", config.ToolsConfig{Enabled: true, MaxRounds: 3}, true, func(e string, p any) error {
				if e == "delta" {
					text.WriteString(p.(map[string]string)["delta"])
				}
				return nil
			})
			success := mode == "resume" || mode == "complete" || mode == "overflow"
			want := int32(3)
			if mode == "summaryLimit" {
				want = 2
			}
			if mode == "overflow" {
				want = 4
			}
			wantReason := "draft only"
			if mode == "secondLimit" {
				wantReason += "\n\nmore"
			}
			if calls.Load() != want || (err == nil) != success || result.Reasoning != wantReason || (success && (text.String() != "answer" || result.Content != "answer")) || (!success && text.Len() != 0) {
				t.Fatalf("%d requests, %+v, %v, %s", calls.Load(), result, err, text.String())
			}
		})
	}
}
