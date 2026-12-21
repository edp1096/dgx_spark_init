package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"sparktalk/internal/modelidentity"
	"sparktalk/internal/sourcebook"
)

func TestWorkflowToolPrefix(t *testing.T) {
	s, cfg := workflowFixture(t)
	cfg.Enabled, cfg.Timeout = true, "1s"
	s.cfg.Tools = cfg
	s.cfg.Context = config.ContextConfig{Enabled: true, WindowTokens: 65536, OutputReserve: 4096, CompactAtPercent: 80}
	if err := s.db.SaveWorkflow(workflowDefinition()); err != nil {
		t.Fatal(err)
	}
	user, err := s.db.AddMessage("s", "user", "오늘 주요뉴스 심층 분석 보고서 작성", "", nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Exercise the real web_fetch handler without an external network request.
	raw := []byte("Saved news fixture")
	source, err := sourcebook.Parse(raw, "text/plain", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.db.SaveSource("news", "s", source, raw); err != nil {
		t.Fatal(err)
	}
	var n atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if round := n.Add(1); round <= 2 {
			emitAttachmentTestCompletion(w, &llm.ToolCall{ID: fmt.Sprint(round), Function: llm.FunctionCall{Name: "web_fetch", Arguments: `{"source_id":"news"}`}})
			return
		}
		emitAttachmentTestCompletion(w, nil)
	}))
	defer backend.Close()
	type request struct {
		Tools    json.RawMessage   `json:"tools"`
		Messages []json.RawMessage `json:"messages"`
	}
	var sent []request
	ctx := llm.WithRequestObserver(context.Background(), func(data []byte) {
		var body request
		if err := json.Unmarshal(data, &body); err != nil {
			t.Fatal(err)
		}
		sent = append(sent, body)
	})
	var estimates []int
	emit := func(event string, value any) error {
		if event == "context" {
			estimates = append(estimates, value.(contextState).EstimatedTokens)
		}
		return nil
	}
	const model = modelidentity.Qwen38FNEXL3
	client := llm.New(backend.URL, model, "", "qwen3.8-tensorfold")
	result, err := s.runContextCompletion(ctx, "s", []db.Message{user}, model, "medium", s.cfg, client, true, emit, nil)
	if err != nil || len(sent) != 3 || len(result.ToolTrace) != 2 {
		t.Fatalf("requests=%d trace=%+v err=%v", len(sent), result.ToolTrace, err)
	}
	if len(estimates) < 2 || estimates[0] != estimates[1] {
		t.Fatalf("context budget omitted part of the first request: %v", estimates)
	}
	if !bytes.Contains(sent[0].Tools, []byte(`"name":"workflow_start"`)) {
		t.Fatal("workflow_start was missing from initial tools")
	}
	for i, prev := range sent[:2] {
		next := sent[i+1]
		if !bytes.Equal(prev.Tools, next.Tools) || len(next.Messages) != len(prev.Messages)+2 ||
			!reflect.DeepEqual(prev.Messages, next.Messages[:len(prev.Messages)]) {
			t.Errorf("round %d changed the serialized prefix", i+2)
		}
		if !bytes.Contains(next.Messages[len(next.Messages)-1], raw) {
			t.Error("web result missing")
		}
	}
}

func TestWorkflowStartAdmission(t *testing.T) {
	for _, scenario := range []string{"late", "mixed", "manual-skill", "missing-tool", "empty-final-retry"} {
		t.Run(scenario, func(t *testing.T) {
			s, cfg := workflowFixture(t)
			def := workflowDefinition()
			input := "write document"
			if scenario == "manual-skill" {
				input = "@skill:first " + input
			}
			if scenario == "missing-tool" {
				def.Steps[0].VerifyTool = "ssh_exec"
			}
			if err := s.db.SaveWorkflow(def); err != nil {
				t.Fatal(err)
			}
			var n atomic.Int32
			backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				if n.Add(1) == 1 {
					switch scenario {
					case "late":
						emitAttachmentTestCompletion(w, &llm.ToolCall{ID: "work", Function: llm.FunctionCall{Name: "web_search", Arguments: "{}"}})
						return
					case "mixed":
						fmt.Fprintln(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"work","type":"function","function":{"name":"web_search","arguments":"{}"}},{"index":1,"id":"start","type":"function","function":{"name":"workflow_start","arguments":"{\"name\":\"fixture\"}"}}]},"finish_reason":"tool_calls"}]}`)
						fmt.Fprintln(w, "data: [DONE]")
						return
					case "empty-final-retry":
						fmt.Fprintln(w, `data: {"choices":[{"delta":{"reasoning_content":"unfinished"},"finish_reason":"stop"}]}`)
						fmt.Fprintln(w, "data: [DONE]")
						return
					}
				}
				fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"start","tool_calls":[{"index":0,"id":"start","type":"function","function":{"name":"workflow_start","arguments":"{\"name\":\"fixture\"}"}}]},"finish_reason":"tool_calls"}]}`)
				fmt.Fprintln(w, "data: [DONE]")
			}))
			defer backend.Close()
			starts := 0
			emit := func(event string, value any) error {
				if event == "tool_start" && value.(map[string]any)["name"] != "skill_view" {
					starts++
				}
				return nil
			}
			cfg.Enabled = true
			_, err := runCompletionLoopForSession(s, "s", context.Background(), llm.New(backend.URL, "model", ""), []llm.Message{{Role: "user", Content: input}}, "model", "medium", "", cfg, true, emit)
			var wantStarts int
			wantCalls := int32(1)
			if scenario == "late" {
				wantStarts, wantCalls = 1, 2
			} else if scenario == "empty-final-retry" {
				wantCalls = 2
			}
			if err == nil || !(strings.Contains(err.Error(), "작업 절차") || strings.Contains(err.Error(), "최종 답변 복구")) || n.Load() != wantCalls || starts != wantStarts {
				t.Fatalf("calls=%d starts=%d err=%v", n.Load(), starts, err)
			}
			if runs, err := s.db.WorkflowRuns("s"); err != nil || len(runs) != 0 {
				t.Fatalf("unexpected workflow: %v %v", runs, err)
			}
		})
	}
}

func TestWorkflowToolPrefixYieldsToInputBudget(t *testing.T) {
	s, cfg := workflowFixture(t)
	cfg.Enabled = true
	if err := s.db.SaveWorkflow(workflowDefinition()); err != nil {
		t.Fatal(err)
	}
	// Only the first request has room for the workflow schema. Retaining it
	// on the next request would crowd out the newest tool result.
	run := &contextRun{state: contextState{Managed: true, InputBudget: 65536}}
	ctx := context.WithValue(context.Background(), contextRunKey{}, run)
	var n atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []llm.Message `json:"messages"`
			Tools    []llm.Tool    `json:"tools"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		first := n.Add(1) == 1
		names := make(map[string]bool)
		for _, tool := range body.Tools {
			names[tool.Function.Name] = true
		}
		if names["workflow_start"] != first || !names["web_search"] {
			t.Error("unexpected tool set for the input budget")
		}
		if first {
			emitAttachmentTestCompletion(w, &llm.ToolCall{ID: "a", Function: llm.FunctionCall{Name: "web_search", Arguments: "{}"}})
			return
		}
		if body.Messages[len(body.Messages)-1].ToolCallID != "a" {
			t.Error("lost latest result")
		}
		emitAttachmentTestCompletion(w, nil)
	}))
	defer backend.Close()
	emit := func(event string, value any) error {
		if event == "response_status" && n.Load() == 0 {
			run.state.InputBudget = run.state.EstimatedTokens
		}
		return nil
	}
	_, err := runCompletionLoopForSession(s, "s", ctx, llm.New(backend.URL, "model", ""), []llm.Message{{Role: "user", Content: "news report"}}, "model", "medium", "", cfg, true, emit)
	if err != nil || n.Load() != 2 || run.state.EstimatedTokens > run.state.InputBudget {
		t.Fatalf("calls=%d context=%+v err=%v", n.Load(), run.state, err)
	}
}
