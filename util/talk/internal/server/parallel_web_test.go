package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
)

func webTestCalls(names ...string) []llm.ToolCall {
	calls := make([]llm.ToolCall, len(names))
	for i, name := range names {
		calls[i] = llm.ToolCall{ID: fmt.Sprint(i), Type: "function", Function: llm.FunctionCall{Name: name, Arguments: "{}"}}
	}
	return calls
}

func TestWebBatchBoundaries(t *testing.T) {
	for _, tt := range []struct {
		names []string
		size  int
	}{
		{[]string{"web_search", "web_fetch", "session_title", "web_fetch"}, 2},
		{[]string{"ssh_exec", "web_search"}, 0},
		{[]string{"web_fetch", "media_import"}, 1},
		{[]string{"web_search", "web_search", "web_search", "web_fetch", "web_search"}, 5},
	} {
		if got := webBatchSize(webTestCalls(tt.names...)); got != tt.size {
			t.Errorf("%v: %d", tt.names, got)
		}
	}
}

func TestWebBatchConcurrentOrderedFailure(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	calls := webTestCalls("web_search", "web_fetch", "web_search")
	var starts []string
	var count atomic.Int32
	gate := make(chan struct{})
	fail := errors.New("failed fetch")
	out, err := runWebBatch(ctx, calls, nil, func(event string, p any) error {
		starts = append(starts, p.(map[string]any)["id"].(string))
		return nil
	}, func(ctx context.Context, c llm.ToolCall, _ []llm.Message, _ eventEmitter) (registeredToolResult, error) {
		if count.Add(1) == 3 {
			close(gate)
		}
		select {
		case <-ctx.Done():
			return registeredToolResult{}, ctx.Err()
		case <-gate:
		}
		if c.ID == "1" {
			return registeredToolResult{}, fail
		}
		return registeredToolResult{Result: c.ID}, nil
	})
	if err != nil || !slices.Equal(starts, []string{"0", "1", "2"}) || out[0].result.Result != "0" || out[1].err != fail || out[2].result.Result != "2" {
		t.Fatalf("starts=%v results=%v err=%v", starts, out, err)
	}
}

func TestWebBatchCancelAndSteering(t *testing.T) {
	calls := webTestCalls("web_search", "web_fetch")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var runs atomic.Int32
	emit := func(string, any) error { return nil }
	exec := func(ctx context.Context, c llm.ToolCall, _ []llm.Message, _ eventEmitter) (registeredToolResult, error) {
		runs.Add(1)
		cancel()
		<-ctx.Done()
		return registeredToolResult{}, ctx.Err()
	}
	steered := context.WithValue(ctx, activeTurnKey{}, &activeTurn{pending: []db.TurnInput{{Content: "stop"}}})
	out, err := runWebBatch(steered, calls, nil, emit, exec)
	if err != nil || runs.Load() != 0 || out[0].err == nil || out[1].err == nil {
		t.Fatal("steering did not skip web calls")
	}
	if _, err = runWebBatch(ctx, calls, nil, emit, exec); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestWebBatchCompletionLoop(t *testing.T) {
	var rounds atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var input struct {
			Messages []llm.Message `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&input); err != nil {
			t.Error(err)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if rounds.Add(1) == 1 {
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"web_search","arguments":"{}"}},{"index":1,"id":"b","type":"function","function":{"name":"web_fetch","arguments":"{}"}},{"index":2,"id":"c","type":"function","function":{"name":"other","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`)
		} else {
			m := input.Messages
			if len(m) < 4 || m[len(m)-3].ToolCallID != "a" || m[len(m)-2].ToolCallID != "b" || m[len(m)-1].ToolCallID != "c" {
				t.Error("model received unordered results")
			}
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}`)
		}
		fmt.Fprintln(w, "data: [DONE]")
	}))
	defer backend.Close()
	var events []string
	r, err := runCompletionLoop(context.Background(), llm.New(backend.URL, "test", ""), []llm.Message{{Role: "user", Content: "test"}}, "test", "none", "", config.ToolsConfig{Enabled: true, MaxRounds: 3, Timeout: "1s"}, true, func(e string, p any) error {
		if e == "tool_start" || e == "tool_result" {
			events = append(events, e+p.(map[string]any)["id"].(string))
		}
		return nil
	})
	want := []string{"tool_starta", "tool_startb", "tool_resulta", "tool_resultb", "tool_startc", "tool_resultc"}
	if err != nil || rounds.Load() != 2 || r.Content != "ok" || len(r.ToolTrace) != 3 || !slices.Equal(events, want) {
		t.Fatalf("%v %v %+v", err, events, r)
	}
}

func TestWebBatchRollingTen(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	names := make([]string, 32)
	for i := range names {
		names[i] = "web_fetch"
	}
	calls := webTestCalls(names...)
	if webBatchSize(calls) != len(calls) || maxParallelWeb != 10 {
		t.Fatal("expected a single run with ten slots")
	}
	var active, started, peak atomic.Int32
	full, last := make(chan struct{}), make(chan struct{})
	out, err := runWebBatch(ctx, calls, nil, func(string, any) error { return nil },
		func(ctx context.Context, c llm.ToolCall, _ []llm.Message, _ eventEmitter) (registeredToolResult, error) {
			n := active.Add(1)
			defer active.Add(-1)
			for prev := peak.Load(); n > prev && !peak.CompareAndSwap(prev, n); prev = peak.Load() {
			}
			if started.Add(1) == 10 {
				close(full)
			}
			// Keep nine slots occupied until the last request starts.
			gate := full
			if len(c.ID) == 1 && c.ID != "0" {
				gate = last
			}
			if c.ID == "31" {
				close(last)
			}
			select {
			case <-gate:
			case <-ctx.Done():
				return registeredToolResult{}, ctx.Err()
			}
			return registeredToolResult{Result: c.ID}, nil
		})
	if err != nil || peak.Load() != 10 || len(out) != len(calls) {
		t.Fatalf("peak=%d started=%d err=%v", peak.Load(), started.Load(), err)
	}
	for i, r := range out {
		if r.err != nil || r.result.Result != calls[i].ID {
			t.Fatalf("result %d: %+v", i, r)
		}
	}
}

func TestWebBatchStreamFailureDrainsWorkers(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	entered := make(chan struct{})
	var exited atomic.Bool
	disconnected := errors.New("disconnected")
	_, err := runWebBatch(ctx, webTestCalls("web_search", "web_fetch"), nil, func(_ string, p any) error {
		if p.(map[string]any)["id"] == "1" {
			select {
			case <-entered:
				return disconnected
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		return nil
	}, func(ctx context.Context, _ llm.ToolCall, _ []llm.Message, _ eventEmitter) (registeredToolResult, error) {
		close(entered)
		<-ctx.Done()
		exited.Store(true)
		return registeredToolResult{}, ctx.Err()
	})
	if !errors.Is(err, disconnected) || !exited.Load() || ctx.Err() != nil {
		t.Fatalf("err=%v exited=%v parent=%v", err, exited.Load(), ctx.Err())
	}
}
