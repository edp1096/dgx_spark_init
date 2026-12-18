package server

import (
	"context"
	"sync"

	"sparktalk/internal/llm"
)

const maxParallelWeb = 10

type webOutcome struct {
	result registeredToolResult
	err    error
}

func toolStart(emit eventEmitter, call llm.ToolCall) error {
	return emit("tool_start", map[string]any{
		"id": call.ID, "name": call.Function.Name, "arguments": call.Function.Arguments,
	})
}

// Only the two built-in read handlers have fully specified arguments and
// ignore preceding results in this round. Every other call is a barrier.
func webBatchSize(calls []llm.ToolCall) int {
	for i, c := range calls {
		if c.Function.Name != "web_search" && c.Function.Name != "web_fetch" {
			return i
		}
	}
	return len(calls)
}

// Keep the SSE writer and conversation updates on the caller goroutine.
// Both web handlers return a single result without streaming tool output.
func runWebBatch(ctx context.Context, calls []llm.ToolCall, conversation []llm.Message, emit eventEmitter, execute registeredToolHandler) ([]webOutcome, error) {
	ctx, cancel := context.WithCancel(ctx)
	var wg sync.WaitGroup
	defer wg.Wait()
	defer cancel()

	// Each dispatched call holds a slot until the caller receives its completion.
	// Buffer all slots so workers can exit even if the SSE stream fails.
	done := make(chan struct{}, maxParallelWeb)
	out := make([]webOutcome, len(calls))
	for i, call := range calls {
		if i >= maxParallelWeb {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-done:
			}
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := toolStart(emit, call); err != nil {
			return nil, err
		}
		wg.Go(func() {
			defer func() { done <- struct{}{} }()
			if ctx.Err() != nil {
				return
			}
			out[i].result, out[i].err = executeTurnTool(ctx, call, conversation, func(string, any) error { return nil }, execute)
		})
	}
	wg.Wait()
	return out, ctx.Err()
}
