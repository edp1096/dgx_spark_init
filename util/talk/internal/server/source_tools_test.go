package server

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"sparktalk/internal/llm"
	"sparktalk/internal/sourcebook"
)

func TestSessionWebFetchDeadline(t *testing.T) {
	for _, tc := range []struct {
		name                     string
		configured, parent, want time.Duration
	}{
		{"default", 0, 0, 15 * time.Second},
		{"short", 4 * time.Second, 0, 4 * time.Second},
		{"long", 45 * time.Second, 0, 45 * time.Second},
		{"parent", 45 * time.Second, 2 * time.Second, 2 * time.Second},
	} {
		t.Run(tc.name, func(t *testing.T) {
			start := time.Now()
			ctx := context.Background()
			if tc.parent > 0 {
				var cancel context.CancelFunc
				ctx, cancel = context.WithTimeout(ctx, tc.parent)
				defer cancel()
			}
			call := llm.ToolCall{Function: llm.FunctionCall{Name: "web_fetch", Arguments: `{"url":"https://example.org/news"}`}}
			fetch := func(ctx context.Context, target string, limit int) ([]byte, string, string, error) {
				if target != "https://example.org/news" || limit != sourcebook.MaxBytes {
					t.Fatalf("target=%q limit=%d", target, limit)
				}
				deadline, ok := ctx.Deadline()
				if !ok || deadline.Before(start.Add(tc.want)) || deadline.After(time.Now().Add(tc.want)) {
					t.Fatalf("got deadline %v, want %v", deadline.Sub(start), tc.want)
				}
				return nil, "", "", context.DeadlineExceeded
			}
			_, err := (&Server{}).executeSourceFetch(ctx, "s", call, tc.configured, fetch)
			if !errors.Is(err, context.DeadlineExceeded) {
				t.Fatalf("lost timeout error: %v", err)
			}
		})
	}
}

func TestSessionWebFetchSavedPageDoesNotRefetch(t *testing.T) {
	s, cfg := workflowFixture(t)
	calls := 0
	fetch := func(ctx context.Context, target string, limit int) ([]byte, string, string, error) {
		calls++
		return []byte(strings.Repeat("news ", 3000) + "last line"), "text/plain", target, nil
	}
	call := llm.ToolCall{Function: llm.FunctionCall{Name: "web_fetch", Arguments: `{"url":"https://example.org/news"}`}}
	first, err := s.executeSourceFetch(context.Background(), "s", call, 15*time.Second, fetch)
	var page struct {
		ID   string `json:"source_id"`
		Next int    `json:"next_offset"`
	}
	if err != nil || json.Unmarshal([]byte(first), &page) != nil || page.ID == "" || page.Next <= 0 {
		t.Fatalf("first fetch did not save a paginated result: %v", err)
	}
	cfg.Enabled, cfg.Timeout = true, "1ns"
	registry := newCompletionToolRegistry(s, "s", cfg, true, nil)
	args, _ := json.Marshal(map[string]any{"source_id": page.ID, "offset": page.Next})
	call.Function.Arguments = string(args)
	last, err := registry.execute(context.Background(), call, nil, nil)
	if err != nil || !strings.Contains(last.Result, "last line") || calls != 1 {
		t.Fatalf("stored page unavailable: %v, calls=%d", err, calls)
	}
}
