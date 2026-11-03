package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
	"sparktalk/internal/media"
	"sparktalk/internal/sourcebook"
)

func TestDocumentIntentRejectsUnboundSourcesAndInvalidDecisions(t *testing.T) {
	available := map[string]db.Attachment{"book": {ID: "book"}}
	for _, raw := range []string{
		`{"action":"translate","attachments":["other-session"],"evidence":"전체 번역"}`,
		`{"action":"translate","attachments":["book","book"],"evidence":"전체 번역"}`,
		`{"action":"translate","attachments":["book"],"evidence":"invented instruction"}`,
		`{"action":"delete","attachments":["book"],"evidence":"전체 번역"}`,
		`{"action":"translate","attachments":["book"],"evidence":"전체 번역","format":"exe"}`,
		`{"action":"translate","attachments":["book"],"evidence":"전체 번역","extra":true}`,
		`{"action":"none"} {"action":"translate"}`,
	} {
		if _, err := decodeDocumentIntent(raw, "전체 번역", available); err == nil {
			t.Fatalf("accepted %s", raw)
		}
	}
}

func TestDocumentIntentRoutesWithoutSendingBookToClassifier(t *testing.T) {
	var calls atomic.Int32
	var attachmentID string
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var input struct {
			Messages []llm.Message `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&input); err != nil {
			t.Error(err)
		}
		raw, _ := json.Marshal(input.Messages)
		if strings.Contains(string(raw), "PRIVATE_BOOK_BODY") {
			t.Error("classifier received source text")
		}
		decision, _ := json.Marshal(documentIntentDecision{Action: "summarize", Attachments: []string{attachmentID}, Evidence: "전체 요약"})
		event, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"content": string(decision)}, "finish_reason": "stop"}}})
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", event)
	})
	var err error
	s.media, err = media.New(filepath.Join(t.TempDir(), "media"))
	if err != nil {
		t.Fatal(err)
	}
	attachment, err := s.media.SaveReader(strings.NewReader("PRIVATE_BOOK_BODY"), "book.txt", "text/plain", 1024)
	if err != nil {
		t.Fatal(err)
	}
	attachmentID = attachment.ID
	ctx := withRequestAttachments(context.Background(), "s", []db.Message{{Role: "user", Attachments: []db.Attachment{attachment}}})
	messages := []llm.Message{{Role: "user", Content: "첨부 문서 전체 요약"}}
	call, err := s.routeDocumentIntent(ctx, "s", messages, s.llm, "model")
	if err != nil {
		t.Fatal(err)
	}
	if call == nil || call.Function.Name != "document_task" || calls.Load() != 1 {
		t.Fatalf("route: %+v, calls=%d", call, calls.Load())
	}
	var args documentStart
	if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
		t.Fatal(err)
	}
	if args.Kind != "summarize" || len(args.Sources) != 1 || args.Instructions != "첨부 문서 전체 요약" {
		t.Fatalf("arguments: %+v", args)
	}
	book, err := s.db.Source("s", args.Sources[0], false)
	if err != nil || !strings.Contains(book.Text, "PRIVATE_BOOK_BODY") {
		t.Fatalf("source not preserved: %+v %v", book, err)
	}
	if _, err := s.db.Source("other", args.Sources[0], false); err == nil {
		t.Fatal("source leaked across sessions")
	}
	// The selected request branch, not other session messages, owns eligibility.
	emptyCtx := withRequestAttachments(context.Background(), "s", nil)
	call, err = s.routeDocumentIntent(emptyCtx, "s", messages, s.llm, "model")
	if err != nil || call != nil || calls.Load() != 1 {
		t.Fatalf("unavailable source routed: %+v %v", call, err)
	}
}

func TestDocumentRouteStartFailureDoesNotGenerateBookInChat(t *testing.T) {
	var calls atomic.Int32
	var attachmentID string
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) != 1 {
			t.Error("failed document start fell back to chat generation")
		}
		decision, _ := json.Marshal(documentIntentDecision{Action: "translate", Attachments: []string{attachmentID}, Evidence: "전체 번역"})
		event, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"content": string(decision)}, "finish_reason": "stop"}}})
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", event)
	})
	var err error
	s.media, err = media.New(filepath.Join(t.TempDir(), "media"))
	if err != nil {
		t.Fatal(err)
	}
	attachment, err := s.media.SaveReader(strings.NewReader("An incomplete source."), "book.txt", "text/plain", 1024)
	if err != nil {
		t.Fatal(err)
	}
	attachmentID = attachment.ID
	id := documentTextHash("s\x00" + attachment.ID)[:32]
	book, err := sourcebook.Parse([]byte("An incomplete source."), "text/plain", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	book.Incomplete = true
	if err := s.db.SaveSource(id, "s", book, []byte("An incomplete source.")); err != nil {
		t.Fatal(err)
	}
	ctx := withRequestAttachments(context.Background(), "s", []db.Message{{Role: "user", Attachments: []db.Attachment{attachment}}})
	result, err := runCompletionLoopForSession(s, "s", ctx, s.llm,
		[]llm.Message{{Role: "user", Content: "전체 번역을 code_project에 써줘"}}, "model", "none", "",
		config.ToolsConfig{Enabled: true, MaxRounds: 4}, true, func(string, any) error { return nil })
	if err == nil || calls.Load() != 0 {
		t.Fatalf("failed source bypassed route: result=%+v calls=%d err=%v", result, calls.Load(), err)
	}
	if len(result.ToolTrace) != 1 || result.ToolTrace[0].Name != "document_task" || result.ToolTrace[0].Error == "" {
		t.Fatalf("failure evidence missing: %+v", result.ToolTrace)
	}
	artifacts, err := s.db.Artifacts("s")
	if err != nil || len(artifacts) != 0 {
		t.Fatalf("bypass created code project: %+v %v", artifacts, err)
	}
}

func TestPDFWholeDocumentRouteStartsExtractionBeforeReadingSource(t *testing.T) {
	var attachmentID string
	s, _ := documentFixture(t, func(w http.ResponseWriter, r *http.Request) {
		decision, _ := json.Marshal(documentIntentDecision{Action: "translate", Attachments: []string{attachmentID}, Evidence: "전체 번역", Format: "docx", Language: "en"})
		event, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"content": string(decision)}, "finish_reason": "stop"}}})
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", event)
	})
	attachment := extractionTestAttachment(t, s)
	attachmentID = attachment.ID
	call, err := s.routeDocumentIntent(context.Background(), "s", []llm.Message{{Role: "user", Content: "첨부 PDF 전체 번역을 DOCX로 만들어줘"}}, s.llm, "model")
	if err != nil {
		t.Fatal(err)
	}
	if call == nil || call.Function.Name != "document_task" {
		t.Fatalf("PDF bypassed durable extraction: %+v", call)
	}
	var args documentStart
	if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
		t.Fatal(err)
	}
	if len(args.Attachments) != 1 || args.Attachments[0] != attachment.ID || args.Kind != "translate" || args.Format != "docx" {
		t.Fatalf("route lost requested continuation: %+v", args)
	}
}
