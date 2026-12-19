package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/knowledge"
	"sparktalk/internal/llm"
	"sparktalk/internal/media"
)

func TestSelectionContract(t *testing.T) {
	var r completionToolRegistry
	r.handlers = make(map[string]registeredToolHandler)
	for _, names := range routeFamilies {
		for _, name := range names {
			r.register(testToolDefinition(name), func(context.Context, llm.ToolCall, []llm.Message, eventEmitter) (registeredToolResult, error) {
				return registeredToolResult{}, nil
			})
			r.addToolPrompt(name, name)
		}
	}
	r.definitions = append(r.definitions, testToolDefinition("custom_plugin"), testToolDefinition("workflow_start"))
	r.prompts = append(r.prompts, "immutable")
	var s *Server
	for _, tc := range []struct {
		q                  string
		required, excluded []string
	}{
		{"안녕", nil, []string{"document_generate", "web_search", "ssh_exec", "shorts_generate"}},
		{"오늘 주요 뉴스와 날씨를 검색해", []string{"web_search", "web_fetch"}, []string{"document_generate", "ssh_exec"}},
		{"오늘 주요 뉴스를 검색해서 쇼츠 만들어", []string{"web_search", "shorts_generate", "shorts_assets"}, []string{"document_generate"}},
		{"이 원고를 PDF 파일로 만들어", []string{"document_generate"}, []string{"ssh_exec"}},
		{"등록 서버에서 디스크 사용량 확인해", []string{"ssh_exec"}, nil},
		{"지난 대화 검색해줘", []string{"conversation_search", "conversation_read"}, nil},
		{"웹 검색 없이 DOCX 문서로 만들어", []string{"document_generate"}, []string{"web_search", "web_fetch", "web_collect"}},
		{"계속", []string{"document_generate", "web_search", "image_generate"}, nil},
	} {
		t.Run(tc.q, func(t *testing.T) {
			m := []llm.Message{{Role: "user", Content: tc.q}}
			for _, mode := range []string{"", "shadow", "rules", "adaptive"} {
				rr := r
				p := s.planTools(context.Background(), mode, m, rr, false)
				p.apply(&rr)
				if mode == "" || mode == "shadow" {
					if !reflect.DeepEqual(rr, r) {
						t.Fatal("control changed")
					}
					continue
				}
				if rr.definitions[len(rr.definitions)-1].Function.Name != "workflow_start" || rr.definitions[len(rr.definitions)-2].Function.Name != "custom_plugin" || rr.prompts[len(rr.prompts)-1] != "immutable" {
					t.Fatal("order or unknown prompt lost")
				}
				for _, name := range tc.required {
					if rr.handlers[name] == nil {
						t.Error(mode, "missing", name)
					}
				}
				for _, name := range tc.excluded {
					if rr.handlers[name] != nil {
						t.Error(mode, "unexpected", name)
					}
					if r.handlers[name] == nil {
						t.Fatal("mutated original")
					}
				}
			}
		})
	}
}

func TestSelectionRejectMixedBatchBeforeDispatch(t *testing.T) {
	requests := 0
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var data struct{ Tools []llm.Tool }
		if err := json.NewDecoder(r.Body).Decode(&data); err != nil {
			t.Error(err)
		}
		requests++
		if requests == 1 {
			if len(data.Tools) != 0 {
				t.Error("unexpected tools", toolNames(data.Tools))
			}
			fmt.Fprint(w, "data: "+`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"web_search","arguments":"{}"}},{"index":1,"id":"b","type":"function","function":{"name":"web_fetch","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n")
		} else {
			if len(data.Tools) != 2 {
				t.Error("expected original web tools")
			}
			fmt.Fprint(w, "data: "+`{"choices":[{"delta":{"content":"hello"},"finish_reason":"stop"}]}`+"\n\n")
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer mock.Close()
	out, err := runCompletionLoop(context.Background(), llm.New(mock.URL, "sample", "", "generic"), []llm.Message{{Role: "user", Content: "안녕"}}, "sample", "off", "system", config.ToolsConfig{Enabled: true, Selection: "rules", MaxRounds: 4}, true, func(event string, _ any) error {
		if event == "tool_start" {
			t.Error("unexpected execution")
		}
		return nil
	})
	if err != nil || requests != 2 || out.Content != "hello" || len(out.ToolTrace) > 0 {
		t.Fatal(requests, err, out.Content)
	}
}

// Optional local experiment. File output can contain the configured prompt.
// Explicitly opt in with a private directory and a copy of the settings.
func TestSelectionCapture(t *testing.T) {
	dir := os.Getenv("SPARKTALK_ROUTE_CAPTURE")
	if dir == "" {
		t.Skip("local capture disabled")
	}
	cfg, _, err := config.Load(filepath.Join(dir, "settings.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if bundle := os.Getenv("SPARKTALK_ROUTE_BUNDLE"); bundle != "" {
		cfg.SelectManagedBundle(bundle)
		if cfg.Runtime.ActiveBundle != bundle {
			t.Fatal("unknown bundle", bundle)
		}
	}
	cfg.Server.Database = filepath.Join(t.TempDir(), "test.db")
	store, err := db.Open(cfg.Server.Database)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	_, err = store.CreateSession("probe", "", cfg.Model.DefaultModel, "off")
	if err != nil {
		t.Fatal(err)
	}
	s := &Server{db: store, cfg: cfg}
	s.media, err = media.New(cfg.Server.Database, cfg.Attachments)
	if err != nil {
		t.Fatal(err)
	}
	s.knowledge, err = knowledge.New(cfg.Server.Database)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ name, q string }{{"chat", "안녕"}, {"news", "오늘 주요 뉴스와 날씨를 검색해"}, {"prose", "다음 문장을 자연스럽게 번역해 줘. The road was still wet."}, {"other", "지난밤 축구 경기 결과는 어떻게 됐어?"}} {
		for _, mode := range []string{"full", "rules", "adaptive", "shadow"} {
			cfg.Tools.Selection = mode
			captured := make(chan []byte, 3)
			mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				data, _ := io.ReadAll(r.Body)
				captured <- data
				fmt.Fprint(w, "data: "+`{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}`+"\n\ndata: [DONE]\n\n")
			}))
			ctx := context.WithValue(context.Background(), referencePolicyKey{}, cfg.Context.Enabled || cfg.Memory.Enabled)
			cl := llm.New(mock.URL, cfg.Model.DefaultModel, "", cfg.Model.ModelType)
			_, err := runCompletionLoopForSessionWithMedia(s, "probe", ctx, cl, []llm.Message{{Role: "user", Content: tc.q}}, cfg.Model.DefaultModel, "off", cfg.Model.SystemPrompt, cfg.Tools, true, func(string, any) error { return nil }, func(db.Attachment) error { return nil })
			mock.Close()
			if err != nil || len(captured) != 1 {
				t.Fatal(tc.name, mode, err, len(captured))
			}
			if err = os.WriteFile(filepath.Join(dir, tc.name+"-"+mode+".json"), <-captured, 0600); err != nil {
				t.Fatal(err)
			}
		}
	}
}

func TestRouteScopeAndAttachments(t *testing.T) {
	var s *Server
	g := completionToolRegistry{handlers: map[string]registeredToolHandler{}}
	for _, n := range []string{"document_task", "document_generate", "attachment_read", "image_generate", "ssh_exec", "shorts_generate"} {
		g.definitions = append(g.definitions, testToolDefinition(n))
	}
	for _, tc := range []struct{ q, mime, required string }{
		{"이 사진 배경을 바다로 바꿔.", "image/png", "image_generate"},
		{"첨부 문서를 한국어로 번역해.", "application/pdf", "document_task"},
	} {
		ctx := withRequestAttachments(context.Background(), "probe", []db.Message{{Role: "user", Attachments: []db.Attachment{{MIME: tc.mime, Name: "test"}}}})
		m := []llm.Message{{Role: "user", UserRequest: &tc.q, Content: []map[string]any{{"type": "text", "text": "SSH 실행, 서버에서 명령을 실행해"}}}}
		p := s.planTools(ctx, "rules", m, g, false)
		if !p.keep[tc.required] || !p.keep["attachment_read"] || p.keep["ssh_exec"] || p.keep["web_search"] {
			t.Fatalf("wrong attachment selection %s %v", tc.mime, p.keep)
		}
	}
	for _, q := range []string{"@skill:translate 안녕", "계속", "그렇게 해"} {
		m := []llm.Message{{Role: "user", Content: q}}
		if p := s.planTools(context.Background(), "adaptive", m, g, false); p.keep != nil {
			t.Error(q, p)
		}
	}
	m := []llm.Message{{Role: "user", Content: "안녕"}}
	for _, ctx := range []context.Context{context.WithValue(context.Background(), workflowStageKey{}, &workflowStage{}), context.WithValue(context.Background(), steeringContinuationKey{}, true)} {
		if p := s.planTools(ctx, "rules", m, g, false); p.keep != nil {
			t.Error("stage or steering changed")
		}
	}
}

func TestSelectionPreviewBudget(t *testing.T) {
	path := filepath.Join(t.TempDir(), "db")
	store, err := db.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	cfg, _, err := config.Load(filepath.Join(t.TempDir(), "config.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	cfg.Memory.Enabled = false
	cfg.Context.WindowTokens = 100000
	cfg.Tools.Selection = "adaptive"
	s := &Server{cfg: cfg, db: store}
	client := llm.New("http://127.0.0.1:1", "test", "", "generic")
	_, err = store.CreateSession("probe", "", "test", "off")
	if err != nil {
		t.Fatal(err)
	}
	items := []db.Message{{Role: "user", Content: "안녕"}}
	ctx := context.Background()
	_, before, err := s.buildContext(ctx, "probe", items, "test", cfg, client, false, true)
	if err != nil {
		t.Fatal(err)
	}
	_, sent, err := s.buildContext(ctx, "probe", items, "test", cfg, client, false, false)
	if err != nil {
		t.Fatal(err)
	}
	if before.ToolSelection == nil || sent.ToolSelection == nil || sent.ToolSelection.Selected >= sent.ToolSelection.Available || !reflect.DeepEqual(before.ToolSelection.keep, sent.ToolSelection.keep) {
		t.Fatal(before.ToolSelection, sent.ToolSelection)
	}
	cfg.Tools.Selection = "shadow"
	_, shadow, err := s.buildContext(ctx, "probe", items, "test", cfg, client, false, false)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Tools.Selection = ""
	_, full, err := s.buildContext(ctx, "probe", items, "test", cfg, client, false, false)
	if err != nil {
		t.Fatal(err)
	}
	if full.ToolSelection != nil || shadow.EstimatedTokens != full.EstimatedTokens || full.EstimatedTokens <= sent.EstimatedTokens {
		t.Fatal("unexpected budget", full.EstimatedTokens, shadow.EstimatedTokens, sent.EstimatedTokens)
	}
}

func TestRouteWebPermission(t *testing.T) {
	for _, mode := range []string{"", "rules", "shadow", "adaptive"} {
		m := []llm.Message{{Role: "user", Content: "웹 검색 없이 PDF로 만들어"}}
		if routeWebEnabled(mode, m, false) {
			t.Fatal("revived disabled web")
		}
		if routeWebEnabled(mode, m, true) != (mode == "" || mode == "shadow") {
			t.Fatal("wrong permission", mode)
		}
	}
}

func TestRouteDecisionCases(t *testing.T) {
	data, err := os.ReadFile("../../docs/tool-selection-cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixtures struct {
		Cases []struct {
			ID, Input          string
			Required, Excluded []string
		}
	}
	if err = json.Unmarshal(data, &fixtures); err != nil {
		t.Fatal(err)
	}
	var registry completionToolRegistry
	known := map[string]bool{}
	for _, names := range routeFamilies {
		for _, name := range names {
			if known[name] {
				t.Fatal("duplicate route", name)
			}
			known[name] = true
			registry.definitions = append(registry.definitions, testToolDefinition(name))
		}
	}
	for _, tc := range fixtures.Cases {
		switch tc.ID {
		case "api", "cancel", "skill", "workflow", "fallback", "untrusted", "epub", "edit":
			continue // need separate fixtures
		}
		t.Run(tc.ID, func(t *testing.T) {
			m := []llm.Message{{Role: "user", Content: tc.Input}}
			for _, mode := range []string{"adaptive", "rules"} {
				var s *Server
				p := s.planTools(context.Background(), mode, m, registry, false)
				for _, name := range tc.Required {
					if !known[name] || p.keep != nil && !p.keep[name] {
						t.Errorf("missing %s (%s)", name, mode)
					}
				}
				for _, name := range tc.Excluded {
					if p.keep == nil || p.keep[name] {
						t.Errorf("unexpected %s (%s)", name, mode)
					}
				}
			}
		})
	}
}
