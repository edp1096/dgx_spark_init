package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"strings"
	"testing"

	"sparktalk/internal/config"
	"sparktalk/internal/db"
	"sparktalk/internal/llm"
)

func TestCodeProjectLargeReadsAreIndexedAndFilePagingIsLossless(t *testing.T) {
	s, _ := testImageServer(t)
	var files []db.ArtifactFile
	for i := 0; i < 40; i++ {
		files = append(files, db.ArtifactFile{Name: fmt.Sprintf("chapter-%02d.md", i), Source: strings.Repeat("한글😀", 5000) + fmt.Sprint(i)})
	}
	a, err := s.db.CreateArtifact("session", "large", "Translation chapters", "", files)
	if err != nil {
		t.Fatal(err)
	}
	reg := newCompletionToolRegistry(s, "session", config.ToolsConfig{}, false, nil)
	call := func(args map[string]any) (registeredToolResult, error) {
		raw, _ := json.Marshal(args)
		return reg.handlers["code_project"](context.Background(), llm.ToolCall{Function: llm.FunctionCall{Arguments: string(raw)}}, nil, nil)
	}
	result, err := call(map[string]any{"action": "read", "project_id": a.ID})
	if err != nil || strings.Contains(result.Result, "한글") || len(result.Result) > 12000 || !strings.Contains(result.Result, "file_index") {
		t.Fatalf("whole book leaked into a read result: bytes=%d err=%v", len(result.Result), err)
	}
	var rebuilt strings.Builder
	for offset := 0; ; {
		result, err = call(map[string]any{"action": "read", "project_id": a.ID, "file_name": files[17].Name, "offset": offset})
		if err != nil {
			t.Fatal(err)
		}
		var page struct {
			Files   []db.ArtifactFile `json:"files"`
			Version int               `json:"version"`
			Next    int               `json:"next_offset"`
			More    bool              `json:"has_more"`
			Partial bool              `json:"partial"`
		}
		if err = json.Unmarshal([]byte(result.Result), &page); err != nil || len(page.Files) != 1 || page.Version != a.Version || !page.Partial {
			t.Fatalf("bad file page: %+v %v", page, err)
		}
		rebuilt.WriteString(page.Files[0].Source)
		if !page.More {
			break
		}
		if page.Next <= offset {
			t.Fatal("paging made no progress")
		}
		offset = page.Next
	}
	if rebuilt.String() != files[17].Source {
		t.Fatal("Unicode content changed across file pages")
	}
	for _, args := range []map[string]any{
		{"action": "read", "project_id": a.ID, "file_name": "missing.md"},
		{"action": "read", "project_id": a.ID, "file_name": files[0].Name, "offset": -1},
		{"action": "read", "project_id": a.ID, "file_name": files[0].Name, "offset": 999999},
		{"action": "read", "project_id": a.ID, "file_name": files[0].Name, "limit": 12001},
		{"action": "read", "project_id": a.ID, "offset": 1},
	} {
		if _, err = call(args); err == nil {
			t.Fatalf("invalid read accepted: %v", args)
		}
	}
	// The user-facing file panel/download endpoint must still receive all data.
	w := httptest.NewRecorder()
	s.artifactAPI(w, httptest.NewRequest("GET", "/api/artifacts/large?session_id=session", nil))
	var full db.Artifact
	if err = json.Unmarshal(w.Body.Bytes(), &full); w.Code != 200 || err != nil || len(full.Files) != 40 || full.Files[17].Source != files[17].Source || full.Version != a.Version {
		t.Fatalf("file data changed or disappeared from the UI: %d %v", w.Code, err)
	}
}

func TestCodeProjectLegacyImportToolEditAndRestore(t *testing.T) {
	s, _ := testImageServer(t)
	content := "```html\n<!doctype html><title>TETRIS</title><h1>RED</h1>\n```\n```css\nh1 {color:red}\n```"
	original, err := s.db.AddMessage("session", "assistant", content, "", nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	reg := newCompletionToolRegistry(s, "session", config.ToolsConfig{}, false, nil)
	if reg.err != nil {
		t.Fatal(reg.err)
	}
	items, err := s.db.Artifacts("session")
	if err != nil || len(items) != 1 {
		t.Fatalf("legacy import %+v %v", items, err)
	}
	id := items[0].ID
	call := func(args string) registeredToolResult {
		t.Helper()
		r, e := reg.handlers["code_project"](context.Background(), llm.ToolCall{ID: "edit", Function: llm.FunctionCall{Name: "code_project", Arguments: args}}, nil, func(event string, payload any) error {
			if event == "artifact_updated" {
				a := payload.(db.Artifact)
				saved, e := s.db.Artifact("session", a.ID, 0)
				if e != nil || saved.Version != a.Version {
					t.Error("event emitted before persistence")
				}
			}
			return nil
		})
		if e != nil {
			t.Fatal(e)
		}
		return r
	}
	raw, _ := json.Marshal(map[string]any{"action": "edit", "project_id": id, "base_version": 1, "summary": "색상 개선", "edits": []db.ArtifactEdit{{Name: "index.html", Operation: "replace", Old: "RED", New: "BLUE"}, {Name: "style.css", Operation: "replace", Old: "red", New: "blue"}}})
	call(string(raw))
	again := newCompletionToolRegistry(s, "session", config.ToolsConfig{}, false, nil)
	if again.err != nil {
		t.Fatal(again.err)
	}
	items, _ = s.db.Artifacts("session")
	if len(items) != 1 || items[0].Version != 2 {
		t.Fatalf("pool identity lost: %+v", items)
	}
	messages, _ := s.db.Messages("session")
	if messages[len(messages)-1].ID != original.ID || messages[len(messages)-1].Content != content {
		t.Fatal("legacy message changed")
	}
	w := httptest.NewRecorder()
	s.artifactAPI(w, httptest.NewRequest("POST", "/api/artifacts/"+id+"/restore?session_id=session", strings.NewReader(`{"base_version":2,"version":1}`)))
	if w.Code != 200 {
		t.Fatalf("restore %d %s", w.Code, w.Body.String())
	}
	var restored db.Artifact
	json.Unmarshal(w.Body.Bytes(), &restored)
	if restored.Version != 3 || !strings.Contains(restored.Files[0].Source, "RED") {
		t.Fatalf("bad restore: %+v", restored)
	}
	w = httptest.NewRecorder()
	s.artifactAPI(w, httptest.NewRequest("POST", "/api/artifacts/"+id+"/restore?session_id=session", strings.NewReader(`{"base_version":2,"version":1}`)))
	if w.Code != 409 {
		t.Fatalf("stale restore status %d", w.Code)
	}
	s.db.CreateSession("other", "other", "", "")
	w = httptest.NewRecorder()
	s.artifactAPI(w, httptest.NewRequest("GET", "/api/artifacts/"+id+"?session_id=other", nil))
	if w.Code != 404 {
		t.Fatalf("cross-session read %d", w.Code)
	}
}

func TestCodeProjectRejectsMalformedWritesAndPreservesSource(t *testing.T) {
	s, _ := testImageServer(t)
	a, err := s.db.CreateArtifact("session", "p", "Game", "", []db.ArtifactFile{{Name: "index.html", Source: "<h1>original</h1>"}})
	if err != nil {
		t.Fatal(err)
	}
	reg := newCompletionToolRegistry(s, "session", config.ToolsConfig{}, false, nil)
	call := func(raw string) (registeredToolResult, error) {
		return reg.handlers["code_project"](context.Background(), llm.ToolCall{ID: "c", Function: llm.FunctionCall{Name: "code_project", Arguments: raw}}, nil, nil)
	}
	// Replay the exact shape responsible for the production data loss.
	result, err := call(`{"action":"edit","project_id":"p","base_version":1,"edits":[{"name":"index.html","operation":"delete"},{"name":"index.html","operation":"create","source":"<h1>recovered</h1>"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	current, _ := s.db.Artifact("session", a.ID, 0)
	if current.Version != 2 || current.Files[0].Source != "<h1>recovered</h1>" {
		t.Fatalf("source discarded: %+v", current)
	}
	if !strings.Contains(result.Result, `"bytes":18`) || !strings.Contains(result.Result, `"sha256"`) {
		t.Fatalf("missing save receipt: %s", result.Result)
	}
	for _, edits := range []string{
		`[{"name":"index.html","operation":"delete"},{"name":"index.html","operation":"create"}]`,
		`[{"name":"index.html","operation":"delete"},{"name":"index.html","operation":"create","soruce":"lost"}]`,
		`[{"name":"index.html","operation":"write","source":null}]`,
		`[{"name":"index.html","operation":"write","source":"","new":"nonempty"}]`,
		`[{"name":"index.html","operation":"write","source":"   "}]`,
		`[{"name":"index.html","operation":"replace","old":"recovered"}]`,
		`[{"name":"index.html","old":"recovered","new":"new"}]`,
		`[{"name":"index.html","operation":"write","source":"<h1>recovered</h1>"}]`,
	} {
		_, err = call(`{"action":"edit","project_id":"p","base_version":2,"edits":` + edits + `}`)
		if err == nil {
			t.Fatalf("invalid write accepted: %s", edits)
		}
		saved, _ := s.db.Artifact("session", "p", 0)
		if saved.Version != 2 || saved.Files[0].Source != current.Files[0].Source {
			t.Fatalf("invalid write modified existing code: %+v", saved)
		}
	}
	_, err = call(`{"action":"edit","project_id":"p","base_version":2,"edits":[{"name":"index.html","operation":"write","source":"<h1>complete rewrite</h1>"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	_, err = call(`{"action":"create","title":"missing","files":[{"name":"index.html"}]}`)
	if err == nil {
		t.Fatal("missing initial source accepted")
	}
	_, err = call(`{"action":"edit","project_id":"p","base_version":3,"files":[{"name":"index.html","source":"wrong location"}],"edits":[{"name":"index.html","operation":"delete"}]}`)
	if err == nil {
		t.Fatal("ignored top-level files")
	}
}
