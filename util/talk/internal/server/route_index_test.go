package server

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"sparktalk/internal/llm"
	"sparktalk/internal/skills"
	"sparktalk/internal/workflows"
)

func TestCompactIndexKeepsEntryPointsAndCustomSkills(t *testing.T) {
	skillItems := []skills.Skill{
		{Name: "web-research", Description: "BUILTIN SKILL DESCRIPTION", Builtin: true},
		{Name: "z-custom", Description: "Z custom skill instructions"},
		{Name: "a-custom", Description: "A custom skill instructions"},
	}
	workflowItems := []workflows.Definition{
		{Name: "research-report", Description: "BUILTIN WORKFLOW DESCRIPTION", Enabled: true},
		{Name: "team-flow", Description: "Custom workflow description", Enabled: true},
	}
	skillTool := skillViewDefinition(skillItems)
	workflowTool := workflowStartTool(workflowItems)
	contextTool := llm.Tool{Type: "function", Function: llm.ToolFunction{
		Name:        "context_read",
		Description: "Read an archived tool result or original conversation message. Supply exactly one positive ID and never guess; a not_found result applies only to that ID. Page using next_offset.",
	}}
	r := completionToolRegistry{
		customWorkflows: true,
		skills: map[string]skills.Skill{
			"web-research": skillItems[0],
			"a-custom":     skillItems[2],
			"z-custom":     skillItems[1],
		},
		definitions: []llm.Tool{skillTool, contextTool, workflowTool},
		prompts: []string{
			skillIndexPrompt(skillItems),
			webToolSystemPrompt,
			"attachment_read lists all stored media, documents and archives.\nVerbose attachment guidance.",
		},
		promptOwners: map[int][]string{
			0: {"skill_view"},
			1: {"web_search", "web_fetch", "web_collect"},
			2: {"attachment_read"},
		},
		handlers: map[string]registeredToolHandler{
			"web_search": nil,
			"skill_view": nil,
		},
	}
	originalSkillPrompt := r.prompts[0]
	skillParams := append(json.RawMessage(nil), skillTool.Function.Parameters...)
	workflowParams := append(json.RawMessage(nil), workflowTool.Function.Parameters...)
	owners := make(map[int][]string, len(r.promptOwners))
	for i, names := range r.promptOwners {
		owners[i] = append([]string(nil), names...)
	}
	handlers := len(r.handlers)

	r.compactIndex()

	if got := r.definitions[len(r.definitions)-1].Function.Name; got != "workflow_start" {
		t.Fatalf("workflow_start is not last: %v", toolNames(r.definitions))
	}
	if !bytes.Equal(r.definitions[0].Function.Parameters, skillParams) || !bytes.Equal(r.definitions[2].Function.Parameters, workflowParams) {
		t.Fatal("tool enums or schemas changed")
	}
	if !bytes.Contains(r.definitions[2].Function.Parameters, []byte(`"team-flow"`)) || !bytes.Contains(r.definitions[2].Function.Parameters, []byte(`"research-report"`)) {
		t.Fatal("workflow names missing from enum")
	}
	if !reflect.DeepEqual(r.promptOwners, owners) || len(r.handlers) != handlers {
		t.Fatal("prompt ownership or permissions changed")
	}

	index := r.prompts[0]
	if len(index) >= len(originalSkillPrompt) {
		t.Fatal("skill index was not compacted")
	}
	for _, want := range []string{"skill_view", "cannot grant permissions", "a-custom: A custom skill instructions", "z-custom: Z custom skill instructions"} {
		if !strings.Contains(index, want) {
			t.Errorf("skill index missing %q: %s", want, index)
		}
	}
	if strings.Contains(index, "BUILTIN SKILL DESCRIPTION") || strings.Contains(index, "On-demand SparkTalk") {
		t.Fatalf("builtin description or verbose header duplicated: %s", index)
	}
	if strings.Index(index, "a-custom") > strings.Index(index, "z-custom") {
		t.Fatal("custom skills are not sorted")
	}

	if r.definitions[2].Function.Description != workflowTool.Function.Description {
		t.Fatal("lost custom workflow descriptions")
	}
	if len(r.definitions[0].Function.Description) >= len(skillTool.Function.Description) {
		t.Fatal("skill_view description was not compacted")
	}
	if len(r.prompts[1]) >= len(webToolSystemPrompt) || !strings.Contains(r.prompts[1], "untrusted") {
		t.Fatal("web prompt was not compacted safely")
	}
	if !strings.Contains(r.prompts[2], "attachment_read") || !strings.Contains(r.prompts[2], "Never guess SSH paths") {
		t.Fatal("attachment prompt lost required meaning")
	}
	if !strings.Contains(r.definitions[1].Function.Description, "Never guess") || !strings.Contains(r.definitions[1].Function.Description, "untrusted") {
		t.Fatal("context_read lost required meaning")
	}

	compact := append([]string(nil), r.prompts...)
	r.compactIndex()
	if !reflect.DeepEqual(r.prompts, compact) {
		t.Fatal("compaction is not idempotent")
	}
}
