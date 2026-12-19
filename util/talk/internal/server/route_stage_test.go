package server

import (
	"context"
	"sparktalk/internal/llm"
	"sparktalk/internal/skills"
	"testing"
)

func TestStageSelection(t *testing.T) {
	var r completionToolRegistry
	for _, name := range []string{"context_read", "web_search", "web_fetch", "document_generate", "ssh_exec", "skill_view", "workflow_report", "custom_plugin"} {
		r.definitions = append(r.definitions, testToolDefinition(name))
	}
	stage := &workflowStage{workflow: "research-report", goal: "뉴스를 조사해", verify: "web_fetch", Skills: map[string]skills.Skill{"web-research": {Name: "web-research", Builtin: true, Toolsets: []string{"web"}}}}
	p := stageRoute("adaptive", stage, r)
	if p == nil || !p.keep["web_fetch"] || !p.keep["workflow_report"] || !p.keep["custom_plugin"] || p.keep["ssh_exec"] || p.keep["document_generate"] {
		t.Fatal(p)
	}
	stage.Skills = map[string]skills.Skill{"document-writing": {Name: "document-writing", Builtin: true}}
	if p = stageRoute("rules", stage, r); p == nil || !p.keep["document_generate"] {
		t.Fatal(p)
	}
	stage.verify = "ssh_exec"
	if stageRoute("adaptive", stage, r) != nil {
		t.Fatal("verification dependency missing")
	}
	stage.verify = ""
	stage.Skills["custom"] = skills.Skill{Name: "custom"}
	if stageRoute("adaptive", stage, r) != nil {
		t.Fatal("narrowed custom skills")
	}
}

func TestCoveredSkillKeepsRequiredTools(t *testing.T) {
	r := completionToolRegistry{skills: map[string]skills.Skill{"web-research": {Name: "web-research", Builtin: true}}, loaded: map[string]bool{"web-research": true}, handlers: map[string]registeredToolHandler{}}
	h := func(context.Context, llm.ToolCall, []llm.Message, eventEmitter) (registeredToolResult, error) {
		return registeredToolResult{}, nil
	}
	const args = `{"name":"web-research"}`
	r.handlers["web_search"] = h
	if r.coversSkill(args) {
		t.Fatal("missing fetch")
	}
	r.handlers["web_fetch"] = h
	if !r.coversSkill(args) {
		t.Fatal("unnecessary expansion")
	}
	r.skills["web-research"] = skills.Skill{Name: "web-research"}
	if r.coversSkill(args) {
		t.Fatal("custom skills need recovery")
	}
}
