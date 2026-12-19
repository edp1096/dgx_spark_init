package server

import (
	"reflect"
	"sort"
	"testing"

	"sparktalk/internal/llm"
)

func testToolDefinition(name string) llm.Tool {
	return llm.Tool{Type: "function", Function: llm.ToolFunction{Name: name}}
}

func toolNames(definitions []llm.Tool) []string {
	names := make([]string, 0, len(definitions))
	for _, definition := range definitions {
		names = append(names, definition.Function.Name)
	}
	return names
}

func handlerNames(handlers map[string]registeredToolHandler) []string {
	names := make([]string, 0, len(handlers))
	for name := range handlers {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func TestRestrictToolsFiltersDefinitionsHandlersAndPrompts(t *testing.T) {
	r := completionToolRegistry{
		definitions: []llm.Tool{
			testToolDefinition("alpha"),
			testToolDefinition("beta"),
			testToolDefinition("gamma"),
			testToolDefinition("delta"),
		},
		handlers: map[string]registeredToolHandler{
			"alpha": nil,
			"beta":  nil,
			"gamma": nil,
			"delta": nil,
		},
		prompts: []string{
			"unknown-first",
			"alpha-only",
			"beta-only",
			"shared-alpha-beta",
			"shared-beta-gamma",
			"shared-gamma-delta",
			"unknown-last",
		},
		promptOwners: map[int][]string{
			1: {"alpha"},
			2: {"beta"},
			3: {"alpha", "beta"},
			4: {"beta", "gamma"},
			5: {"gamma", "delta"},
		},
	}

	r.restrictTools(map[string]bool{"alpha": true, "gamma": true, "beta": false})

	wantDefinitions := []string{"alpha", "gamma"}
	if got := toolNames(r.definitions); !reflect.DeepEqual(got, wantDefinitions) {
		t.Fatalf("definitions = %v, want %v", got, wantDefinitions)
	}
	wantHandlers := []string{"alpha", "gamma"}
	if got := handlerNames(r.handlers); !reflect.DeepEqual(got, wantHandlers) {
		t.Fatalf("handlers = %v, want %v", got, wantHandlers)
	}
	wantPrompts := []string{
		"unknown-first",
		"alpha-only",
		"shared-alpha-beta",
		"shared-beta-gamma",
		"shared-gamma-delta",
		"unknown-last",
	}
	if !reflect.DeepEqual(r.prompts, wantPrompts) {
		t.Fatalf("prompts = %v, want %v", r.prompts, wantPrompts)
	}
}

func TestRestrictToolsNilKeepRemovesOwnedContent(t *testing.T) {
	r := completionToolRegistry{
		definitions: []llm.Tool{testToolDefinition("beta"), testToolDefinition("gamma")},
		handlers: map[string]registeredToolHandler{
			"beta":  nil,
			"gamma": nil,
		},
		prompts: []string{"unknown", "beta-only", "shared-beta-gamma", "empty-owners"},
		promptOwners: map[int][]string{
			1: {"beta"},
			2: {"beta", "gamma"},
			3: {},
		},
	}

	r.restrictTools(nil)

	if len(r.definitions) != 0 {
		t.Fatalf("definitions = %v, want empty", toolNames(r.definitions))
	}
	if len(r.handlers) != 0 {
		t.Fatalf("handlers = %v, want empty", handlerNames(r.handlers))
	}
	wantPrompts := []string{"unknown"}
	if !reflect.DeepEqual(r.prompts, wantPrompts) {
		t.Fatalf("prompts = %v, want %v", r.prompts, wantPrompts)
	}
}

func TestRestrictToolsWithoutPromptOwnersPreservesPrompts(t *testing.T) {
	r := completionToolRegistry{
		definitions: []llm.Tool{testToolDefinition("alpha"), testToolDefinition("beta")},
		handlers: map[string]registeredToolHandler{
			"alpha": nil,
			"beta":  nil,
		},
		prompts: []string{"first", "second", "third"},
	}

	r.restrictTools(map[string]bool{"beta": true})

	wantDefinitions := []string{"beta"}
	if got := toolNames(r.definitions); !reflect.DeepEqual(got, wantDefinitions) {
		t.Fatalf("definitions = %v, want %v", got, wantDefinitions)
	}
	wantHandlers := []string{"beta"}
	if got := handlerNames(r.handlers); !reflect.DeepEqual(got, wantHandlers) {
		t.Fatalf("handlers = %v, want %v", got, wantHandlers)
	}
	wantPrompts := []string{"first", "second", "third"}
	if !reflect.DeepEqual(r.prompts, wantPrompts) {
		t.Fatalf("prompts = %v, want %v", r.prompts, wantPrompts)
	}
}
