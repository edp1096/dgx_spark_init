package server

import "sparktalk/internal/llm"

func (r *completionToolRegistry) restrictTools(keep map[string]bool) {
	definitions := make([]llm.Tool, 0, len(r.definitions))
	for _, definition := range r.definitions {
		if keep[definition.Function.Name] {
			definitions = append(definitions, definition)
		}
	}
	r.definitions = definitions

	for name := range r.handlers {
		if !keep[name] {
			delete(r.handlers, name)
		}
	}

	ownersByIndex := map[int][]string{}
	prompts := make([]string, 0, len(r.prompts))
	for i, prompt := range r.prompts {
		owners, known := r.promptOwners[i]
		if !known {
			prompts = append(prompts, prompt)
			continue
		}
		for _, owner := range owners {
			if keep[owner] {
				ownersByIndex[len(prompts)] = owners
				prompts = append(prompts, prompt)
				break
			}
		}
	}
	r.prompts = prompts
	r.promptOwners = ownersByIndex
}

// Stable partition: place invariant tool definitions and their instructions
// before optional families. Keep workflow_start last for budget fallback.
func (r *completionToolRegistry) stableToolPrefix() {
	if len(r.definitions) == 0 {
		return
	}
	core := func(name string) bool {
		return name == "talk_control" || name == "context_read" || name == "skill_view"
	}
	defs := make([]llm.Tool, 0, len(r.definitions))
	prompts := make([]string, 0, len(r.prompts))
	owners := make(map[int][]string)
	for _, first := range []bool{true, false} {
		for _, t := range r.definitions {
			if core(t.Function.Name) == first {
				defs = append(defs, t)
			}
		}
		for i, prompt := range r.prompts {
			names, known := r.promptOwners[i]
			if (known && len(names) == 1 && core(names[0])) != first {
				continue
			}
			if known {
				owners[len(prompts)] = names
			}
			prompts = append(prompts, prompt)
		}
	}
	r.definitions, r.prompts, r.promptOwners = defs, prompts, owners
}
