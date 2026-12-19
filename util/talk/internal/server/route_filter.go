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
