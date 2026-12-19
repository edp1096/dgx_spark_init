package server

import "strings"

// addToolPrompt appends prompts and records the exact tool names that own each
// appended prompt index.
func (r *completionToolRegistry) addToolPrompt(names string, prompts ...string) {
	owners := strings.Fields(names)
	for _, prompt := range prompts {
		index := len(r.prompts)
		r.prompts = append(r.prompts, prompt)
		if r.promptOwners == nil {
			r.promptOwners = make(map[int][]string)
		}
		r.promptOwners[index] = append([]string(nil), owners...)
	}
}
