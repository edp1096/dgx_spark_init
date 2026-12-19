package server

import (
	"encoding/json"
	"strings"
)

// Stage boundaries are the only place where automatic workflow selection
// changes the working set. Never classify the generated guide or tool results.
func stageRoute(mode string, stage *workflowStage, r completionToolRegistry) *routePlan {
	if stage == nil || stage.workflow == "" || (mode != "rules" && mode != "adaptive") || stage.ImagePhase != "" {
		return nil
	}
	families := map[string]bool{"attachment": true}
	switch stage.workflow {
	case "research-report":
		families["web"], families["knowledge"] = true, true
		families["document"] = stage.Skills["document-writing"].Name != ""
	case "code-development", "bug-repair":
		families["code"], families["ssh"], families["web"] = true, true, true
	case "server-diagnosis":
		families["ssh"], families["web"] = true, true
	case "document-production":
		families["document"], families["web"], families["knowledge"] = true, true, true
	case "media-report":
		families["media"], families["web"] = true, true
	default:
		return nil
	}
	for _, skill := range stage.Skills {
		if !skill.Builtin {
			return nil
		}
		for _, set := range skill.Toolsets {
			switch set {
			case "documents":
				families["document"] = true
			case "image":
				families["media"] = true
			default:
				if _, ok := routeFamilies[set]; !ok {
					return nil
				}
				families[set] = true
			}
		}
	}
	// A workflow can have additional requirements in its original request.
	requested, _ := routeRules(stage.goal)
	for _, family := range requested {
		families[family] = true
	}
	if families["history"] || families["memory"] {
		families["history"], families["memory"] = true, true
	}
	if families["browser"] || families["knowledge"] || families["media"] {
		families["web"] = true
	}
	p := &routePlan{Mode: mode, Reason: "stage", Available: len(r.definitions), keep: map[string]bool{}}
	for _, t := range r.definitions {
		p.catalog = append(p.catalog, t.Function.Name)
		p.keep[t.Function.Name] = true
	}
	for family, names := range routeFamilies {
		if !families[family] {
			for _, name := range names {
				delete(p.keep, name)
			}
		}
	}
	if stage.verify != "" && !p.keep[stage.verify] {
		return nil
	}
	if p.keep["document_generate"] && stage.workflow != "media-report" && !userURLPattern.MatchString(stage.goal) && !strings.Contains(stage.goal, "@resume:") {
		p.format = singleDocumentFormat(stage.goal)
	}
	p.Selected = len(p.keep)
	return p
}

// Built-in procedures whose working tools are already present need no
// registry expansion. Unknown, edited and incomplete skills keep full recovery.
func (r completionToolRegistry) coversSkill(arguments string) bool {
	var a struct {
		Name string `json:"name"`
	}
	if json.Unmarshal([]byte(arguments), &a) != nil {
		return false
	}
	item, ok := r.skills[a.Name]
	if !ok || !item.Builtin || !r.loaded[a.Name] {
		return false
	}
	switch a.Name {
	case "web-research":
		return r.handlers["web_search"] != nil && r.handlers["web_fetch"] != nil
	case "document-writing":
		return r.handlers["document_generate"] != nil
	case "code-writing", "code-review":
		return r.handlers["code_project"] != nil
	}
	return false
}
