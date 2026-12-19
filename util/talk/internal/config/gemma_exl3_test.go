package config

import (
	"sparktalk/internal/orchestrator"
	"testing"
)

func TestGemmaEXL3Retired(t *testing.T) {
	const id = "gemma4-31b-exl3"
	var c Config
	c.Normalize()
	cat := c.Runtime.Catalog
	if _, ok := cat.Bundle(id); ok {
		t.Fatal("retired bundle in fresh catalog")
	}
	cat.Components = append(cat.Components, orchestrator.Component{ID: id, ComposeAsset: "compose.gemma4-31b-exl3.yaml", Role: "llm"})
	cat.Bundles = append(cat.Bundles, orchestrator.Bundle{ID: id, Components: []string{id}})
	c.Runtime.Bundle = "ds41"
	c.Runtime.ActiveBundle = id
	c.Runtime.AutoStart = true
	c.Runtime.BuiltinRevision = 53
	c.Normalize()
	c.Normalize()
	if _, ok := c.Runtime.Catalog.Component(id); ok {
		t.Fatal("retired Gemma component retained")
	}
	if _, ok := c.Runtime.Catalog.Bundle(id); ok {
		t.Fatal("retired Gemma bundle retained")
	}
	if c.Runtime.ActiveBundle != "ds41" || c.Runtime.Bundle != "ds41" || c.Runtime.AutoStart {
		t.Fatal("unexpected fallback for retired Gemma selection")
	}
}
