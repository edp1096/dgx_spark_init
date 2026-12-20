package config

import (
	"sparktalk/internal/orchestrator"
	"testing"
)

func TestConstrainedSetsExcludeSharedAudioAfterReload(t *testing.T) {
	cat, err := orchestrator.LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	for i := range cat.Bundles {
		cat.Bundles[i].DisabledSupport = nil
	}
	cfg := Config{Runtime: RuntimeConfig{Mode: "managed", Catalog: &cat, BuiltinRevision: 52}}
	cfg.Normalize()
	for _, id := range []string{"flash-next-fp4-local", "glm53-worker-extra", "ds41"} {
		cfg.Runtime.ActiveBundle = id
		for _, key := range []string{"fish", "music-ace"} {
			if cfg.SupportEnabled(key) || !cfg.SupportDisabled(key) {
				t.Fatalf("%s exposes %s", id, key)
			}
			if _, ok := cfg.Runtime.Catalog.ResolveSupport(id, "extra-"+key); ok {
				t.Fatalf("%s resolves %s", id, key)
			}
		}
	}
	cfg.Runtime.ActiveBundle = "qwen38fn_exl3"
	if !cfg.SupportEnabled("fish") || !cfg.SupportEnabled("music-ace") {
		t.Fatal("unrelated set changed")
	}
	for _, id := range []string{"extra-fish", "extra-music-ace"} {
		if _, ok := cfg.Runtime.Catalog.Component(id); !ok {
			t.Fatal("global service removed", id)
		}
	}
	cfg.Normalize()
	b, _ := cfg.Runtime.Catalog.Bundle("flash-next-fp4-local")
	if len(b.DisabledSupport) != 2 {
		t.Fatal("normalization is not idempotent", b.DisabledSupport)
	}
}

func TestManagedFishQ4Migration(t *testing.T) {
	for _, tc := range []struct {
		name       string
		model      string
		budget     float64
		wantName   string
		wantModel  string
		wantBudget float64
	}{
		{"Fish Drama3 KoEn160", "drama-3-int4-koen160", 40, "Fish Drama3 Rust Q4", "drama-rs-q4", 28},
		{"Custom", "drama-3-int4-koen160", 36, "Custom", "drama-rs-q4", 36},
		{"My Fish", "custom-model", 40, "My Fish", "custom-model", 40},
		{"My Q4", "drama-rs-q4", 40, "My Q4", "drama-rs-q4", 40},
	} {
		cat, err := orchestrator.LoadCatalog()
		if err != nil {
			t.Fatal(err)
		}
		for i := range cat.Components {
			x := &cat.Components[i]
			if x.ID == "extra-fish" {
				x.Name, x.Model, x.MemoryGiB = tc.name, tc.model, tc.budget
			}
		}
		c := Config{Runtime: RuntimeConfig{Mode: "managed", Catalog: &cat, BuiltinRevision: 56}}
		for range 2 {
			c.Normalize()
			x, ok := c.Runtime.Catalog.Component("extra-fish")
			if !ok || x.Name != tc.wantName || x.Model != tc.wantModel || x.MemoryGiB != tc.wantBudget {
				t.Fatalf("migration %+v got %+v", tc, x)
			}
		}
	}
}
