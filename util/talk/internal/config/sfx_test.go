package config

import (
	"slices"
	"testing"

	"sparktalk/internal/orchestrator"
)

func TestSFXUpgrade(t *testing.T) {
	cat, err := orchestrator.LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	cat.Components = slices.DeleteFunc(cat.Components, func(x orchestrator.Component) bool { return x.ID == "extra-sfx" })
	for i := range cat.Bundles {
		b := &cat.Bundles[i]
		b.Components = slices.DeleteFunc(b.Components, func(id string) bool { return id == "extra-sfx" })
	}
	cfg := Config{Runtime: RuntimeConfig{Mode: "managed", Catalog: &cat, BuiltinRevision: 57, ActiveBundle: "qwen38fn_exl3"}}
	cfg.Normalize()
	cfg.Normalize()
	if !cfg.SupportEnabled("sfx") || cfg.SupportEndpoint("sfx") != "http://127.0.0.1:8731" {
		t.Fatal("local SFX missing")
	}
	for i := range cfg.Runtime.Catalog.Bundles {
		b := &cfg.Runtime.Catalog.Bundles[i]
		if b.ID == "qwen38fn_exl3" {
			endpoint := "http://127.0.0.1:18731"
			b.Bindings["extra-sfx"] = orchestrator.Deployment{Endpoint: &endpoint}
			if cfg.SupportEndpoint("sfx") != endpoint {
				t.Fatal("binding ignored")
			}
			delete(b.Bindings, "extra-sfx")
			b.Components = slices.DeleteFunc(b.Components, func(id string) bool { return id == "extra-sfx" })
		}
	}
	cfg.Normalize()
	if cfg.SupportEnabled("sfx") {
		t.Fatal("removed membership restored")
	}
}
