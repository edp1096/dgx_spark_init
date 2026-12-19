package config

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestQwenEXL3WeightSurvivesBundleSwitchAndRestart(t *testing.T) {
	const id = "qwen38fn_exl3"
	path := filepath.Join(t.TempDir(), "sparktalk.yaml")
	cfg, _, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	startup, auto := cfg.Runtime.Bundle, cfg.Runtime.AutoStart
	stock, _ := cfg.Runtime.Catalog.Bundle(id)
	for _, variant := range []string{"sc268", "sc268-mtp4", "abliterated"} {
		for i := range cfg.Runtime.Catalog.Bundles {
			b := &cfg.Runtime.Catalog.Bundles[i]
			if b.ID != id {
				continue
			}
			if b.Bindings == nil {
				t.Fatal("missing deployment bindings")
			}
			binding := b.Bindings[id]
			opts := map[string]string{"MODEL_VARIANT": variant}
			binding.RuntimeOptions = &opts
			b.Bindings[id] = binding
		}
		cfg.SelectManagedBundle("ds41")
		cfg.SelectManagedBundle(id)
		if err := Save(path, cfg); err != nil {
			t.Fatal(err)
		}
		cfg, _, err = Load(path)
		if err != nil {
			t.Fatal(err)
		}
		bundle, _ := cfg.Runtime.Catalog.Bundle(id)
		effective, ok := cfg.Runtime.Catalog.ResolveComponent(id, id)
		if !ok || effective.RuntimeOptions["MODEL_VARIANT"] != variant || effective.ModelPresentation.SelectedVariant != variant || bundle.Name != effective.Name {
			t.Fatalf("lost EXL3 variant %s on reload", variant)
		}
		if cfg.Runtime.Bundle != startup || cfg.Runtime.AutoStart != auto || cfg.Runtime.ActiveBundle != id || cfg.Model.DefaultModel != id || cfg.Model.ReasoningEffort != "medium" || cfg.Context.WindowTokens != 1048576 {
			t.Fatal("unexpected managed model defaults")
		}
		if variant == "abliterated" {
			if bundle.Name != stock.Name || bundle.Description != stock.Description {
				t.Fatal("stock EXL3 labels not restored")
			}
		} else if bundle.Name != "Qwen 3.8 Flash-Next EXL3" || !strings.Contains(bundle.Description, "2.68bpw") || !strings.Contains(bundle.Description, "Ablit 1.0") {
			t.Fatal(bundle.Name, bundle.Description)
		}
	}
}
