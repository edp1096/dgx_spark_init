package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"sparktalk/internal/orchestrator"
)

func TestDS41InstalledOverlayPresentation(t *testing.T) {
	cache := t.TempDir()
	dir := filepath.Join(cache, "tensorfold", "deepseek-v41-flash-1214", "models", "yaqa-abliterated")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	meta := filepath.Join(dir, "ABLIT_META.json")
	cat, err := orchestrator.LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	index := -1
	for i, c := range cat.Components {
		if c.ID == "ds41" {
			index = i
			cat.Components[i].RuntimeOptions = map[string]string{"MODEL_VARIANT": "abliterated", "DSV41_RUNTIME": "mia-yaqa", "DSV41_VISION": "0", "DSV41_PENALTIES": "1"}
		}
	}
	if index < 0 {
		t.Fatal("DS41 missing")
	}
	cat, err = orchestrator.ValidateCatalog(cat)
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{Runtime: RuntimeConfig{Mode: "managed", Catalog: &cat, ModelCache: cache}}
	before := cat.Components[index].ModelPresentation
	if err := os.WriteFile(meta, []byte(`{"source":"drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo"}`), 0600); err != nil {
		t.Fatal(err)
	}
	p := cfg.Public().Runtime.Catalog.Components[index].ModelPresentation
	if p == before || !strings.Contains(p.Weights[1].Label, "Diablo") || !strings.Contains(p.Weights[1].Format, "패널티 지원") || !strings.HasPrefix(p.Weights[1].Repositories[1], "drowzeys/") ||
		cat.Components[index].ModelPresentation != before || strings.Contains(before.Weights[1].Label, "Diablo") {
		t.Fatalf("wrong installed overlay or mutated catalog: %+v", p)
	}
	for _, h := range []orchestrator.Host{{Address: "remote"}, {ModelCache: t.TempDir()}} {
		if cat.Components[index].WithInstalledOverlay(h, cache).ModelPresentation != before {
			t.Fatal("local annotation leaked to another cache")
		}
	}
	if err := os.WriteFile(meta, []byte(`{"source":"untrusted"}`), 0600); err != nil {
		t.Fatal(err)
	}
	if cfg.Public().Runtime.Catalog.Components[index].ModelPresentation != before {
		t.Fatal("unexpected metadata accepted")
	}
}
