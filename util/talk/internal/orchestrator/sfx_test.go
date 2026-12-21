package orchestrator

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestSFXSetScopeAndWeights(t *testing.T) {
	cat, err := LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	x, ok := cat.Component("extra-sfx")
	if !ok || !x.IsSupport() || x.MemoryGiB != 7 || x.Model != "stable-audio-3-medium" || x.KeepResident || embeddedBuildAsset(x.ComposeAsset) != "extra-sfx" {
		t.Fatal(x)
	}
	for _, b := range cat.Bundles {
		_, ok := cat.ResolveSupport(b.ID, x.ID)
		if ok != (b.ID == "qwen38fn_exl3") {
			t.Fatalf("SFX membership in %s = %v", b.ID, ok)
		}
		b.StartSupport = true
		if slices.Contains(cat.StartBundleMembers(b).Components, x.ID) {
			t.Fatal("SFX started eagerly")
		}
	}
	items := componentModelAssets(x)
	if len(items) != 2 || len(items[0].Files) != 3 || len(items[1].Files) != 2 {
		t.Fatal(items)
	}
	for _, a := range items {
		if len(a.Revision) != 40 || a.Path != "/hf/edp1096/stable-audio-3/medium-f16" {
			t.Fatal(a)
		}
		for _, name := range a.Files {
			if len(a.SHA256[name]) != 64 {
				t.Fatal(name)
			}
		}
	}
}

func TestSFXWorkload(t *testing.T) {
	c, dir, _ := offlineAuxiliaryController(t)
	ctx := context.Background()
	if release, err := c.AcquireWorkload(ctx, "flash-next", "extra-sfx", 1.5); err == nil || release != nil {
		t.Fatal("unrelated preset acquired SFX")
	}
	seedAuxiliary(t, dir, "sparktalk-qwen38fn_exl3")
	release, err := c.AcquireWorkload(ctx, "qwen38fn_exl3", "extra-sfx", 1.5)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "sparktalk-sfx")); err != nil {
		t.Error(err)
	}
	if err := release(); err != nil {
		t.Fatal(err)
	}
}
