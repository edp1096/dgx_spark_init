package config

import (
	"path/filepath"
	"testing"
)

func TestGemma26LocalUpgrade(t *testing.T) {
	const id = "gemma4-26b-a4b"
	path := filepath.Join(t.TempDir(), "settings.yaml")
	c, _, e := Load(path)
	if e != nil {
		t.Fatal(e)
	}
	c.SelectManagedBundle("qwen38fn_exl3")
	start := c.Runtime.Bundle
	cat := c.Runtime.Catalog
	for i, x := range cat.Components {
		if x.ID == id {
			cat.Components = append(cat.Components[:i], cat.Components[i+1:]...)
			break
		}
	}
	for i, b := range cat.Bundles {
		if b.ID == id {
			cat.Bundles = append(cat.Bundles[:i], cat.Bundles[i+1:]...)
			break
		}
	}
	n := len(cat.Bundles)
	c.Runtime.BuiltinRevision = 55
	c.Normalize()
	c.Normalize()
	if c.Runtime.ActiveBundle != "qwen38fn_exl3" || c.Runtime.Bundle != start || len(c.Runtime.Catalog.Bundles) != n+1 {
		t.Fatal("changed selection or duplicated set")
	}
	x, ok := c.Runtime.Catalog.Component(id)
	if !ok || x.Host != "local" || x.Port != 18026 || x.Controller != "compose" || x.Model != "edp1096/Huihui-Gemma-4-26B-A4B-it-NVFP4" {
		t.Fatal("invalid local runtime", x)
	}
	c.Model.ReasoningEffort = "medium"
	c.SelectManagedBundle(id)
	if c.Model.ReasoningEffort != "none" {
		t.Fatal("inherited thinking from previous model")
	}
	c.Model.ReasoningEffort = "on"
	c.SelectManagedBundle(id)
	if c.Model.ReasoningEffort != "on" {
		t.Fatal("lost explicit thinking setting")
	}
	if c.Model.Endpoint != "http://127.0.0.1:18026" || c.Model.ModelType != "gemma4" || c.Model.DefaultModel != x.Model || c.Context.WindowTokens != 1048576 {
		t.Fatal("profile did not switch")
	}
	if e = Save(path, c); e != nil {
		t.Fatal(e)
	}
	loaded, _, e := Load(path)
	if e != nil || loaded.Runtime.ActiveBundle != id || loaded.Runtime.Bundle != start {
		t.Fatal("selection not preserved", e)
	}
	for _, b := range loaded.Runtime.Catalog.Bundles {
		if b.ID == "gemma31" || b.ID == "gemma4-31b-exl3" {
			t.Fatal("retired 31B restored")
		}
	}
}
