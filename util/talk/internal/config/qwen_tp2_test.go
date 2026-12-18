package config

import (
	"sparktalk/internal/orchestrator"
	"testing"
)

func TestQwenTP2PresetRetired(t *testing.T) {
	for _, active := range []string{"ds41", "flash-next-tp2"} {
		c := Config{}
		c.Normalize()
		c.Runtime.BuiltinRevision = 2
		c.Runtime.Bundle = active
		c.Runtime.ActiveBundle = active
		c.Runtime.AutoStart = true
		cat := c.Runtime.Catalog
		cat.Components = append(cat.Components, orchestrator.Component{ID: "flash-next-tp2", Controller: "qwen38-cluster"})
		cat.Bundles = append(cat.Bundles, orchestrator.Bundle{ID: "flash-next-tp2", Components: []string{"flash-next-tp2", "nemotron-asr"}})
		c.Normalize()
		c.Normalize()
		if _, ok := c.Runtime.Catalog.Bundle("flash-next-tp2"); ok {
			t.Fatal("retired preset returned")
		}
		if _, ok := c.Runtime.Catalog.Component("flash-next-tp2"); ok {
			t.Fatal("retired component returned")
		}
		want := active
		if active == "flash-next-tp2" {
			want = "flash-next"
			if c.Runtime.AutoStart {
				t.Fatal("replacement would autostart")
			}
		}
		if c.Runtime.Bundle != want || c.Runtime.ActiveBundle != want {
			t.Fatal("wrong selection", c.Runtime.Bundle, c.Runtime.ActiveBundle)
		}
	}
}
