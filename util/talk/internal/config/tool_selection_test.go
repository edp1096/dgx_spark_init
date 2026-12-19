package config

import (
	"path/filepath"
	"testing"
)

func TestToolSelectionModes(t *testing.T) {
	path := filepath.Join(t.TempDir(), "settings.yaml")
	c, _, err := Load(path)
	if err != nil || c.Tools.Selection != "" {
		t.Fatal(err, c.Tools.Selection)
	}
	for _, mode := range []string{"shadow", "rules", "adaptive", "invalid", ""} {
		c.Tools.Selection = mode
		if err = Save(path, c); err != nil {
			t.Fatal(err)
		}
		c, _, err = Load(path)
		if mode == "invalid" {
			mode = ""
		}
		if err != nil || c.Tools.Selection != mode {
			t.Fatal(err, c.Tools.Selection, mode)
		}
	}
}
