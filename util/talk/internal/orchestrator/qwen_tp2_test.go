package orchestrator

import "testing"

func TestRetiredQwenAssetsExcluded(t *testing.T) {
	for _, name := range []string{"recipes/qwen38-tp2.tar.gz", "flash-next/radixark_launch.py", "model-prepare/radixark-local.json"} {
		if _, err := assets.ReadFile("assets/" + name); err == nil {
			t.Errorf("retired asset embedded: %s", name)
		}
	}
	c := Component{Controller: "qwen38-cluster"}
	if c.isCluster() || recipeID(c) != "" {
		t.Fatal("retired cluster controller enabled")
	}
	if _, _, err := QwenQADCheckpoint("radixark"); err == nil {
		t.Fatal("retired checkpoint enabled")
	}
}
