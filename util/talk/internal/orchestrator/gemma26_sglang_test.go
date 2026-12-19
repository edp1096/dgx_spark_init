package orchestrator

import (
	"bytes"
	"testing"
)

func TestGemma26SGLangRuntime(t *testing.T) {
	const id = "gemma4-26b-a4b"
	cat, err := LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	c, ok := cat.Component(id)
	if !ok || c.Host != "local" || c.WorkerHost != "" || c.Controller != "compose" {
		t.Fatalf("not local %+v", c)
	}
	manifest := componentModelAssets(c)
	if len(manifest) != 2 || manifest[0].Repo != c.Model || manifest[1].Repo != "google/gemma-4-26B-A4B-it-assistant" {
		t.Fatal("incomplete model manifest")
	}
	recipe, err := composeAsset(c.ComposeAsset)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range manifest {
		if len(m.Revision) != 40 || !bytes.Contains(recipe, []byte(m.Path)) {
			t.Fatal("unmatched checkpoint", m.Repo)
		}
	}
	info := modelPresentation(c)
	if info == nil || len(info.Weights) != 1 || len(info.Weights[0].Repositories) != 2 {
		t.Fatal("missing preparation UI")
	}
	c.RuntimeOptions = map[string]string{"MODEL_VARIANT": info.SelectedVariant}
	if err := validateRecipeOptions(c); err != nil {
		t.Fatal("preparation variant", err)
	}
	root := "assets/" + embeddedBuildAsset(c.ComposeAsset) + "/"
	for _, f := range []string{"Dockerfile", "base/chat_template.jinja", "base/patch_tool_index.py", "launch.py", "patch_tool_index.py", "patch_rope.py", "patch_responses.py", "chat_template.jinja"} {
		if data, err := assets.ReadFile(root + f); err != nil || len(data) == 0 {
			t.Fatal(f, err)
		}
	}
}

func TestGemma26MTPOptions(t *testing.T) {
	for _, v := range []string{"0", "1", "2", "3", "4", "-1", ""} {
		err := validateRecipeOptions(Component{ComposeAsset: "compose.gemma4-26b-a4b.yaml", RuntimeOptions: map[string]string{"MTP_TOKENS": v}})
		if (err == nil) != (v == "0" || v == "1" || v == "2" || v == "3") {
			t.Fatal("MTP", v, err)
		}
	}
}
