package orchestrator

import (
	"strings"
	"testing"
)

func TestExecutionHostPathsDoNotFallBackToLocalAccount(t *testing.T) {
	cat, err := LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	cat.Hosts["third"] = Host{Address: "192.0.2.2", DataDir: "/srv/sparktalk", ModelCache: "/mnt/models/huggingface"}
	c := newController(cat)
	c.ConfigurePaths("/tmp/local-app", "/tmp/local-hf")
	component := Component{Host: "third", ComposeAsset: "compose.qwen3-tts.yaml"}
	data, cache, err := c.runtimeHostPaths(component)
	if err != nil {
		t.Fatal(err)
	}
	if data != "/srv/sparktalk" || cache != "/mnt/models/huggingface" {
		t.Fatalf("wrong host paths: %s %s", data, cache)
	}
	env := strings.Join(runtimePathEnvironment(component, data, cache), "\n")
	if !strings.Contains(env, "SPARKTALK_QWEN_TTS_MODEL_DIR=/mnt/models/qwen3-tts") {
		t.Fatal(env)
	}
	component.ComposeAsset = "compose.nemotron-asr.yaml"
	if !strings.Contains(strings.Join(runtimePathEnvironment(component, data, cache), "\n"), "SPARKTALK_NEMO_MODEL_DIR=/mnt/models/nemo-speech") {
		t.Fatal("ASR ignores host model cache")
	}
}

func TestDigitizerPreparationAndComposeUseExecutionHostCache(t *testing.T) {
	cat, err := LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	cat.Hosts["ocr-remote"] = Host{Address: "192.0.2.9", DataDir: "/srv/talk", ModelCache: "/mnt/models/huggingface"}
	c := newController(cat)
	c.ConfigurePaths("/tmp/local-app", "/tmp/local-hf")
	component := Component{Host: "ocr-remote", ComposeAsset: "compose.extra-digitizer.yaml"}
	data, cache, err := c.runtimeHostPaths(component)
	if err != nil {
		t.Fatal(err)
	}
	prepared := digitizerModelCache(cache)
	if prepared != "/mnt/models/sparktalk-ocr-gpu" {
		t.Fatal(prepared)
	}
	env := strings.Join(runtimePathEnvironment(component, data, cache), "\n")
	if !strings.Contains(env, "SPARKTALK_OCR_CACHE="+prepared) {
		t.Fatal(env)
	}
	if strings.Contains(env, "/tmp/local") {
		t.Fatal("OCR cache leaked local account paths into remote recipe")
	}
}

func TestDigitizerReleasePreparesOnlyPinnedGGUFPair(t *testing.T) {
	items := componentModelAssets(Component{ComposeAsset: "compose.extra-digitizer.yaml"})
	if len(items) != 1 || items[0].Repo != "AtomicChat/Unlimited-OCR-2-GGUF" || len(items[0].Revision) != 40 || !items[0].HubCache {
		t.Fatalf("digitizer release is not pinned: %+v", items)
	}
	item := items[0]
	if len(item.Files) != 2 || len(item.SHA256) != 2 {
		t.Fatalf("unexpected OCR downloads: %+v", item)
	}
	for _, name := range []string{"Unlimited-OCR-2-Q8_0.gguf", "mmproj-Unlimited-OCR-2-F16.gguf"} {
		if len(item.SHA256[name]) != 64 {
			t.Fatalf("unverified model file %s", name)
		}
	}
}

func TestDigitizerExposesPinnedWeightPreparation(t *testing.T) {
	c := Component{ID: "extra-digitizer", ComposeAsset: "compose.extra-digitizer.yaml"}
	info := modelPresentation(c)
	if info == nil || info.SelectedVariant != "q8_0" || len(info.Weights) != 1 || len(info.Weights[0].Repositories) != 1 {
		t.Fatalf("missing digitizer model preparation option: %+v", info)
	}
	if err := ValidateModelPreparationVariant(c, "q8_0"); err != nil {
		t.Fatal(err)
	}
	if err := ValidateModelPreparationVariant(c, "bf16"); err == nil {
		t.Fatal("unqualified digitizer profile offered")
	}
}
