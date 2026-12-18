package config

import (
	"sparktalk/internal/orchestrator"
	"strings"
)

func (c *Config) normalizeRuntimeDisplayNames() {
	if c.Runtime.Catalog == nil {
		return
	}
	for i := range c.Runtime.Catalog.Components {
		item := &c.Runtime.Catalog.Components[i]
		if item.ID == "ds41" && item.Controller == "ds41-cluster" && item.Model == "DeepSeek-V4.1-Flash-TF" && strings.HasPrefix(item.Name, "DeepSeek V4.1 Flash 1017 ") && item.RuntimeOptions != nil {
			item.RuntimeOptions["MODEL_VARIANT"] = "official"
		}
		item.Name = orchestrator.RuntimeDisplayName(item.ID, item.Name)
	}
	for i := range c.Runtime.Catalog.Bundles {
		item := &c.Runtime.Catalog.Bundles[i]
		item.Name = orchestrator.RuntimeDisplayName(item.ID, item.Name)
		if item.ID == "ds41" {
			for _, previous := range []string{"TensorFold EXL3 2.8bit", "MiaLab TensorFold EXL3 2.92bpw"} {
				item.Description = strings.Replace(item.Description, previous, "Mia TensorFold YAQA 2.86bpw", 1)
			}
		}
		for id, binding := range item.Bindings {
			if binding.Name != nil {
				name := orchestrator.RuntimeDisplayName(id, *binding.Name)
				binding.Name = &name
				item.Bindings[id] = binding
			}
		}
		if item.ID == "qwen38fn_exl3" && item.Description == "1× DGX Spark · Native ExLlamaV3 · 원본 3bit HQ h6 ng6 · Q8 KV · YaRN 1M · MTP 3 · 비전 · Qwen Image 2.1·ASR·TTS" {
			item.Description = "1× DGX Spark · ExLlamaV3 · EXL3 3bit HQ h6 ng6 · Q8 KV · YaRN 1M · MTP 3 · 비전 · Qwen Image 2.1·ASR·TTS"
		}
	}
}
