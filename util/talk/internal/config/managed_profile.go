package config

import (
	"sparktalk/internal/orchestrator"
	"strings"
)

func (c *Config) applyManagedRuntime() {
	c.ApplyManagedBundle(c.Runtime.ActiveBundle)
}

// A newly selected set starts at its model default. Normalization and
// restarting the same set retain an explicitly chosen setting.
func (c *Config) SelectManagedBundle(bundle string) {
	bundle = strings.ToLower(strings.TrimSpace(bundle))
	changed := c.Runtime.ActiveBundle != bundle
	c.Runtime.ActiveBundle = bundle
	c.Normalize()
	if changed {
		c.ApplyManagedFeatureDefaults(bundle)
		if bundle == "gemma4-26b-a4b" && c.Model.ModelType == "gemma4" {
			c.Model.ReasoningEffort = "none"
		}
		if c.Model.ModelType == "mistral5" {
			c.Model.ReasoningEffort = "off"
		}
	}
	if changed && (c.Model.ModelType == "qwen3.8" || c.Model.ModelType == "qwen3.8-vllm" || c.Model.ModelType == "qwen3.8-tensorfold" || c.Model.ModelType == "qwen38fn_exl3") {
		c.Model.ReasoningEffort = "medium"
	}
}

// ApplyManagedBundle updates only the live model profile. Runtime.Bundle is
// the user's startup default and must not be changed by a live model switch.
func (c *Config) ApplyManagedBundle(bundle string) {
	catalog, _ := orchestrator.LoadCatalog()
	if c.Runtime.Catalog != nil {
		var err error
		catalog, err = orchestrator.ValidateCatalog(*c.Runtime.Catalog)
		if err != nil {
			return
		}
	}
	profile, ok := catalog.Bundle(strings.ToLower(strings.TrimSpace(bundle)))
	if !ok {
		return
	}
	c.Model.DefaultModel, c.Model.ModelType = profile.ModelID, profile.ModelType
	c.Context.WindowTokens = profile.ContextTokens
	present := map[string]bool{}
	for _, id := range profile.Components {
		component, _ := catalog.ResolveComponent(profile.ID, id)
		role := component.ServiceRole()
		present[role] = true
		endpoint := strings.TrimRight(component.Endpoint, "/")
		switch role {
		case "llm":
			c.Model.Endpoint = endpoint
		case "asr":
			c.ASR.Endpoint, c.ASR.Model = endpoint, component.Model
		case "tts":
			c.TTS.Endpoint, c.TTS.Model = endpoint, component.Model
		case "image":
			c.Image.Endpoint, c.Image.Model = endpoint, component.Model
			if component.ComposeAsset == "compose.qwen-image21.yaml" {
				c.Image.Mode = "qwen-image21"
			} else if component.ComposeAsset == "compose.qwim-mmh3.yaml" {
				c.Image.Mode = "reference"
			}
		case "media":
			c.Extra.MediaEndpoint, c.ASR.FFmpegEndpoint = endpoint, endpoint
		case "ssh":
			c.Extra.SSHEndpoint = endpoint
		case "embedding":
			c.Embedding.Endpoint = endpoint
		case "digitizer":
			c.Extra.DigitizerEndpoint = endpoint
		case "documents":
			c.Extra.DocumentsEndpoint = endpoint
		case "collector":
			c.Extra.CollectorEndpoint = endpoint
		}
	}
	// A set cannot call services it does not contain; preserve user toggles for present members.
	if !present["asr"] {
		c.ASR.Enabled = false
	}
	if !present["tts"] {
		c.TTS.Enabled = false
	}
	if !present["image"] {
		c.Image.Enabled = false
	}
	// Shared support services remain available independently of model membership.
	for _, component := range catalog.SupportComponents(profile.ID) {
		endpoint := strings.TrimRight(component.Endpoint, "/")
		spec, _ := component.SupportSpec()
		switch spec.Key {
		case "media":
			c.Extra.MediaEndpoint, c.ASR.FFmpegEndpoint = endpoint, endpoint
		case "ssh":
			c.Extra.SSHEndpoint = endpoint
		case "collector":
			c.Extra.CollectorEndpoint = endpoint
		case "embedding":
			c.Embedding.Endpoint = endpoint
		case "digitizer":
			c.Extra.DigitizerEndpoint = endpoint
		case "documents":
			c.Extra.DocumentsEndpoint = endpoint
		}
	}
	c.Model.ReasoningEffort = normalizeReasoningEffort(c.Model.ModelType, c.Model.ReasoningEffort)
}

// A set switch resets feature defaults from its actual components and allowed
// shared services. Normalization of the same set preserves explicit switches.
func (c *Config) ApplyManagedFeatureDefaults(id string) {
	if c.Runtime.Mode != "managed" {
		return
	}
	catalog, err := orchestrator.LoadCatalog()
	if c.Runtime.Catalog != nil {
		catalog, err = orchestrator.ValidateCatalog(*c.Runtime.Catalog)
	}
	if err != nil {
		return
	}
	if _, ok := catalog.Bundle(id); !ok {
		return
	}
	roles := map[string]bool{}
	for _, x := range catalog.BundleComponents(id) {
		roles[x.ServiceRole()] = true
	}
	c.ASR.Enabled = roles["asr"]
	c.TTS.Enabled = roles["tts"]
	c.Image.Enabled = roles["image"]
	c.Embedding.Enabled = roles["embedding"]
	support := map[string]bool{}
	for _, x := range catalog.SupportComponents(id) {
		if spec, ok := x.SupportSpec(); ok {
			support[spec.Key] = true
		}
	}
	c.Tools.MediaImportEnabled = support["media"]
	c.Extra.CollectorEnabled = support["collector"]
	c.Extra.DocumentsEnabled = support["documents"]
	c.Extra.SSHEnabled = support["ssh"]
}
