package orchestrator

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
)

// WithInstalledOverlay annotates the UI copy. Multiple overlays can occupy
// the same prepared YAQA directory. Never fetch anything or expose arbitrary
// strings from a user-managed metadata file.
func (component Component) WithInstalledOverlay(host Host, modelCache string) Component {
	if component.Controller != "ds41-cluster" || host.Address != "" || component.RuntimeOptions["DSV41_WEIGHTS"] == "micachi-50" || component.RuntimeOptions["DSV41_WEIGHTS"] == "joaosump-50" {
		return component
	}
	if host.ModelCache != "" {
		modelCache = host.ModelCache
	}
	if !filepath.IsAbs(modelCache) {
		return component
	}
	file := filepath.Join(modelCache, "tensorfold", "deepseek-v41-flash-1214", "models", "yaqa-abliterated", "ABLIT_META.json")
	info, err := os.Stat(file)
	if err != nil || !info.Mode().IsRegular() || info.Size() > 64<<10 {
		return component
	}
	f, err := os.Open(file)
	if err != nil {
		return component
	}
	defer f.Close()
	var meta struct {
		Source string `json:"source"`
	}
	const diablo = "drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo"
	if json.NewDecoder(io.LimitReader(f, 64<<10)).Decode(&meta) != nil || meta.Source != diablo {
		return component
	}
	presentation := modelPresentation(component)
	for i, weight := range presentation.Weights {
		if weight.ID == "abliterated" {
			presentation.Weights[i].Label = "YAQA · Diablo · L10–35"
			presentation.Weights[i].Repositories = []string{"74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA", diablo}
		}
	}
	component.ModelPresentation = presentation
	return component
}
