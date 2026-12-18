package orchestrator

import "sparktalk/internal/modelidentity"

const ACEMusicV1Flash = "ace-music-v1-flash"

// Normalize persisted references before indexing or importing a catalog.
func NormalizeRuntimeIdentities(catalog *Catalog) {
	flashMusic := false
	for i := range catalog.Components {
		x := &catalog.Components[i]
		x.ID = modelidentity.CanonicalID(x.ID)
		x.Model = modelidentity.CanonicalID(x.Model)
		x.Container = modelidentity.CanonicalContainer(x.Container)
		x.ComposeAsset = modelidentity.CanonicalCompose(x.ComposeAsset)
		if x.ID == "extra-music-ace" && isManagedMusic(*x) {
			x.Model = ACEMusicV1Flash
			flashMusic = true
		}
	}
	for i := range catalog.Bundles {
		b := &catalog.Bundles[i]
		b.ID = modelidentity.CanonicalID(b.ID)
		b.ModelID = modelidentity.CanonicalID(b.ModelID)
		b.ModelType = modelidentity.CanonicalID(b.ModelType)
		for j := range b.Components {
			b.Components[j] = modelidentity.CanonicalID(b.Components[j])
		}
		bindings := make(map[string]Deployment, len(b.Bindings))
		for id, binding := range b.Bindings {
			// The shared worker serves one model. Keep deployment overrides,
			// including custom names and memory budgets, across upgrades.
			if flashMusic && id == "extra-music-ace" {
				binding.Model = nil
			} else if binding.Model != nil {
				value := modelidentity.CanonicalID(*binding.Model)
				binding.Model = &value
			}
			if binding.Container != nil {
				value := modelidentity.CanonicalContainer(*binding.Container)
				binding.Container = &value
			}
			bindings[modelidentity.CanonicalID(id)] = binding
		}
		if b.Bindings != nil {
			b.Bindings = bindings
		}
	}
}
