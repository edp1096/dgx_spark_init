package config

import (
	"sparktalk/internal/orchestrator"
)

// Add the local preset once without changing either selection or custom sets.
func (c *Config) addLocalPreset(id string) {
	cat := c.Runtime.Catalog
	if cat == nil {
		return
	}
	_, ok := cat.Hosts["local"]
	if !ok {
		return
	}
	for _, b := range cat.Bundles {
		if b.ID == id {
			return
		}
	}
	known := map[string]bool{}
	for _, x := range cat.Components {
		known[x.ID] = true
	}
	if known[id] {
		return
	}
	defaults, err := orchestrator.LoadCatalog()
	if err != nil {
		return
	}
	x, ok := defaults.Component(id)
	if !ok {
		return
	}
	b, ok := defaults.Bundle(id)
	if !ok {
		return
	}
	cat.Components = append(cat.Components, x)
	members := []string{id}
	for _, m := range b.Components {
		if m == id {
			continue
		}
		if known[m] {
			members = append(members, m)
		} else {
			delete(b.Bindings, m)
		}
	}
	b.Components = members
	cat.Bundles = append(cat.Bundles, b)
}

// Move only the original auto-addressed worker deployment.
func (c *Config) localizeNemoChonk() {
	cat := c.Runtime.Catalog
	if cat == nil {
		return
	}
	for i := range cat.Components {
		x := &cat.Components[i]
		if x.ID == "nemochonk" && x.ComposeAsset == "compose.nemochonk.yaml" && x.Controller == "compose" && x.Host == "worker" && x.AutoAddress && x.Port == 30161 {
			x.Host = "local"
			x.Endpoint = "http://127.0.0.1:30161"
			x.HealthURL = x.Endpoint + "/health"
		}
	}
}
