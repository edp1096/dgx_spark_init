package config

import (
	"reflect"
	"sparktalk/internal/orchestrator"
	"testing"
)

func TestDigitizerUpgradePreservesSavedDeploymentsAndMembership(t *testing.T) {
	catalog, err := orchestrator.LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	components := catalog.Components[:0]
	for _, component := range catalog.Components {
		if component.ID != "extra-digitizer" {
			components = append(components, component)
		}
	}
	catalog.Components = components
	memberships := map[string][]string{}
	for _, bundle := range catalog.Bundles {
		memberships[bundle.ID] = append([]string(nil), bundle.Components...)
	}
	cfg := Config{Runtime: RuntimeConfig{Catalog: &catalog}}
	cfg.ensureDigitizerSupport()
	found := false
	for i, component := range catalog.Components {
		if component.ID == "extra-digitizer" {
			found = true
			catalog.Components[i].Endpoint = "http://custom:9000"
		}
	}
	if !found {
		t.Fatal("saved catalog did not acquire extraction support")
	}
	cfg.ensureDigitizerSupport()
	count := 0
	for _, component := range catalog.Components {
		if component.ID == "extra-digitizer" {
			count++
			if component.Endpoint != "http://custom:9000" {
				t.Fatal("custom endpoint overwritten")
			}
		}
	}
	if count != 1 {
		t.Fatal("duplicate support service")
	}
	for _, bundle := range catalog.Bundles {
		if !reflect.DeepEqual(bundle.Components, memberships[bundle.ID]) {
			t.Fatal("model set membership changed")
		}
	}
}
