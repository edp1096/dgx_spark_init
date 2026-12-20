package config

import (
	"reflect"
	"sparktalk/internal/orchestrator"
	"testing"
)

func TestEmbeddingMigrationPreservesCoreAndScopesSearch(t *testing.T) {
	c := Config{}
	c.Normalize()
	c.Runtime.BuiltinRevision = 37
	c.Runtime.ActiveBundle = "flash-next"
	c.Embedding.Enabled = true
	before, _ := c.Runtime.Catalog.ResolveComponent("flash-next", "flash-next")
	for i := range c.Runtime.Catalog.Components {
		if c.Runtime.Catalog.Components[i].ID == "extra-embedding" {
			c.Runtime.Catalog.Components[i].KeepResident = false
		}
	}
	for i := range c.Runtime.Catalog.Bundles {
		b := &c.Runtime.Catalog.Bundles[i]
		ids := []string{}
		for _, id := range b.Components {
			if id != "extra-embedding" {
				ids = append(ids, id)
			}
		}
		b.Components = ids
		delete(b.Bindings, "extra-embedding") // The simulated pre-embedding catalog has no binding either.
	}
	c.Normalize()
	c.Normalize()
	after, _ := c.Runtime.Catalog.ResolveComponent("flash-next", "flash-next")
	if !reflect.DeepEqual(before, after) || c.Runtime.ActiveBundle != "flash-next" || !c.Embedding.Enabled {
		t.Fatal("migration changed core or user preference")
	}
	for _, id := range []string{"qwen38fn_exl3", "flash-next"} {
		c.Runtime.ActiveBundle = id
		want := id == "qwen38fn_exl3"
		if c.SemanticSearchEnabled() != want {
			t.Fatal("semantic scope", id)
		}
		x, member := c.Runtime.Catalog.ResolveComponent(id, "extra-embedding")
		if member != want || (member && (!x.KeepResident || !x.StartAfterLLM)) {
			t.Fatal("residency scope", id)
		}
	}
	c.Runtime.Mode = "external"
	if !c.SemanticSearchEnabled() {
		t.Fatal("external service permission lost")
	}
	c.Embedding.Enabled = false
	if c.SemanticSearchEnabled() {
		t.Fatal("disabled preference ignored")
	}
	if _, err := orchestrator.ValidateCatalog(*c.Runtime.Catalog); err != nil {
		t.Fatal(err)
	}
}

func TestDeepSeekWorkerEmbeddingMigration(t *testing.T) {
	for _, custom := range []bool{false, true} {
		cat, err := orchestrator.LoadCatalog()
		if err != nil {
			t.Fatal(err)
		}
		host := cat.Hosts["worker"]
		host.Address = "192.168.10.72"
		cat.Hosts["worker"] = host
		for i := range cat.Components {
			if cat.Components[i].ID == "extra-embedding" {
				cat.Components[i].MemoryGiB = 4
				if custom {
					cat.Components[i].MemoryGiB = 7
				}
			}
		}
		for i := range cat.Bundles {
			b := &cat.Bundles[i]
			if b.ID == "ds41" {
				d := orchestrator.Deployment{}
				if custom {
					local := "local"
					d.Host = &local
				}
				b.Bindings["extra-embedding"] = d
			}
		}
		c := Config{Runtime: RuntimeConfig{Mode: "managed", ActiveBundle: "ds41", Catalog: &cat, BuiltinRevision: 56}}
		c.Embedding.Enabled = true
		c.Normalize()
		c.Normalize()
		x, ok := c.Runtime.Catalog.ResolveComponent("ds41", "extra-embedding")
		address, hostID, budget := "192.168.10.72", "worker", 6.0
		if custom {
			address, hostID, budget = "127.0.0.1", "local", 7
		}
		if !ok || x.Host != hostID || x.MemoryGiB != budget || x.BindAddress != address || x.Endpoint != "http://"+address+":8701" || x.HealthURL != x.Endpoint+"/health" || c.Embedding.Endpoint != x.Endpoint || !c.SemanticSearchEnabled() {
			t.Fatalf("migration custom=%t: %+v, endpoint %s", custom, x, c.Embedding.Endpoint)
		}
		c.SelectManagedBundle("qwen38fn_exl3")
		if c.Embedding.Endpoint != "http://127.0.0.1:8701" {
			t.Fatal("worker address leaked to Qwen")
		}
	}
}
