package config

import (
	"reflect"
	"sparktalk/internal/orchestrator"
	"testing"
)

func TestRetiredMusicRemovedWithoutChangingModelSet(t *testing.T) {
	cat, _ := orchestrator.LoadCatalog()
	ace, _ := cat.Component("extra-music-ace")
	ace.Endpoint = "http://custom-worker:8727"
	cat.Components = append(cat.Components, orchestrator.Component{ID: "extra-music-heart", ComposeAsset: "compose.extra-music-heart.yaml"})
	cat.Bundles[0].Components = append(cat.Bundles[0].Components, "extra-music-heart")
	if cat.Bundles[0].Bindings == nil {
		cat.Bundles[0].Bindings = map[string]orchestrator.Deployment{}
	}
	cat.Bundles[0].Bindings["extra-music-heart"] = orchestrator.Deployment{}
	for i, x := range cat.Components {
		if x.ID == ace.ID {
			cat.Components[i] = ace
		}
	}
	cfg := Config{Runtime: RuntimeConfig{Catalog: &cat, Bundle: cat.Bundles[0].ID, ActiveBundle: cat.Bundles[0].ID, AutoStart: true}}
	count := len(cat.Bundles)
	active := cfg.Runtime.ActiveBundle
	cfg.removeRetiredMusicSupport()
	cfg.ensureShortsSupport()
	cfg.removeRetiredMusicSupport()
	if len(cat.Bundles) != count || cfg.Runtime.ActiveBundle != active || cfg.Runtime.Bundle != active || !cfg.Runtime.AutoStart {
		t.Fatal("changed model set")
	}
	found := false
	for _, x := range cat.Components {
		if x.ID == "extra-music-heart" {
			t.Fatal("retired component reappeared")
		}
		if x.ID == ace.ID {
			found = true
			if !reflect.DeepEqual(x, ace) {
				t.Fatal("changed ACE deployment")
			}
		}
	}
	if !found {
		t.Fatal("removed ACE")
	}
	for _, b := range cat.Bundles {
		for _, id := range b.Components {
			if id == "extra-music-heart" {
				t.Fatal("stale membership")
			}
		}
		if _, ok := b.Bindings["extra-music-heart"]; ok {
			t.Fatal("stale binding")
		}
	}
	if cfg.SupportEnabled("music-heart") || cfg.SupportEndpoint("music-heart") != "" {
		t.Fatal("retired service still enabled")
	}
}

func TestSavedMusicDeploymentMigratesToFlashOnce(t *testing.T) {
	cat, err := orchestrator.LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	const id = "extra-music-ace"
	for i := range cat.Components {
		item := &cat.Components[i]
		if item.ID == id {
			item.Name, item.Model = "ACE-Step 1.5", "ace-turbo"
			item.Endpoint, item.MemoryGiB = "http://custom-worker:8727", 29
		}
	}
	oldModel, custom := "ace-xl", "스튜디오 음악"
	b := &cat.Bundles[0]
	b.Components = append(b.Components, id)
	if b.Bindings == nil {
		b.Bindings = make(map[string]orchestrator.Deployment)
	}
	b.Bindings[id] = orchestrator.Deployment{Model: &oldModel, Name: &custom}
	cfg := Config{Runtime: RuntimeConfig{Catalog: &cat, BuiltinRevision: 52}}
	for range 2 {
		cfg.Normalize()
		component, ok := cfg.Runtime.Catalog.Component(id)
		if !ok || component.Model != "ace-music-v1-flash" || component.Name != "Ace Music V1 Flash" || component.Endpoint != "http://custom-worker:8727" || component.MemoryGiB != 29 {
			t.Fatal("invalid migrated deployment", component)
		}
		bound, ok := cfg.Runtime.Catalog.ResolveComponent(b.ID, id)
		if !ok || bound.Model != component.Model || bound.Name != custom {
			t.Fatal("stale model or lost custom label", bound)
		}
	}
}

func TestMusicAndShortsSendToTheAcquiredEndpoint(t *testing.T) {
	for _, key := range []string{"music-ace", "shorts"} {
		t.Run(key, func(t *testing.T) {
			id := "extra-" + key
			cat, err := orchestrator.LoadCatalog()
			if err != nil {
				t.Fatal(err)
			}
			shared, private := "http://current:8727", "http://worker:8727"
			// Update the configuration snapshot without rebuilding its previous lookup indexes.
			for i := range cat.Components {
				if cat.Components[i].ID == id {
					cat.Components[i].Endpoint = shared
				}
			}
			cat.Bundles = []orchestrator.Bundle{
				{ID: "shared"},
				{ID: "private", Components: []string{id}, Bindings: map[string]orchestrator.Deployment{id: {Endpoint: &private}}},
			}
			cfg := Config{Runtime: RuntimeConfig{Catalog: &cat, Bundle: "private"}}
			for _, tc := range []struct{ active, want string }{{"", private}, {"shared", shared}, {"private", private}, {"shared", shared}} {
				cfg.Runtime.ActiveBundle = tc.active
				if got := cfg.SupportEndpoint(key); got != tc.want {
					t.Fatalf("active %q resolved to %q, want %q", tc.active, got, tc.want)
				}
			}
		})
	}
}

func TestTensaMusicLocalBudget(t *testing.T) {
	for _, tc := range []struct {
		endpoint  string
		old, want float64
	}{
		{"", 24, 12}, {"", 18, 18}, {"http://custom:8727", 24, 24},
	} {
		cat, err := orchestrator.LoadCatalog()
		if err != nil {
			t.Fatal(err)
		}
		for i := range cat.Components {
			x := &cat.Components[i]
			if x.ID == "extra-music-ace" {
				x.MemoryGiB = tc.old
				if tc.endpoint != "" {
					x.Endpoint = tc.endpoint
				}
			}
		}
		cfg := Config{Runtime: RuntimeConfig{Catalog: &cat, BuiltinRevision: 56}}
		cfg.Normalize()
		x, _ := cfg.Runtime.Catalog.Component("extra-music-ace")
		if x.MemoryGiB != tc.want {
			t.Errorf("%+v: got %v", tc, x.MemoryGiB)
		}
	}
}
