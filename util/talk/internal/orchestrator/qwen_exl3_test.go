package orchestrator

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

func TestQwenEXL3SelectSC(t *testing.T) {
	catalog, err := LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	original, _ := catalog.Component("qwen38fn_exl3")
	for _, variant := range []string{"abliterated", qwenEXL3SC, qwenEXL3SCMTP4} {
		t.Run(variant, func(t *testing.T) {
			c := original
			c.RuntimeOptions = map[string]string{"MODEL_VARIANT": variant}
			if err := validateRecipeOptions(c); err != nil {
				t.Fatal(err)
			}
			items := componentModelAssets(c)
			raw, err := composeAsset(c.ComposeAsset)
			if err != nil {
				t.Fatal(err)
			}
			var recipe map[string]any
			if err := yaml.Unmarshal(raw, &recipe); err != nil {
				t.Fatal(err)
			}
			service := recipe["services"].(map[string]any)["runtime"].(map[string]any)
			before, _ := json.Marshal(service)
			if err := applyQwenEXL3Checkpoint(service, c); err != nil {
				t.Fatal(err)
			}
			mounts := service["volumes"].([]any)
			if len(mounts) != 2 || !strings.HasSuffix(mounts[0].(string), ":/hf:ro") || !strings.HasSuffix(mounts[1].(string), ":/runtime") {
				t.Fatal("expected only model and cache mounts", mounts)
			}
			cmd := service["command"].([]any)
			if cmd[0] != items[0].Path {
				t.Fatal(cmd)
			}
			if variant == "abliterated" {
				for i := 1; i <= 7; i++ {
					if !slices.Contains(items[0].Files, fmt.Sprintf("model-%05d-of-00007.safetensors", i)) {
						t.Fatal("partial NG6 or MTP donor accepted as full HQ", i)
					}
				}
				if !slices.Contains(items[0].Files, "ngram_embedding.safetensors") || !slices.Contains(items[0].Files, "model.safetensors.index.json") {
					t.Fatal("missing HQ table or index")
				}
				after, _ := json.Marshal(service)
				if len(items) != 1 || items[0].Repo != qwenEXL3Base || string(before) != string(after) {
					t.Fatal("changed stock recipe")
				}
				return
			}
			if len(items) != 3 || items[0].Repo != qwenEXL3Trunk || items[1].Repo != qwenEXL3Base || items[2].Repo != qwenEXL3Vector {
				t.Fatal(items)
			}
			for _, it := range items {
				if !it.HubCache || len(it.Files) == 0 || len(it.Revision) != 40 || !strings.HasSuffix(it.Path, it.Revision) {
					t.Fatal(it)
				}
			}
			if slices.Contains(items[0].Files, "ngram_embedding.safetensors") || !slices.Contains(items[1].Files, "ngram_embedding.safetensors") || len(items[2].Files) != 1 || items[2].SHA256[qwenEXL3VectorName] != qwenEXL3VectorSHA {
				t.Fatal("wrong table or vector selection")
			}
			for i := 1; i <= 6; i++ {
				if !slices.Contains(items[0].Files, fmt.Sprintf("model-%05d-of-00006.safetensors", i)) {
					t.Fatal("missing shard", i)
				}
			}
			mtp := variant == qwenEXL3SCMTP4
			if slices.Contains(items[1].Files, "model-00007-of-00007.safetensors") != mtp || slices.Contains(cmd, any("--mtp4")) != mtp || !slices.Contains(cmd, any(items[1].Path)) || !slices.Contains(cmd, any(items[2].Path+"/"+qwenEXL3VectorName)) {
				t.Fatal(cmd)
			}
			env := service["environment"].(map[string]any)
			if value, present := env["SPARKTALK_EXL3_TILE_ROWS"]; present == mtp || (present && value != "32") {
				t.Fatalf("unexpected tile override for %s: %v", variant, value)
			}

		})
	}
	for _, opts := range []map[string]string{{"MODEL_VARIANT": "official"}, {"MODEL_VARIANT": "other"}, {"MODEL_VARIANT": ""}, {"MTP_TOKENS": "8"}} {
		c := original
		c.RuntimeOptions = opts
		if validateRecipeOptions(c) == nil {
			t.Error("invalid options accepted", opts)
		}
	}
	c := original
	c.RuntimeOptions = map[string]string{"MODEL_VARIANT": qwenEXL3SC}
	if err := applyQwenEXL3Checkpoint(map[string]any{}, c); err == nil {
		t.Fatal("malformed recipe accepted")
	}
}

func TestQwenEXL3PrefillProfile(t *testing.T) {
	valid := qwenPrefillProfile{Profile: "paired-prefill-v2", TileRows: 32, MinPairedRows: 512, PairedCalls: 49, HCTile: []int{128, 64, 8, 3}}
	if !valid.matches(qwenEXL3SC, valid.Profile) || valid.matches("abliterated", valid.Profile) || valid.matches(qwenEXL3SCMTP4, valid.Profile) {
		t.Fatal("paired prefill profile is specific to SC268")
	}
	for _, change := range []func(*qwenPrefillProfile){
		func(p *qwenPrefillProfile) { p.TileRows = 16 },
		func(p *qwenPrefillProfile) { p.MinPairedRows = 128 },
		func(p *qwenPrefillProfile) { p.PairedCalls = 0 },
		func(p *qwenPrefillProfile) { p.HCTile = nil },
		func(p *qwenPrefillProfile) { p.Profile = "compact-parallel-v1" },
		func(p *qwenPrefillProfile) { p.Fallback = "build" },
	} {
		invalid := valid
		change(&invalid)
		if invalid.matches(qwenEXL3SC, valid.Profile) {
			t.Errorf("unexpected prefill receipt accepted: %+v", invalid)
		}
	}
	legacy := qwenPrefillProfile{Profile: "compact-parallel-v1", TileRows: 16, Fallback: "build"}
	if !legacy.matches(qwenEXL3SC, legacy.Profile) || legacy.matches(qwenEXL3SC, valid.Profile) {
		t.Fatal("invalid 16-row fallback handling")
	}
}

func TestQwenEXL3BoundVariant(t *testing.T) {
	cat, err := LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	id := "qwen38fn_exl3"
	old, _ := cat.Bundle(id)
	apply := func(variant string) {
		for i := range cat.Bundles {
			if b := &cat.Bundles[i]; b.ID == id {
				options := map[string]string{"MODEL_VARIANT": variant}
				binding := b.Bindings[id]
				binding.RuntimeOptions = &options
				b.Bindings[id] = binding
			}
		}
		cat, err = ValidateCatalog(cat)
		if err != nil {
			t.Fatal(err)
		}
	}
	apply(qwenEXL3SCMTP4)
	b, _ := cat.Bundle(id)
	c, _ := cat.ResolveComponent(id, id)
	if c.Name != b.Name || b.Name != "Qwen 3.8 Flash-Next EXL3" || !strings.Contains(b.Description, "2.68bpw") || !strings.Contains(b.Description, "Ablit 1.0") || b.ModelID != old.ModelID || !reflect.DeepEqual(b.Components, old.Components) || c.ModelPresentation.SelectedVariant != qwenEXL3SCMTP4 {
		t.Fatal(b, c.ModelPresentation)
	}
	apply("abliterated")
	b, _ = cat.Bundle(id)
	if b.Name != old.Name || b.Description != old.Description {
		t.Fatal(b)
	}
	b.Name = "Custom Qwen"
	b.Description = "Test description"
	c.RuntimeOptions = map[string]string{"MODEL_VARIANT": qwenEXL3SC}
	b.updateQwenEXL3Label(c)
	if b.Name != "Custom Qwen" || b.Description != "Test description" {
		t.Fatal("overwrote custom labels")
	}
}

func TestQwenEXL3HealthIdentifiesVariant(t *testing.T) {
	c, err := NewController()
	if err != nil {
		t.Fatal(err)
	}
	x, _ := c.Catalog().Component("qwen38fn_exl3")
	for _, served := range []string{"", "abliterated", qwenEXL3SC, qwenEXL3SCMTP4, "sc268-base"} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			p := qwenEXL3Profile{Variant: served, NgramBits: 6, MTPBits: 4}
			if served == qwenEXL3SC || served == qwenEXL3SCMTP4 {
				if served == qwenEXL3SC {
					p.MTPBits = 2.5
				}
				p.MTPExperts, p.MTPSharedBits = 512, 6
				p.DirectionSHA256 = qwenEXL3VectorSHA
				p.Projection.Strength, p.Projection.Layers, p.Projection.Writers, p.Projection.Hidden = 1, 48, 144, 2560
				p.Projection.Prefill, p.Projection.Decode = true, true
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"backend": "tensorfold", "ok": true, "context_length": 1048576, "exl3_profile": p})
		}))
		x.HealthURL = server.URL
		for _, want := range []string{"abliterated", qwenEXL3SC, qwenEXL3SCMTP4} {
			x.RuntimeOptions = map[string]string{"MODEL_VARIANT": want}
			if c.httpHealthy(context.Background(), x) != (served == want || served == "" && want == "abliterated") {
				t.Errorf("served %q want %q", served, want)
			}
		}
		server.Close()
	}
}

func TestQwenEXL3RejectsUnverifiedVariant(t *testing.T) {
	c := Component{RuntimeOptions: map[string]string{"MODEL_VARIANT": qwenEXL3SCMTP4}}
	p := qwenEXL3Profile{Variant: qwenEXL3SCMTP4, NgramBits: 6, MTPBits: 4, MTPExperts: 512, MTPSharedBits: 6, DirectionSHA256: qwenEXL3VectorSHA}
	p.Projection.Strength, p.Projection.Layers, p.Projection.Writers, p.Projection.Hidden = 1, 48, 144, 2560
	p.Projection.Prefill, p.Projection.Decode = true, true
	if !p.matches(c) {
		t.Fatal("matching profile rejected")
	}
	for _, change := range []func(*qwenEXL3Profile){
		func(p *qwenEXL3Profile) { p.Variant = "" },
		func(p *qwenEXL3Profile) { p.NgramBits = 8 },
		func(p *qwenEXL3Profile) { p.MTPBits = 2.5 },
		func(p *qwenEXL3Profile) { p.MTPExperts = 511 },
		func(p *qwenEXL3Profile) { p.MTPSharedBits = 4 },
		func(p *qwenEXL3Profile) { p.DirectionSHA256 = "" },
		func(p *qwenEXL3Profile) { p.Projection.Prefill = false },
		func(p *qwenEXL3Profile) { p.Projection.Decode = false },
		func(p *qwenEXL3Profile) { p.Projection.Layers = 47 },
		func(p *qwenEXL3Profile) { p.Projection.MTPProjected = true },
	} {
		invalid := p
		change(&invalid)
		if invalid.matches(c) {
			t.Errorf("accepted incomplete profile %+v", invalid)
		}
	}
}

func TestTalkQwenKeepsChatAndTitlePrefixes(t *testing.T) {
	raw, err := composeAsset(qwenEXL3Compose)
	if err != nil {
		t.Fatal(err)
	}
	var recipe struct {
		Services map[string]struct {
			Command []string `yaml:"command"`
		} `yaml:"services"`
	}
	if err := yaml.Unmarshal(raw, &recipe); err != nil {
		t.Fatal(err)
	}
	cmd := recipe.Services["runtime"].Command
	i := slices.Index(cmd, "--kept-prefixes")
	if i < 0 || i+1 >= len(cmd) || cmd[i+1] != "8" {
		t.Fatalf("missing concurrent chat/title checkpoints: %v", cmd)
	}
}
