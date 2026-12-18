package orchestrator

import (
	"fmt"
	"strings"
)

const (
	qwenEXL3StockName  = "Qwen 3.8 Flash-Next EXL3 3bit"
	qwenEXL3SCName     = "Qwen 3.8 Flash-Next EXL3 2.68bpw"
	qwenEXL3Compose    = "compose.qwen38fn_exl3.yaml"
	qwenEXL3SC         = "sc268"
	qwenEXL3SCMTP4     = "sc268-mtp4"
	qwenEXL3Base       = "alesha-pro/Huihui-Qwen3.8-Flash-Next-abliterated-exl3-3bit-hq_h6_ng6"
	qwenEXL3BaseRev    = "3b585c458f9fcf3322e76cff2c635c2cb81c5869"
	qwenEXL3Trunk      = "turboderp/Qwen3.8-Flash-Next-exl3"
	qwenEXL3TrunkRev   = "d660113325e1eba20e760a9063580139bdbdfc22"
	qwenEXL3Vector     = "alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF"
	qwenEXL3VectorRev  = "81ffc3aea411ba07c69e77c4a1e292161404ea99"
	qwenEXL3VectorName = "Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf"
	qwenEXL3VectorSHA  = "59f9ae8b4372107ae79044278a4406bdfe8f8861fe599aa5848515f0d072be38"
)

type qwenEXL3Profile struct {
	Variant         string  `json:"variant"`
	NgramBits       int     `json:"ngram_bits"`
	MTPBits         float64 `json:"mtp_bits"`
	MTPExperts      int     `json:"mtp_experts"`
	MTPSharedBits   int     `json:"mtp_shared_bits"`
	DirectionSHA256 string  `json:"direction_sha256"`
	Projection      struct {
		Strength     float64 `json:"strength"`
		Layers       int     `json:"layers"`
		Writers      int     `json:"writers"`
		Hidden       int     `json:"hidden"`
		Prefill      bool    `json:"prefill"`
		Decode       bool    `json:"decode"`
		MTPProjected bool    `json:"mtp_projected"`
	} `json:"projection"`
}

func (p qwenEXL3Profile) matches(c Component) bool {
	// Only the original image predates the profile field.
	want := c.qwenEXL3Variant()
	if p.Variant == "" {
		return want == "abliterated"
	}
	if p.Variant != want || p.NgramBits != 6 {
		return false
	}
	if want == "abliterated" {
		return p.MTPBits == 4 && p.DirectionSHA256 == "" && p.Projection.Strength == 0
	}
	x := p.Projection
	return ((want == qwenEXL3SC && p.MTPBits == 2.5) || (want == qwenEXL3SCMTP4 && p.MTPBits == 4)) &&
		p.MTPExperts == 512 && p.MTPSharedBits == 6 &&
		p.DirectionSHA256 == qwenEXL3VectorSHA && x.Strength == 1 && x.Layers == 48 &&
		x.Writers == 144 && x.Hidden == 2560 && x.Prefill && x.Decode && !x.MTPProjected
}

func (c Component) qwenEXL3Variant() string {
	if v := c.RuntimeOptions["MODEL_VARIANT"]; v != "" {
		return v
	}
	return "abliterated"
}

func qwenEXL3Assets(variant string) []modelAsset {
	snapshot := func(repo, rev string, files ...string) modelAsset {
		return modelAsset{Repo: repo, Revision: rev, HubCache: true,
			Path: "/hf/hub/models--" + strings.ReplaceAll(repo, "/", "--") + "/snapshots/" + rev, Files: files}
	}
	// A partial NG6/MTP download shares a Hub snapshot with the full HQ
	// model. Require all shards for HQ even when the index is not present.
	body := func(repo, rev string, count int, configSHA, indexSHA string) modelAsset {
		m := snapshot(repo, rev, "config.json", "generation_config.json",
			"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "merges.txt", "vocab.json",
			"preprocessor_config.json", "video_preprocessor_config.json", "model.safetensors.index.json",
			"quantization_config.json", "LICENSE")
		for i := 1; i <= count; i++ {
			m.Files = append(m.Files, fmt.Sprintf("model-%05d-of-%05d.safetensors", i, count))
		}
		m.SHA256 = map[string]string{"config.json": configSHA, "model.safetensors.index.json": indexSHA}
		return m
	}
	const donorConfigSHA = "df1419736c847cec0e8de3831386f06bd90f36edbf272b74933da2c6ecc56e83"
	if variant == "abliterated" {
		hq := body(qwenEXL3Base, qwenEXL3BaseRev, 7, donorConfigSHA,
			"9c518269c3d3bd0d5df78ef42ecfa390e58b8fdd467673fbcf3ee158c982cdc0")
		hq.Files = append(hq.Files, "ngram_embedding.safetensors")
		return []modelAsset{hq}
	}
	if variant != qwenEXL3SC && variant != qwenEXL3SCMTP4 {
		return nil
	}
	// Never fetch the 51.84 GB NG8 table, the donor's unrelated model
	// shards or a GGUF model alongside the vector.
	trunk := body(qwenEXL3Trunk, qwenEXL3TrunkRev, 6,
		"f305fd48ba82e42fc5a96cd2add2c00732951f516227959c2888a4e494f9cc30",
		"5ec9dfa0b97581738aa64ec745ee8d38ac0480b362bc65c00057fc52422d3f83")
	donor := snapshot(qwenEXL3Base, qwenEXL3BaseRev, "config.json", "ngram_embedding.safetensors")
	donor.SHA256 = map[string]string{"config.json": donorConfigSHA}
	if variant == qwenEXL3SCMTP4 {
		donor.Files = append(donor.Files, "model-00007-of-00007.safetensors")
	}
	vector := snapshot(qwenEXL3Vector, qwenEXL3VectorRev, qwenEXL3VectorName)
	vector.SHA256 = map[string]string{qwenEXL3VectorName: qwenEXL3VectorSHA}
	return []modelAsset{trunk, donor, vector}
}

func qwenEXL3Presentation(c Component) *ModelPresentation {
	info := &ModelPresentation{SelectedVariant: c.qwenEXL3Variant()}
	for _, option := range []ModelWeightOption{
		{ID: "abliterated", Label: "3.05bpw · Huihui", Format: "EXL3 HQ · H6 NG6 · MTP 4bit"},
		{ID: qwenEXL3SC, Label: "2.68bpw · Ablit 1.0 · MTP 2.5bit", Format: "EXL3 SC · H6 NG6 · TensorFold"},
		{ID: qwenEXL3SCMTP4, Label: "2.68bpw · Ablit 1.0 · MTP 4bit", Format: "EXL3 SC · H6 NG6 · TensorFold"},
	} {
		option.ModelID = c.Model
		for _, asset := range qwenEXL3Assets(option.ID) {
			option.Repositories = append(option.Repositories, asset.Repo)
		}
		info.Weights = append(info.Weights, option)
	}
	return info
}

// The existing pinned engine image is shared by both releases. Mount the
// embedded adapter for SC to support hosts with the original image cached.
func applyQwenEXL3Checkpoint(service map[string]any, component Component) error {
	variant := component.qwenEXL3Variant()
	if variant == "abliterated" {
		return nil
	}
	items := qwenEXL3Assets(variant)
	args, ok := service["command"].([]any)
	volumes, mounted := service["volumes"].([]any)
	env, hasEnv := service["environment"].(map[string]any)
	if !ok || !mounted || !hasEnv || env == nil || len(items) != 3 || len(args) == 0 || args[0] != items[1].Path {
		return fmt.Errorf("unsupported Qwen EXL3 profile or unexpected compose recipe")
	}
	args[0] = items[0].Path
	args = append(args, "--ng6-from", items[1].Path, "--projection", items[2].Path+"/"+qwenEXL3VectorName)
	adapters := []string{"launch.py", "qwen268.py", "projection.py", "compact_experts.py"}
	if variant == qwenEXL3SCMTP4 {
		args = append(args, "--mtp4")
	} else {
		// Qualify the paired prefill path only for the measured SC268 configuration.
		env["SPARKTALK_EXL3_TILE_ROWS"] = "32"
		adapters = append(adapters, "paired_experts.py", "paired_experts.cu", "hc_f16.py", "ngram_gather.py")
	}
	service["command"] = args
	for _, name := range adapters {
		volumes = append(volumes, "${SPARKTALK_BUILD_DIR}/"+name+":/opt/sparktalk-qwen-exl3/"+name+":ro")
	}
	service["volumes"] = volumes
	return nil
}

// Shared service metadata describes the default pack. On a resolved deployment
// reflect the selected pack, without modifying a user's custom name.
func (c Component) qwenEXL3Label(name string) string {
	if c.ComposeAsset != qwenEXL3Compose || (name != qwenEXL3StockName && name != qwenEXL3SCName) {
		return name
	}
	if c.qwenEXL3Variant() == "abliterated" {
		return qwenEXL3StockName
	}
	return qwenEXL3SCName
}

// Update only shipped names and descriptions, so switching back to the
// original pack also restores its labels. Preserve custom sets and labels.
func (b *Bundle) updateQwenEXL3Label(c Component) {
	if b.ID != "qwen38fn_exl3" || c.ComposeAsset != qwenEXL3Compose || c.ID != b.ID {
		return
	}
	b.Name = c.qwenEXL3Label(b.Name)
	const suffix = " · Q8 KV 1M·YaRN 4·MTP 1–5 · 이미지·ASR·TTS·Extra"
	const stockDescription = "TensorFold · EXL3 3bit HQ h6 ng6" + suffix
	const scDescription = "TensorFold · EXL3 2.68bpw H6 NG6 · Ablit 1.0" + suffix
	if b.Description == stockDescription || b.Description == scDescription {
		b.Description = stockDescription
		if c.qwenEXL3Variant() != "abliterated" {
			b.Description = scDescription
		}
	}
}
