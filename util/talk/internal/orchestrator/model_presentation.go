package orchestrator

import (
	"fmt"
	"strings"
)

// Human names are independent of API IDs, repositories and runtime filenames.
// This registry also recognizes shipped names without overwriting user names.
type runtimeName struct {
	name     string
	previous []string
}

var runtimeNames = map[string]runtimeName{
	"qwen38fn_exl3":        {qwenEXL3StockName, []string{"Qwen 3.8 Flash-Next EXL3", "Qwen3.8 Flash-Next EXL3", "Huihui Qwen3.8 EXL3", "Huihui Qwen3.8 Native EXL3", "Qwen3.8 EXL3", "Qwen3.8 Native EXL3", "Flash-Next EXL3", "Flash-Next EXL3 세트"}},
	"flash-next":           {"Qwen 3.8 Flash-Next QAD", []string{"Flash-Next", "Flash-Next 세트", "Qwen3.8 Flash-Next", "Qwen3.8 Flash-Next QAD", "Huihui-RadixArk Qwen3.8 Flash-Next"}},
	"qwen38fn_exl3_q4":     {"Qwen 3.8 Flash-Next EXL3 4bit", nil},
	"flash-next-radixark":  {"Qwen 3.8 Flash-Next NVFP4", nil},
	"flash-next-fp4-local": {"Qwen 3.8 Flash-Next FP4-Local", nil},
	"glm53":                {"GLM 5.3 Flash FP4-Local TP2", []string{"GLM 5.3 Flash", "GLM 5.3 Flash NVFP4", "GLM 5.3 Flash FP4-Local"}},
	"glm53-worker-extra":   {"GLM 5.3 Flash FP4-Local TP2", []string{"GLM 5.3 Flash", "GLM 5.3 Flash NVFP4", "GLM 5.3 Flash FP4-Local"}},
	"ds41":                 {"DeepSeek V4.1 Flash 1214 YAQA · Mia TP2", []string{"DeepSeek V4.1 Flash 1214 EXL3 2.92bpw TP2", "DeepSeek V4.1 Flash 1017 EXL3 2bit TP2", "DeepSeek V4.1 Flash 1017 EXL3 2bit", "DeepSeek V4.1 Flash", "DeepSeek V4.1 Flash 1017 · TensorFold 2.8bit"}},
	"flux2":                {"Qwen Image 2.1", nil},
	"dreamlite":            {"DreamLite Mobile (시험)", nil},
	"nemotron-asr":         {"Nemotron 3.5 ASR", []string{"Nemotron ASR", "Nemotron ASR Q5_K"}},
	"qwen3-tts":            {"Qwen3-TTS 0.6B", []string{"Qwen3-TTS 0.6B Q8"}},
	"extra-music-ace":      {"ACE Music v1 Flash", []string{"ACE-Step 1.5", "ACE-Step 1.5 Turbo", "ACE-Step XL Base", "ace-turbo", "ace-xl"}},
	"extra-media":          {"Extra Media", nil}, "extra-ssh": {"Extra SSH", nil},
	"extra-digitizer": {"Unlimited OCR", []string{"Document Digitizer"}},
	"extra-collector": {"Extra Collector", nil}, "extra-documents": {"Extra Documents", nil},
}

func RuntimeDisplayName(id, name string) string {
	entry, ok := runtimeNames[id]
	if !ok {
		return name
	}
	if name == "" || name == entry.name {
		return entry.name
	}
	for _, previous := range entry.previous {
		if name == previous {
			return entry.name
		}
	}
	return name
}

type ModelWeightOption struct {
	ID           string   `json:"id"`
	Label        string   `json:"label"`
	Format       string   `json:"format"`
	ModelID      string   `json:"model_id,omitempty"`
	Repositories []string `json:"repositories,omitempty"`
}
type ModelPresentation struct {
	SelectedVariant string              `json:"selected_variant"`
	Weights         []ModelWeightOption `json:"weights"`
}

// Preparation and all UI weight controls consume the same supported choices.
// Fixed recipes expose their actual choice, never a fictitious original option.
func modelPresentation(c Component) *ModelPresentation {
	var weights []ModelWeightOption
	selected := "official"
	switch {
	case c.ComposeAsset == qwenEXL3Compose:
		return qwenEXL3Presentation(c)
	case c.ID == "flash-next-radixark":
		selected = "radixark"
		weights = []ModelWeightOption{{ID: selected, Label: "Abliterated", Format: "NVFP4", ModelID: QwenRadixArk, Repositories: []string{QwenRadixArk}}}
	case c.ComposeAsset == "compose.flash-next.yaml":
		selected = c.qwenQADVariant()
		weights = []ModelWeightOption{
			{ID: "official", Label: "원본", Format: "NVFP4 QAD", ModelID: QwenQADOfficial, Repositories: []string{QwenQADOfficial}},
			{ID: "abliterated", Label: "Abliterated", Format: "NVFP4", ModelID: QwenQADAbliterated, Repositories: []string{QwenQADAbliterated}},
			{ID: "huihui_lil", Label: "Abliterated · QAD", Format: "NVFP4 QAD", ModelID: QwenQADHuihuiLIL, Repositories: []string{QwenQADHuihuiLIL}},
		}
	case c.Controller == "glm53-fp4-cluster":
		selected = c.RuntimeOptions["MODEL_VARIANT"]
		if selected == "" {
			selected = "abliterated"
		}
		weights = []ModelWeightOption{
			{ID: "official", Label: "원본", Format: "FP4-Local", Repositories: []string{"nvidia/GLM-5.3-Flash-FP4-Local"}},
			{ID: "abliterated", Label: "Abliterated", Format: "FP4-Local", Repositories: []string{"edp1096/Huihui-GLM-5.3-Flash-abliterated-FP4-Local"}},
		}
	case c.Controller == "glm53-cluster":
		selected = c.RuntimeOptions["MODEL_VARIANT"]
		if selected == "" {
			selected = "official"
		}
		weights = []ModelWeightOption{{ID: "official", Label: "원본", Format: "NVFP4", Repositories: []string{"nvidia/GLM-5.3-Flash-NVFP4"}}, {ID: "abliterated", Label: "Abliterated", Format: "NVFP4", Repositories: []string{"edp1096/Huihui-GLM-5.3-Flash-abliterated-NVFP4"}}}
	case c.Controller == "ds41-cluster":
		selected = c.RuntimeOptions["MODEL_VARIANT"]
		if selected == "" {
			selected = "official"
		}
		format := "EXL3 2.86bpw · Mia TensorFold"
		if c.RuntimeOptions["DSV41_PENALTIES"] == "1" {
			format += " · 패널티 지원"
		}
		if c.RuntimeOptions["DSV41_WEIGHTS"] == "joaosump-50" {
			const base = "joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw"
			const mtp = "micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw"
			format = strings.Replace(format, "2.86bpw", "2.25bpw · micachi MTP", 1)
			weights = []ModelWeightOption{
				{ID: "official", Label: "joaosump · 1214", Format: format, ModelID: c.Model, Repositories: []string{base, mtp}},
				{ID: "abliterated", Label: "joaosump · Diablo 50% · L10–35", Format: format, ModelID: c.Model, Repositories: []string{base, mtp, "drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo"}},
			}
			break
		}
		if c.RuntimeOptions["DSV41_WEIGHTS"] == "micachi-50" {
			const base = "micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw"
			format = strings.Replace(format, "2.86bpw", "2.8bpw", 1)
			weights = []ModelWeightOption{
				{ID: "official", Label: "micachi · 1214", Format: format, ModelID: c.Model, Repositories: []string{base}},
				{ID: "abliterated", Label: "micachi · Diablo 50% · L10–35", Format: format, ModelID: c.Model, Repositories: []string{base, "drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo"}},
			}
			break
		}
		const repo = "74k1/DeepSeek-V4.1-Flash-1214-EXL3-YAQA"
		weights = []ModelWeightOption{
			{ID: "official", Label: "YAQA · 1214", Format: format, ModelID: c.Model, Repositories: []string{repo}},
			{ID: "abliterated", Label: "YAQA Ablit · L10–35", Format: format, ModelID: c.Model, Repositories: []string{repo, repo + "-ablit"}},
		}
	case c.Controller == "qwen38-cluster":
		selected = "abliterated"
		weights = []ModelWeightOption{{ID: selected, Label: "Abliterated", Format: "NVFP4", ModelID: c.Model, Repositories: []string{"edp1096/Huihui-RadixArk-Qwen3.8-Flash-Next-abliterated-NVFP4"}}}
	default:
		label, format := "원본", ""
		switch c.ComposeAsset {
		case "compose.qwen38fn_exl3_q4.yaml":
			selected, label, format = "abliterated", "Abliterated", "EXL3 4bit HQ h6 ng6 · VeloGB10"
		case "compose.qwen-fp4-local.yaml":
			selected, label, format = "abliterated", "Abliterated v2", "FP4-Local · TensorFold"
		case "compose.qwen-image21.yaml":
			label, format = "Uncensored", "NVFP4 · W4A8 · BF16 VAE"
		case "compose.nemotron-asr.yaml":
			format = "Q5_K · 화자 구분 Q8_0"
		case "compose.extra-digitizer.yaml":
			selected, label, format = "q8_0", "경량화", "Q8_0 본체 · F16 비전 · llama.cpp"
		case "compose.qwen3-tts.yaml":
			format = "Q8_0 본체 · Q8_0 오디오 codec"
		case "compose.extra-fish.yaml":
			label, format = "경량화", "INT4 · KoEn160"
		case "compose.extra-embedding.yaml":
			format = "BF16 · 텍스트 270M · 768차원"
		case "compose.dreamlite.yaml":
			format = ""
		case "compose.flux2.yaml":
			format = "NVFP4"
		default:
			return nil
		}
		option := ModelWeightOption{ID: selected, Label: label, Format: format, ModelID: c.Model}
		for _, asset := range componentModelAssets(c) {
			duplicate := false
			for _, repo := range option.Repositories {
				duplicate = duplicate || repo == asset.Repo
			}
			if !duplicate {
				option.Repositories = append(option.Repositories, asset.Repo)
			}
		}
		weights = []ModelWeightOption{option}
	}
	return &ModelPresentation{SelectedVariant: selected, Weights: weights}
}

func ValidateModelPreparationVariant(c Component, variant string) error {
	info := modelPresentation(c)
	if info == nil {
		return fmt.Errorf("%s: model preparation is not supported", c.Name)
	}
	for _, option := range info.Weights {
		if option.ID == variant {
			return nil
		}
	}
	return fmt.Errorf("%s: unsupported weight variant %q", c.Name, variant)
}
