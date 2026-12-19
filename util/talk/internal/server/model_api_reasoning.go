package server

import (
	"encoding/json"
	"errors"
	"strings"

	"sparktalk/internal/config"
	"sparktalk/internal/llm"
)

type apiFields = map[string]json.RawMessage

func apiObject(fields apiFields, key string) (apiFields, error) {
	obj := apiFields{}
	if raw := fields[key]; raw != nil && string(raw) != "null" {
		if json.Unmarshal(raw, &obj) != nil || obj == nil {
			return nil, errors.New(key + " must be an object")
		}
	}
	return obj, nil
}

// Map the common levels before the chat adapter applies its legacy aliases.
func apiLevel(family, level string) string {
	switch family {
	case "deepseek-v4", "mistral5", "glm5.3":
		switch level {
		case "minimal", "low":
			return "low"
		case "medium", "high":
			return "high"
		case "xhigh", "max":
			return "max"
		}
	case "qwen3.8", "qwen3.8-vllm", "qwen3.8-tensorfold", "qwen3.8-gguf", "qwen38fn_exl3":
		switch level {
		case "minimal":
			return "low"
		case "high", "max":
			return "xhigh"
		}
	}
	return level
}

func apiGemmaBudget(fields apiFields, level string) int {
	budget := map[string]int{"minimal": 64, "low": 128, "medium": 256, "high": 512, "xhigh": 1024, "max": 2048}[level]
	// Never raise the caller's total output limit. Reserve at least half for the answer.
	for _, key := range []string{"max_tokens", "max_completion_tokens", "max_output_tokens"} {
		var limit int
		if json.Unmarshal(fields[key], &limit) == nil && limit > 0 {
			budget = min(budget, max(1, limit/2))
		}
	}
	return budget
}

func applyAPIReasoning(path string, cfg config.ModelConfig, fields apiFields) error {
	if path != "/v1/chat/completions" && path != "/v1/responses" {
		return nil
	}
	family := cfg.ModelType
	switch family {
	case "gemma4", "gemma4-vllm", "qwen3.5", "qwen3.8", "qwen3.8-vllm", "qwen3.8-tensorfold", "qwen3.8-gguf", "qwen38fn_exl3", "deepseek-v4", "glm5.3", "mistral5":
	default:
		return nil
	}
	responses := path == "/v1/responses"
	opts, err := apiObject(fields, "chat_template_kwargs")
	if err != nil {
		return err
	}
	reasoning, err := apiObject(fields, "reasoning")
	if err != nil {
		return err
	}
	// Do not combine explicit native mode controls with a contradictory default.
	if opts["thinking"] != nil || opts["enable_thinking"] != nil || opts["reasoning_effort"] != nil || fields["thinking"] != nil || fields["enable_thinking"] != nil || reasoning["enabled"] != nil || reasoning["enable"] != nil {
		delete(fields, "reasoning_effort")
		if reasoning["effort"] != nil {
			delete(reasoning, "effort")
			if len(reasoning) == 0 {
				delete(fields, "reasoning")
			} else {
				fields["reasoning"], _ = json.Marshal(reasoning)
			}
		}
		return nil
	}
	raw := fields["reasoning_effort"]
	if responses {
		raw = reasoning["effort"]
	}
	var level string
	if raw != nil && json.Unmarshal(raw, &level) != nil {
		return errors.New("reasoning effort must be a string")
	}
	level = strings.ToLower(strings.TrimSpace(level))
	if level == "" {
		if fields["reasoning_effort"] != nil && responses || !responses && reasoning["effort"] != nil || fields["thinking_token_budget"] != nil || fields["thinking_budget"] != nil || fields["reasoning_budget_tokens"] != nil {
			return nil
		}
		if custom, _ := apiObject(fields, "custom_params"); custom["thinking_budget"] != nil {
			return nil
		}
		level = cfg.APIReasoningEffort
		if level == "" || level == "runtime" {
			return nil
		}
	}
	switch level {
	case "none", "off":
		level = "none"
	case "on":
		level = "medium"
	case "minimal", "low", "medium", "high", "xhigh", "max":
	default:
		return errors.New("unsupported reasoning effort; use none, minimal, low, medium, high, xhigh or max")
	}
	level = apiLevel(family, level)
	native := llm.ReasoningOptions(family, level)
	if responses {
		// Keep Responses metadata (summary, etc.) and use the Responses envelope.
		wire := level
		if (family == "gemma4" || family == "gemma4-vllm" || family == "qwen3.5") && level != "none" {
			wire = "medium"
		}
		reasoning["effort"], _ = json.Marshal(wire)
		fields["reasoning"], _ = json.Marshal(reasoning)
	} else {
		delete(fields, "reasoning_effort")
		if v, ok := native["reasoning_effort"]; ok {
			fields["reasoning_effort"], _ = json.Marshal(v)
		}
	}
	if tmpl, ok := native["chat_template_kwargs"].(map[string]any); ok {
		for key, v := range tmpl {
			if _, set := opts[key]; !set {
				opts[key], _ = json.Marshal(v)
			}
		}
		fields["chat_template_kwargs"], _ = json.Marshal(opts)
	}
	if level != "none" && (family == "gemma4" || family == "gemma4-vllm") {
		budget := apiGemmaBudget(fields, level)
		if family == "gemma4-vllm" {
			if fields["thinking_token_budget"] == nil {
				fields["thinking_token_budget"], _ = json.Marshal(budget)
			}
		} else {
			custom, err := apiObject(fields, "custom_params")
			if err != nil {
				return err
			}
			if custom["thinking_budget"] == nil {
				custom["thinking_budget"], _ = json.Marshal(budget)
			}
			fields["custom_params"], _ = json.Marshal(custom)
		}
	}
	return nil
}
