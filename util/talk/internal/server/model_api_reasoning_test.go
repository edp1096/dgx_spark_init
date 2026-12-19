package server

import (
	"encoding/json"
	"sparktalk/internal/config"
	"testing"
)

func TestAPIReasoning(t *testing.T) {
	for _, tc := range []struct{ family, path, def, in, want string }{
		{"gemma4", "chat/completions", "none", `{}`, `{"chat_template_kwargs":{"enable_thinking":false}}`},
		{"gemma4", "chat/completions", "runtime", `{}`, `{}`},
		{"gemma4", "chat/completions", "none", `{"reasoning_effort":"high","chat_template_kwargs":{"foo":9007199254740993}}`, `{"chat_template_kwargs":{"enable_thinking":true,"foo":9007199254740993},"custom_params":{"thinking_budget":512}}`},
		{"gemma4", "responses", "none", `{"reasoning":{"effort":"xhigh","summary":"auto"},"max_output_tokens":128}`, `{"chat_template_kwargs":{"enable_thinking":true},"custom_params":{"thinking_budget":64},"max_output_tokens":128,"reasoning":{"effort":"medium","summary":"auto"}}`},
		{"gemma4", "responses", "high", `{"reasoning":{"effort":"off","summary":"auto"}}`, `{"chat_template_kwargs":{"enable_thinking":false},"reasoning":{"effort":"none","summary":"auto"}}`},
		{"gemma4", "chat/completions", "none", `{"reasoning_effort":"on","custom_params":{"foo":9,"thinking_budget":768}}`, `{"chat_template_kwargs":{"enable_thinking":true},"custom_params":{"foo":9,"thinking_budget":768}}`},
		{"gemma4", "responses", "none", `{"reasoning":{"effort":"max","summary":"auto"},"chat_template_kwargs":{"enable_thinking":false}}`, `{"chat_template_kwargs":{"enable_thinking":false},"reasoning":{"summary":"auto"}}`},
		{"gemma4-vllm", "chat/completions", "minimal", `{}`, `{"chat_template_kwargs":{"enable_thinking":true},"thinking_token_budget":64}`},
		{"mistral5", "chat/completions", "none", `{"reasoning_effort":"medium"}`, `{"reasoning_effort":"high"}`},
		{"mistral5", "responses", "none", `{"reasoning":{"effort":"xhigh"}}`, `{"reasoning":{"effort":"max"}}`},
		{"deepseek-v4", "chat/completions", "none", `{"reasoning_effort":"max"}`, `{"chat_template_kwargs":{"reasoning_effort":"max","thinking":true}}`},
		{"deepseek-v4", "chat/completions", "none", `{}`, `{"chat_template_kwargs":{"thinking":false}}`},
		{"qwen3.8-tensorfold", "chat/completions", "high", `{}`, `{"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"xhigh"}}`},
		{"qwen3.8", "chat/completions", "none", `{"reasoning_effort":"minimal"}`, `{"reasoning_effort":"low"}`},
		{"glm5.3", "chat/completions", "none", `{"reasoning_effort":"low"}`, `{"chat_template_kwargs":{"clear_thinking":true,"enable_thinking":true},"reasoning_effort":"low"}`},
		{"generic", "chat/completions", "none", `{"reasoning_effort":0.75}`, `{"reasoning_effort":0.75}`},
		{"gemma4", "completions", "high", `{}`, `{}`},
		{"gemma4", "chat/completions", "none", `{"reasoning_effort":"bad"}`, ""},
		{"gemma4", "responses", "none", `{"reasoning":{"effort":true}}`, ""},
	} {
		var f apiFields
		if err := json.Unmarshal([]byte(tc.in), &f); err != nil {
			t.Fatal(err)
		}
		err := applyAPIReasoning("/v1/"+tc.path, config.ModelConfig{ModelType: tc.family, APIReasoningEffort: tc.def}, f)
		if tc.want == "" && err != nil {
			continue
		}
		got, _ := json.Marshal(f)
		if err != nil || string(got) != tc.want {
			t.Errorf("%s %s %s: %s %v want %s", tc.family, tc.path, tc.in, got, err, tc.want)
		}
	}
}
