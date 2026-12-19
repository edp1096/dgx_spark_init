package llm

import "testing"

func TestNanoReasoningOptions(t *testing.T) {
	for input, want := range map[string]string{"off": "none", "none": "none", "low": "low", "high": "high", "max": "max", "medium": "none"} {
		payload := map[string]any{}
		applyReasoningOptions(payload, "mistral5", input)
		if len(payload) != 1 || payload["reasoning_effort"] != want {
			t.Errorf("%s returned %v", input, payload)
		}
	}
}
