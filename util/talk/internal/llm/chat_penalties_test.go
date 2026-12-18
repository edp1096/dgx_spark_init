package llm

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestChatPenaltyNegotiation(t *testing.T) {
	const id = "DeepSeek-V4.1-Flash-TF"
	var hits atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" || r.Method != http.MethodGet {
			t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
		}
		switch hits.Add(1) {
		case 1:
			fmt.Fprintf(w, `{"data":[{"id":"%s","capabilities":{"repetition_penalty":true}}]}`, id)
		case 2:
			fmt.Fprintf(w, `{"data":[{"id":"%s","capabilities":{"penalties":true}}]}`, id)
		case 3:
			fmt.Fprintf(w, `{"data":[{"id":"%s","capabilities":{"penalties":false,"repetition_penalty":true}}]}`, id)
		case 4:
			fmt.Fprintf(w, `{"data":[{"id":"%s","capabilities":"unexpected"}]}`, id)
		default:
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	}))
	defer server.Close()
	ctx := context.Background()
	c := New(server.URL, id, "", "deepseek-v4")
	if c.SupportsDeepSeekPenalties(ctx, "some-other-model", 1.02, 0) ||
		New(server.URL, id, "", "generic").SupportsDeepSeekPenalties(ctx, id, 1.02, 0) || hits.Load() != 0 {
		t.Fatal("probed a non-TensorFold model")
	}
	if !c.SupportsDeepSeekPenalties(ctx, "", 1.02, 0) || !c.SupportsDeepSeekPenalties(ctx, id, 1, 0.05) ||
		c.SupportsDeepSeekPenalties(ctx, id, 1.02, 0.05) || c.SupportsDeepSeekPenalties(ctx, id, 1.02, 0) ||
		c.SupportsDeepSeekPenalties(ctx, id, 1.02, 0) || hits.Load() != 5 {
		t.Fatal("incorrect runtime negotiation")
	}
	models, err := c.Models(ctx)
	if err == nil || models != nil {
		t.Errorf("model discovery lost HTTP errors")
	}
}

func TestChatPenaltiesKeepExplicitSampling(t *testing.T) {
	ctx := WithChatPenalties(context.Background(), 1.03, 0.04)
	p := SamplingParameters{TopP: 0.95, TopK: 64, RepetitionPenalty: 1, FrequencyPenalty: 0}
	body := map[string]any{}
	if err := applyRequestSamplingParameters(WithSamplingParameters(ctx, p), body); err != nil {
		t.Fatal(err)
	}
	if body["top_p"] != 0.95 || body["repetition_penalty"] != float64(1) || body["frequency_penalty"] != float64(0) {
		t.Fatal(body)
	}
	body = map[string]any{}
	if err := applyRequestSamplingParameters(WithChatPenalties(ctx, 1, 0.04), body); err != nil || len(body) != 1 || body["frequency_penalty"] != 0.04 {
		t.Fatal(err, body)
	}
	for _, values := range [][2]float64{{1, math.NaN()}, {1, 2.01}, {-1, 0}, {math.MaxFloat64, 0}, {math.SmallestNonzeroFloat64, 0}} {
		if applyRequestSamplingParameters(WithChatPenalties(ctx, values[0], values[1]), map[string]any{}) == nil {
			t.Error("invalid penalties", values)
		}
	}
}
