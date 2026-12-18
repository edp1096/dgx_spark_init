package config

import (
	"math"
	"path/filepath"
	"testing"
)

func TestDeepSeekPenaltiesRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sparktalk.yaml")
	cfg, _, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	want := DeepSeekPenalties{Mode: "off", Repetition: 1}
	if got := cfg.Model.DeepSeekPenalties; got != want {
		t.Fatalf("default = %+v", got)
	}
	cfg.Model.DeepSeekPenalties = DeepSeekPenalties{}
	cfg.Normalize()
	if got := cfg.Model.DeepSeekPenalties; got != want {
		t.Fatalf("older config = %+v", got)
	}
	want = DeepSeekPenalties{Mode: "retry", Repetition: 1.03, Frequency: 0.08}
	cfg.Model.DeepSeekPenalties = want
	if err := Save(path, cfg); err != nil {
		t.Fatal(err)
	}
	got, _, err := Load(path)
	if err != nil || got.Public().Model.DeepSeekPenalties != want {
		t.Fatalf("reload = %+v, %v", got.Model.DeepSeekPenalties, err)
	}
	for _, x := range []DeepSeekPenalties{
		{Mode: "wrong", Repetition: 1},
		{Mode: "always", Repetition: 0},
		{Mode: "retry", Repetition: -1},
		{Mode: "retry", Repetition: math.Inf(1)},
		{Mode: "retry", Repetition: math.NaN()},
		{Mode: "always", Repetition: math.SmallestNonzeroFloat64},
		{Mode: "always", Repetition: 1, Frequency: math.NaN()},
		{Mode: "always", Repetition: 1, Frequency: 2.01},
		{Mode: "off", Repetition: 1, Frequency: -2.01},
	} {
		cfg.Model.DeepSeekPenalties = x
		cfg.Normalize()
		if cfg.Validate() == nil {
			t.Errorf("accepted %+v", x)
		}
	}
}
