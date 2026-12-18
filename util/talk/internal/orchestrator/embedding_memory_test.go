package orchestrator

import (
	"errors"
	"testing"
)

func TestEmbeddingWarmNG6CacheAdmission(t *testing.T) {
	cat, err := LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	x, ok := cat.ResolveComponent("qwen38fn_exl3", "extra-embedding")
	if !ok {
		t.Fatal("missing worker")
	}
	m := parseSystemMemory([]byte("MemTotal: 127533036 kB\nMemFree: 1258291 kB\nMemAvailable: 45088768 kB\nInactive(file): 20971520 kB\nDirty: 1024 kB\nWriteback: 1024 kB\n"))
	if m.cleanInactiveFileGiB != 20-2.0/1024 || m.AvailableGiB != 43 {
		t.Fatal(m)
	}
	for _, p := range []memoryPlan{embeddingLoadPlan(x), componentStartMemoryPlan(x, 0)} {
		if !p.RequiresCUDAStart || !p.embeddingOnly || p.NeededGiB != 4 {
			t.Fatal(p)
		}
		if err := validateMemoryHeadroom(m, p, 4); err != nil {
			t.Fatal(err)
		}
		noFile := m
		noFile.cleanInactiveFileGiB = 0
		var cold *cudaStartMemoryError
		if !errors.As(validateMemoryHeadroom(noFile, p, 4), &cold) {
			t.Fatal("counted unknown or anonymous pages")
		}
		tight := m
		tight.AvailableGiB = 7.75
		if validateMemoryHeadroom(tight, p, 4) == nil || validateMemoryHeadroom(tight, p, 1.5) == nil {
			t.Fatal("counted file pages twice or lost reserve")
		}
		if validateMemoryHeadroom(m, p, 40) == nil {
			t.Fatal("ignored a higher user reserve")
		}
		p.MinimumCUDAFreeGiB = 6
		if validateMemoryHeadroom(m, p, 4) == nil {
			t.Fatal("bypassed higher bootstrap requirement")
		}
	}
	other := Component{Role: "llm", MemoryGiB: 10}
	for _, seq := range [][]Component{{x, other}, {other, x}, {x, {Role: "tts"}}, {{Role: "asr"}, x}} {
		p := memoryPlan{NeededGiB: 10}
		for _, v := range seq {
			p.addCUDAStart(v)
		}
		if p.embeddingOnly || validateMemoryHeadroom(m, p, 4) == nil {
			t.Fatal("relaxed mixed CUDA plan", seq)
		}
	}
	custom := x
	custom.Model = "other"
	if validateMemoryHeadroom(m, embeddingLoadPlan(custom), 4) == nil {
		t.Fatal("unverified model bypassed headroom")
	}
}

func TestEmbeddingFileCacheCreditConservative(t *testing.T) {
	for _, input := range []string{
		"Inactive(file): 2048 kB\nDirty: 2048 kB\n",
		"Inactive(file): 2048 kB\nDirty: 1024 kB\nWriteback: 2048 kB\n",
		"Cached: 10485760 kB\nInactive(anon): 5242880 kB\n",
	} {
		m := parseSystemMemory([]byte("MemTotal: 10000000 kB\nMemAvailable: 7000000 kB\nMemFree: 1048576 kB\n" + input))
		if m.cleanInactiveFileGiB != 0 {
			t.Fatal(m)
		}
	}
	m := parseSystemMemory([]byte("MemTotal: 16777216 kB\nMemAvailable: 5242880 kB\nMemFree: 2097152 kB\nInactive(file): 10485760 kB"))
	if m.cleanInactiveFileGiB != 3 {
		t.Fatal("exceeded MemAvailable", m)
	}
}
