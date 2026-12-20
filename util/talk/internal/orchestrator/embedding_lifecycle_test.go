package orchestrator

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestEmbeddingFailureKeepsOriginalCauseDuringCleanup(t *testing.T) {
	c, dir, _ := offlineAuxiliaryController(t)
	t.Cleanup(c.Close)
	x, _ := c.Catalog().ResolveComponent("flash-next-fp4-local", "extra-embedding")
	seedAuxiliary(t, dir, x.Container, "sparktalk-qwen38-fp4-local")
	ctx, cancel := context.WithCancelCause(context.Background())
	release, err := c.AcquireWorkload(ctx, "flash-next-fp4-local", x.ID, 1.5)
	if err != nil {
		t.Fatal(err)
	}
	cause := errors.New("embedding HTTP 400: invalid request size")
	cancel(cause)
	if err = release(); err != nil {
		t.Fatal(err)
	}
	if op := c.Operation(); op.State != "failed" || op.Error != cause.Error() {
		t.Fatalf("actual worker error was masked during cleanup: %+v", op)
	}
	if _, err = os.Stat(filepath.Join(dir, "sparktalk-qwen38-fp4-local")); err != nil {
		t.Fatal("embedding cleanup stopped the LLM")
	}
}

func TestResidentEmbeddingUsesSharedQueueAndStopsOutsideItsSet(t *testing.T) {
	c, dir, _ := offlineAuxiliaryController(t)
	t.Cleanup(c.Close)
	x, ok := c.Catalog().ResolveComponent("qwen38fn_exl3", "extra-embedding")
	if !ok || !isCUDAComponent(x) || !x.KeepResident {
		t.Fatal("embedding GPU classification missing")
	}
	seedAuxiliary(t, dir, x.Container, "sparktalk-qwen38fn_exl3", "sparktalk-qwen3-tts", "sparktalk-nemotron-asr")
	c.idleDuration = time.Hour
	release, err := c.AcquireWorkload(context.Background(), "qwen38fn_exl3", x.ID, 1.5)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if _, err = c.AcquireWorkload(ctx, "qwen38fn_exl3", "extra-documents", 1.5); err == nil {
		t.Fatal("second workload bypassed shared lease")
	}
	c.memoryProbe = func() SystemMemory { return SystemMemory{AvailableGiB: 1, FreeGiB: 1} }
	if err = release(); err != nil {
		t.Fatal(err)
	}
	if _, err = os.Stat(filepath.Join(dir, x.Container)); err != nil {
		t.Fatal("resident embedding reclaimed")
	}
	qad, _ := c.Catalog().Bundle("flash-next")
	if _, err = c.AcquireWorkload(context.Background(), qad.ID, x.ID, 1.5); err == nil {
		t.Fatal("QAD admitted embedding")
	}
	if err = c.stopUnselectedEmbedding(context.Background(), qad); err != nil {
		t.Fatal(err)
	}
	if _, err = os.Stat(filepath.Join(dir, x.Container)); !os.IsNotExist(err) {
		t.Fatal("embedding survived switch outside its set")
	}
	for _, name := range []string{"sparktalk-qwen38fn_exl3", "sparktalk-qwen3-tts", "sparktalk-nemotron-asr"} {
		if _, err = os.Stat(filepath.Join(dir, name)); err != nil {
			t.Fatal("resident core stopped", name)
		}
	}
	if err = os.Remove(filepath.Join(dir, "sparktalk-qwen38fn_exl3")); err != nil {
		t.Fatal(err)
	}
	if _, err = c.AcquireWorkload(context.Background(), "qwen38fn_exl3", x.ID, 1.5); err == nil {
		t.Fatal("stopped model set restarted embedding")
	}
	if _, err = os.Stat(filepath.Join(dir, x.Container)); !os.IsNotExist(err) {
		t.Fatal("embedding restarted after set stop")
	}
}

func TestDeepSeekEmbeddingPlacementAndMemory(t *testing.T) {
	c, dir, _ := offlineAuxiliaryController(t)
	t.Cleanup(c.Close)
	ctx := context.Background()
	cat := c.Catalog()
	x, ok := cat.ResolveComponent("ds41", "extra-embedding")
	if !ok || c.local(x) || !x.KeepResident || !x.StartAfterLLM || x.Host != "worker" || x.BindAddress != cat.Hosts["worker"].Address {
		t.Fatalf("incorrect worker placement %+v", x)
	}
	if err := os.WriteFile(filepath.Join(dir, "ssh"), []byte(`#!/bin/sh
case "$*" in
 *meminfo*) printf 'MemTotal: 127533036 kB\nMemFree: 11534336 kB\nMemAvailable: 11534336 kB\n';;
 *State.Status*) if test -f "$AUX_TEST_ROOT/worker"; then echo running; else echo exited; fi;;
 *stop*) rm -f "$AUX_TEST_ROOT/worker";;
 *) exit 1;;
esac
`), 0700); err != nil {
		t.Fatal(err)
	}
	c.memoryProbe = func() SystemMemory { return SystemMemory{AvailableGiB: 1, FreeGiB: 1} }
	if err := c.checkEmbeddingMemory(ctx, x, 4); err != nil {
		t.Fatal(err)
	}
	if err := c.checkEmbeddingMemory(ctx, x, 6); err == nil {
		t.Fatal("worker reserve ignored")
	}
	b, _ := cat.Bundle("ds41")
	seedAuxiliary(t, dir, x.Container, "worker")
	if err := c.stopUnselectedEmbedding(ctx, b); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, x.Container)); !os.IsNotExist(err) {
		t.Fatal("local embedding survived DS41 switch")
	}
	if _, err := os.Stat(filepath.Join(dir, "worker")); err != nil {
		t.Fatal("worker stopped for DS41")
	}
	b, _ = cat.Bundle("qwen38fn_exl3")
	if err := c.stopUnselectedEmbedding(ctx, b); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "worker")); !os.IsNotExist(err) {
		t.Fatal("remote embedding survived Qwen switch")
	}
}

func TestRemoteEmbeddingRejectsWildcardBind(t *testing.T) {
	cat, err := LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	x, ok := cat.ResolveComponent("ds41", "extra-embedding")
	if !ok {
		t.Fatal("worker not selected")
	}
	for _, addr := range []string{"", "0.0.0.0", "::", "127.0.0.1"} {
		x.BindAddress = addr
		if validateDeployment(cat, x) == nil {
			t.Fatalf("accepted %q as worker embedding bind", addr)
		}
	}
}
