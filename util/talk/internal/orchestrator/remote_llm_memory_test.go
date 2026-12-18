package orchestrator

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRemoteMemoryCountsOnlyContainerGPUAndResidentHost(t *testing.T) {
	const sample = "PID\n123\n456\n--gpu--\n123, 94208\n456, 256\n789, 65536\n--stat--\nanon 4294967296\nshmem 536870912\nfile 107374182400\nkernel 268435456\nslab_reclaimable 134217728\n"
	gpu, cpu, ok := parseRemoteLLMMemory([]byte(sample))
	if !ok || gpu != 92.25 || cpu != 4.625 {
		t.Fatalf("gpu=%v cpu=%v measured=%v", gpu, cpu, ok)
	}
	for _, bad := range []string{"", "PID\n123", strings.Replace(sample, "94208", "N/A", 1), strings.Replace(sample, "anon", "cache", 1), strings.Replace(sample, "PID\n123\n456", "PID\n333", 1)} {
		if _, _, ok := parseRemoteLLMMemory([]byte(bad)); ok {
			t.Fatal("unavailable reading counted as releasable memory")
		}
	}
}

func TestReplacementOfRemoteLLMRecheckedAfterStop(t *testing.T) {
	dir := t.TempDir()
	script := `#!/bin/sh
case "$*" in
    *nvidia-smi*sparktalk-ds41-tf-r1*) printf 'PID\n100\n--gpu--\n100, 95232\n999, 10240\n--stat--\nanon 4294967296\nfile 8589934592\n';;
    *nvidia-smi*glm53-worker*) printf 'PID\n200\n--gpu--\n200, 98304\n--stat--\nanon 3221225472\n';;
    *meminfo*) printf 'MemTotal: 125829120 kB\nMemAvailable: 19922944 kB\nMemFree: 1048576 kB\n';;
    *inspect*glm53-worker*|*inspect*sparktalk-ds41-tf-r1*) exit 1;;
    *inspect*glm53-head*|*inspect*sparktalk-ds41-tf-r0*) test "$HEAD" = "up" && echo running;;
    *) exit 1;;
esac
`
	for _, name := range []string{"ssh", "docker"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(script), 0700); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", dir)
	c, err := NewController()
	if err != nil {
		t.Fatal(err)
	}
	cat := c.Catalog()
	ctx := context.Background()
	for _, target := range []string{"ds41", "glm53-worker-extra"} {
		t.Run(target, func(t *testing.T) {
			bundle, _ := cat.Bundle(target)
			bundle.Components = bundle.Components[:1]
			t.Setenv("HEAD", "up")
			if err := c.checkRemoteMemory(ctx, bundle, 4, true); err != nil {
				t.Fatal(err)
			}
			if err := c.checkRemoteMemory(ctx, bundle, 4, false); err == nil {
				t.Fatal("post-stop check relied on estimated release")
			}
			t.Setenv("HEAD", "down")
			if err := c.checkRemoteMemory(ctx, bundle, 4, true); err == nil {
				t.Fatal("stranded cluster rank, target or unrelated GPU credited")
			}
		})
	}
}
