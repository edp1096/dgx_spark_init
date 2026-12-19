package orchestrator

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestMediaBinPrepare(t *testing.T) {
	script, err := assets.ReadFile("assets/support-services/scripts/prepare-media-bin.sh")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "Talk data", "extra", "media", "bin")
	fake := filepath.Join(dir, "docker")
	// The preparation script runs on the deployment host, including over SSH.
	// Stub the CLI to verify the migration mounts and emulate its output.
	err = os.WriteFile(fake, []byte(`#!/bin/sh
set -eu
case "$1" in
  volume) echo sparktalk_media_api_ytdlp-data ;;
  run)
    case "$*" in
      *"--user $(id -u):$(id -g)"*"sparktalk_media_api_ytdlp-data:/legacy:ro"*"$TEST_BIN:/dest"*) ;;
      *) exit 7 ;;
    esac
    echo binary > "$TEST_BIN/yt-dlp"
    ;;
  *) exit 8 ;;
esac
`), 0700)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	t.Setenv("TEST_BIN", bin)
	prepare := func() {
		t.Helper()
		if _, err := executeHost(context.Background(), Host{}, script, "sh", "-s", "--", bin, "test-image"); err != nil {
			t.Fatal(err)
		}
	}
	prepare()
	active := filepath.Join(bin, "yt-dlp")
	if err := os.Remove(active); err != nil {
		t.Fatal(err)
	}
	prepare()
	if _, err := os.Stat(active); !os.IsNotExist(err) {
		t.Fatal("old override restored after reset", err)
	}
	recipe, err := composeAsset("compose.extra-media.yaml")
	if err != nil {
		t.Fatal(err)
	}
	for _, item := range []string{"SPARKTALK_DATA_DIR", "/extra/media/bin", "target: /var/lib/sparktalk-extra/media/bin", "create_host_path: false"} {
		if !strings.Contains(string(recipe), item) {
			t.Errorf("media mount missing %q", item)
		}
	}
}
