package orchestrator

import (
	"bytes"
	"os"
	"testing"
)

func TestPackageManifestsExcludeArchivedSources(t *testing.T) {
	for _, path := range []string{"recipe_sources/packages.json", "runtime_sources.json"} {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(data, []byte("zzz_not_use")) {
			t.Errorf("%s references archived sources", path)
		}
	}
}
