package orchestrator

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func waitSupportOperation(t *testing.T, c *Controller) {
	t.Helper()
	for i := 0; i < 100; i++ {
		op := c.Operation()
		if op.State != "running" {
			if op.State != "complete" {
				t.Fatalf("operation: %+v", op)
			}
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("operation timed out")
}
func fakeSupportDocker(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	log := filepath.Join(dir, "calls")
	t.Setenv("MOCK_LOG", log)
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	body := `#!/bin/sh
printf '%s\n' "$*" >> "$MOCK_LOG"
case "$*" in
 "image inspect "*) exit 0;;
 *" config") cat;;
 *"State.Status}}|{{.State.Pid"*) printf 'running|123';;
 *inspect*) printf 'running';;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "docker"), []byte(body), 0700); err != nil {
		t.Fatal(err)
	}
	return log
}
func TestModelStopAlsoStopsManagedSharedServices(t *testing.T) {
	log := fakeSupportDocker(t)
	cat, _ := LoadCatalog()
	for i := range cat.Bundles {
		cat.Bundles[i].WorkloadSwap = false
	}
	c, _ := NewControllerWithCatalog(cat)
	if err := c.StopBundle("flash-next"); err != nil {
		t.Fatal(err)
	}
	waitSupportOperation(t, c)
	raw, _ := os.ReadFile(log)
	if !strings.Contains(string(raw), "sglang-qwen38-fn") {
		t.Fatal("model was not stopped")
	}
	for _, name := range []string{"sparktalk-extra-shorts", "sparktalk-extra-ssh", "sparktalk-fish-drama3", "sparktalk-music-ace"} {
		if !strings.Contains(string(raw), "stop -t 30 "+name) {
			t.Fatalf("shared service was not stopped: %s\n%s", name, raw)
		}
	}
}
func TestPreparingDocumentImageDoesNotRestartRunningService(t *testing.T) {
	log := fakeSupportDocker(t)
	c, _ := NewController()
	dir := t.TempDir()
	c.ConfigurePaths(dir, filepath.Join(dir, "models"))
	if err := c.ComponentAction("extra-documents", "prepare", "flash-next"); err != nil {
		t.Fatal(err)
	}
	waitSupportOperation(t, c)
	raw, _ := os.ReadFile(log)
	for _, action := range []string{"stop ", "rm ", " up -d"} {
		if strings.Contains(string(raw), action) {
			t.Fatalf("prepare mutated service: %s", raw)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "runtime/extra-documents/build/calc/go.mod")); err != nil {
		t.Fatal("Go build inputs missing", err)
	}
}
func TestSupportInventoryIncludesGlobalDocumentsAndSetBindings(t *testing.T) {
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(200) }))
	defer api.Close()
	cat, _ := LoadCatalog()
	for i := range cat.Bundles {
		cat.Bundles[i].WorkloadSwap = false
	}
	for i := range cat.Components {
		if cat.Components[i].IsSupport() {
			cat.Components[i].KeepResident = false
			cat.Components[i].Controller = "external"
			cat.Components[i].HealthURL = api.URL
		}
	}
	for i := range cat.Bundles {
		if cat.Bundles[i].ID == "glm53-worker-extra" {
			for _, id := range []string{"extra-media", "extra-collector", "extra-ssh"} {
				d := cat.Bundles[i].Bindings[id]
				d.Controller = pointer("external")
				d.HealthURL = pointer(api.URL)
				cat.Bundles[i].Bindings[id] = d
			}
		}
	}
	c, e := NewControllerWithCatalog(cat)
	if e != nil {
		t.Fatal(e)
	}
	rows := c.SupportSnapshot(context.Background(), "glm53-worker-extra")
	if len(rows) != len(cat.SupportComponents("glm53-worker-extra")) {
		t.Fatalf("support count=%d", len(rows))
	}
	for _, r := range rows {
		if r.Health != "online" {
			t.Fatalf("%+v", r)
		}
		if r.Key == "collector" && r.Host != "worker" {
			t.Fatal("worker binding lost")
		}
		if r.Key == "documents" && r.Host != "local" {
			t.Fatal("global document binding lost")
		}
	}
}

func TestSetStopIncludesExcludedWorkersOnceAndSkipsExternalServices(t *testing.T) {
	cat, _ := LoadCatalog()
	for i := range cat.Components {
		if cat.Components[i].ID == "extra-documents" {
			cat.Components[i].Controller = "external"
		}
	}
	var err error
	cat, err = ValidateCatalog(cat)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	targets := cat.StopBundleComponents("flash-next-fp4-local")
	for _, x := range targets {
		if x.Controller == "external" || x.ID == "extra-documents" {
			t.Fatal("external service targeted", x.ID)
		}
		if seen[x.DeploymentKey()] {
			t.Fatal("duplicate stop", x.DeploymentKey())
		}
		seen[x.DeploymentKey()] = true
	}
	for _, id := range []string{"extra-shorts", "extra-fish", "extra-music-ace", "extra-embedding"} {
		x, _ := cat.Component(id)
		if !seen[x.DeploymentKey()] {
			t.Fatal("missing stop", id)
		}
	}
	if targets[len(targets)-1].ID != "extra-shorts" {
		t.Fatal("shorts producer must stop first")
	}
}

func TestPublishedSupportImages(t *testing.T) {
	for _, id := range []string{"extra-embedding", "extra-documents", "extra-shorts", "extra-fish", "extra-music-ace"} {
		c := Component{ComposeAsset: "compose." + id + ".yaml"}
		spec, ok := c.SupportSpec()
		if !ok || !c.publishedSupportImage(spec.Image) || c.publishedSupportImage(spec.Image+"-other") || embeddedBuildAsset(c.ComposeAsset) == "" {
			t.Errorf("bad registry or fallback for %s", id)
		}
		data, err := composeAsset(c.ComposeAsset)
		if err != nil || !strings.Contains(string(data), "image: "+spec.Image+"\n") {
			t.Errorf("compose mismatch for %s: %v", id, err)
		}
	}
}
