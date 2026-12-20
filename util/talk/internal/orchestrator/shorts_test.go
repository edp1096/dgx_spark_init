package orchestrator

import (
	"context"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestShortsWorkerChecksFlashWithoutReplacingRunningContainer(t *testing.T) {
	for _, tc := range []struct {
		name  string
		code  int
		body  string
		stale bool
		ready bool
	}{
		{"pcm16-only", 200, `{"status":"ok","music_model":"ace-music-v1-flash"}`, true, false},
		{"previous", 200, `{"status":"ok","version":"0.6.0"}`, true, false},
		{"busy", 200, `{"status":"ok","music_model":"ace-xl","busy":true,"queued":1}`, true, false},
		{"malformed", 200, `{}`, true, false},
		{"starting", 503, `{}`, false, false},
		{"warming", 200, `{"status":"starting","music_model":"ace-music-v1-flash","music_pcm24":true}`, false, false},
		{"ready", 200, `{"status":"ok","music_model":"ace-music-v1-flash","music_pcm24":true}`, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, dir := residentAuxiliaryController(t)
			x, _ := c.Catalog().ResolveSupport("qwen38fn_exl3", "extra-shorts")
			seedAuxiliary(t, dir, x.Container)
			c.memoryProbe = func() SystemMemory { t.Fatal("attempted admission"); return SystemMemory{} }
			c.client.Transport = auxiliaryTransport(func(r *http.Request) (*http.Response, error) {
				if r.Method != http.MethodGet || r.URL.String() != x.HealthURL {
					t.Fatalf("unexpected worker operation: %s %s", r.Method, r.URL)
				}
				return &http.Response{StatusCode: tc.code, Body: io.NopCloser(strings.NewReader(tc.body))}, nil
			})
			ctx := context.Background()
			if c.httpHealthy(ctx, x) != tc.ready {
				t.Fatal("unexpected readiness")
			}
			for _, err := range []error{c.EnsureShortsWorker(ctx, "qwen38fn_exl3", 4), c.startAndWaitContext(ctx, x)} {
				if (err == nil) != tc.ready || errors.Is(err, errShortsUpgrade) != tc.stale {
					t.Fatal("unexpected worker check", err)
				}
			}
			if _, err := os.Stat(filepath.Join(dir, "actions")); !os.IsNotExist(err) || c.Operation().State != "" {
				t.Fatal("running worker was changed or scheduled for startup")
			}
		})
	}
}

func TestShortsWorkerStatusAndUpgradeScope(t *testing.T) {
	c, x, _ := statusFixture(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"status":"ok","model":"ace-music-v1-flash"}`)
	})
	x.ID, x.Controller, x.ComposeAsset = "extra-shorts", "compose", "compose.extra-shorts.yaml"
	ctx := context.Background()
	if status := c.observedStatus(ctx, x); status.Health != "failed" || !strings.Contains(status.Phase, "쇼츠 서비스 업데이트") || status.Error == "" {
		t.Fatal(status)
	}
	var h healthHistory
	now := time.Now()
	h.record(now, 0, nil)
	h.record(now, 0, errShortsUpgrade)
	if h.health(now, containerObservation{state: "running"}, time.Minute) != "failed" {
		t.Fatal("grace period masked stale worker")
	}
	h.record(now, 0, nil)
	if h.health(now, containerObservation{state: "running"}, time.Minute) != "online" {
		t.Fatal("current worker still marked stale")
	}
	c.catalog.Hosts["peer"] = Host{Address: "peer.test"}
	external, custom, other, remote, alternate := x, x, x, x, x
	external.Controller, custom.Model, other.ID, remote.Host, alternate.ComposeAsset = "external", "custom", "another-service", "peer", "custom.yaml"
	for _, exempt := range []Component{external, custom, other, remote, alternate} {
		if _, err := c.probeHealth(ctx, exempt); err != nil || !c.httpHealthy(ctx, exempt) {
			t.Fatal("unrelated service affected", exempt, err)
		}
	}
}

func TestFishLeaseRestoresDisplacedResidentImage(t *testing.T) {
	c, dir := residentAuxiliaryController(t)
	seedAuxiliary(t, dir, "sparktalk-fish-drama3")
	c.memoryProbe = func() SystemMemory {
		available := 20.
		if _, err := os.Stat(filepath.Join(dir, "sparktalk-qwen-image21")); os.IsNotExist(err) {
			available = 90
		}
		return SystemMemory{AvailableGiB: available, FreeGiB: available}
	}
	release, err := c.AcquireWorkload(context.Background(), "qwen38fn_exl3", "extra-fish", 1.5)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "sparktalk-qwen-image21")); !os.IsNotExist(err) {
		t.Fatal("image was not displaced", err)
	}
	if err = release(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "sparktalk-fish-drama3")); !os.IsNotExist(err) {
		t.Fatal("Fish retained over restored image", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "sparktalk-qwen-image21")); err != nil {
		t.Fatal("resident image not restored", err)
	}
	for _, name := range []string{"sparktalk-qwen38fn_exl3", "sparktalk-qwen3-tts"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Fatal("default model interrupted", name, err)
		}
	}
}

func TestFishDoesNotDisplaceBusyImage(t *testing.T) {
	c, dir := residentAuxiliaryController(t)
	seedAuxiliary(t, dir, "sparktalk-fish-drama3")
	c.memoryProbe = func() SystemMemory { return SystemMemory{AvailableGiB: 20, FreeGiB: 20} }
	base := c.client.Transport
	c.client.Transport = auxiliaryTransport(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host == "flux2.test" && strings.HasSuffix(r.URL.Path, "/quiesce") {
			return &http.Response{StatusCode: 409, Body: io.NopCloser(strings.NewReader(`{"busy":true}`))}, nil
		}
		return base.RoundTrip(r)
	})
	if release, err := c.AcquireWorkload(context.Background(), "qwen38fn_exl3", "extra-fish", 1.5); err == nil || release != nil {
		t.Fatal("busy image was displaced")
	}
	if _, err := os.Stat(filepath.Join(dir, "sparktalk-qwen-image21")); err != nil {
		t.Fatal("busy image stopped", err)
	}
}

func TestCanceledFishRestoresImageWithoutRuntimeErrorToast(t *testing.T) {
	c, dir := residentAuxiliaryController(t)
	seedAuxiliary(t, dir, "sparktalk-fish-drama3")
	c.memoryProbe = func() SystemMemory {
		available := 20.
		if _, err := os.Stat(filepath.Join(dir, "sparktalk-qwen-image21")); os.IsNotExist(err) {
			available = 90
		}
		return SystemMemory{AvailableGiB: available, FreeGiB: available}
	}
	ctx, cancel := context.WithCancel(context.Background())
	release, err := c.AcquireWorkload(ctx, "qwen38fn_exl3", "extra-fish", 1.5)
	if err != nil {
		cancel()
		t.Fatal(err)
	}
	cancel()
	if err = release(); err != nil {
		t.Fatal(err)
	}
	if c.Operation().State != "complete" {
		t.Fatalf("expected cancellation shown as failure: %+v", c.Operation())
	}
	if _, err := os.Stat(filepath.Join(dir, "sparktalk-qwen-image21")); err != nil {
		t.Fatal("image not restored after cancellation", err)
	}
}

func TestStoppedCoreDoesNotAutoStartShortsFromAStatusRead(t *testing.T) {
	c, dir := residentAuxiliaryController(t)
	if err := os.Remove(filepath.Join(dir, "sparktalk-qwen38fn_exl3")); err != nil {
		t.Fatal(err)
	}
	// This fixture has no running language-model container and no Shorts worker.
	c.client.Transport = auxiliaryTransport(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 503, Body: io.NopCloser(strings.NewReader(`{}`))}, nil
	})
	err := c.EnsureShortsWorker(context.Background(), "qwen38fn_exl3", 4)
	if err == nil || !strings.Contains(err.Error(), "세트가 중지") {
		t.Fatal(err)
	}
	if c.Operation().State == "running" {
		t.Fatal("stopped set started a background service")
	}
}
