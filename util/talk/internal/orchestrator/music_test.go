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

func TestMusicBundlePreparationIncludesNestedCheckpoints(t *testing.T) {
	items := componentModelAssets(Component{ComposeAsset: "compose.extra-music-ace.yaml"})
	if len(items) != 1 || items[0].Repo != "ACE-Music/ACE-Music-V1-Flash" || items[0].Path != "/hf/edp1096/music-studio/ace-music-v1-flash" {
		t.Fatal("music preparation must install the Flash bundle alone", items)
	}
	if len(items[0].Files) == 0 || len(items[0].Revision) != 40 {
		t.Fatal("music bundle needs an explicit file list and pinned revision")
	}
}

func TestMusicWorkerIdentityMismatchLeavesActiveServicesAlone(t *testing.T) {
	for _, body := range []string{
		`{"status":"ok","backend":"ace-music","model":"ace-music-v1-flash"}`,
		`{"status":"ok","backend":"ace-music","model":"ace-music-v1-flash","runtime":"different"}`,
		`{"status":"ok","backend":"ace","busy":false}`,
		`{"status":"ok","backend":"ace","busy":true}`,
		`{"status":"ok","backend":"ace-music","model":"different","queued":1}`,
		`{"status":"ok","backend":"different","model":"ace-music-v1-flash"}`,
		`{}`,
	} {
		c, dir := residentAuxiliaryController(t)
		x, _ := c.Catalog().Component("extra-music-ace")
		seedAuxiliary(t, dir, x.Container)
		c.client.Transport = auxiliaryTransport(func(r *http.Request) (*http.Response, error) {
			if r.Method != "GET" || r.URL.Path != "/health" {
				t.Fatalf("unexpected worker operation: %s %s", r.Method, r.URL.Path)
			}
			return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(body))}, nil
		})
		c.memoryProbe = func() SystemMemory { t.Fatal("worker mismatch triggered GPU admission"); return SystemMemory{} }
		ctx := context.Background()
		if c.httpHealthy(ctx, x) {
			t.Fatal("unverified music worker accepted", body)
		}
		if err := c.startAndWaitContext(ctx, x); !errors.Is(err, errMusicUpgrade) {
			t.Fatal("start attempted replacement", err)
		}
		if release, err := c.AcquireWorkload(ctx, "qwen38fn_exl3", x.ID, 1.5); !errors.Is(err, errMusicUpgrade) || release != nil {
			t.Fatal("unexpected admission", err)
		}
		if _, err := os.Stat(filepath.Join(dir, "actions")); !os.IsNotExist(err) || len(c.idleLeases) != 0 {
			t.Fatal("worker was changed or scheduled for cleanup")
		}
	}
}

func TestMusicStatusRejectsStaleSuccessWithoutGrace(t *testing.T) {
	c, x, _ := statusFixture(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"status":"ok","backend":"ace","busy":false}`)
	})
	x.ID, x.Controller, x.ComposeAsset, x.Model = "extra-music-ace", "compose", "compose.extra-music-ace.yaml", ACEMusicV1Flash
	ctx := context.Background()
	if status := c.observedStatus(ctx, x); status.Health != "failed" || !strings.Contains(status.Phase, "업데이트") || status.Error == "" {
		t.Fatal(status)
	}
	var h healthHistory
	now := time.Now()
	h.record(now, 0, nil)
	h.record(now, 0, errMusicUpgrade)
	if h.health(now, containerObservation{state: "running"}, time.Minute) != "failed" {
		t.Fatal("grace period masked stale worker")
	}
	h.record(now, 0, nil)
	if h.health(now, containerObservation{state: "running"}, time.Minute) != "online" {
		t.Fatal("valid worker still marked stale")
	}
	external, custom, other := x, x, x
	external.Controller, custom.Model, other.ID = "external", "custom", "another-service"
	for _, exempt := range []Component{external, custom, other} {
		if _, err := c.probeHealth(ctx, exempt); err != nil || !c.httpHealthy(ctx, exempt) {
			t.Fatal("unrelated service affected", exempt, err)
		}
	}
}

func TestMusicLeaseRestoresImageAndPreservesLLM(t *testing.T) {
	for _, suffix := range []string{"ace"} {
		t.Run(suffix, func(t *testing.T) {
			c, dir := residentAuxiliaryController(t)
			container := "sparktalk-music-" + suffix
			seedAuxiliary(t, dir, container)
			c.memoryProbe = func() SystemMemory {
				available := 12.0
				if _, err := os.Stat(filepath.Join(dir, "sparktalk-qwen-image21")); os.IsNotExist(err) {
					available = 90
				}
				return SystemMemory{AvailableGiB: available, FreeGiB: available}
			}
			release, err := c.AcquireWorkload(context.Background(), "qwen38fn_exl3", "extra-music-"+suffix, 1.5)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(filepath.Join(dir, "sparktalk-qwen-image21")); !os.IsNotExist(err) {
				t.Fatal("image was not displaced", err)
			}
			if err := release(); err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(filepath.Join(dir, container)); !os.IsNotExist(err) {
				t.Fatal("music process retained during image restoration", err)
			}
			for _, name := range []string{"sparktalk-qwen-image21", "sparktalk-qwen38fn_exl3"} {
				if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
					t.Fatal("required resident model missing", name, err)
				}
			}
		})
	}
}

func TestMusicCatalogAndAssetsExcludeRetiredBackend(t *testing.T) {
	catalog, err := LoadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := catalog.Component("extra-music-heart"); ok {
		t.Fatal("retired music still selectable")
	}
	if _, err := assets.ReadFile("assets/compose.extra-music-heart.yaml"); err == nil {
		t.Fatal("retired compose still packaged")
	}
	music, ok := catalog.Component("extra-music-ace")
	if !ok || music.Model != "ace-music-v1-flash" || music.Name != "Ace Music V1 Flash" || !isManagedMusic(music) {
		t.Fatal("missing Ace Music V1 Flash service", music)
	}
}
