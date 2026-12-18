package orchestrator

import (
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestTensorFoldPreservesQualifiedMemoryFloor(t *testing.T) {
	cat, _ := LoadCatalog()
	b, _ := cat.Bundle("ds41")
	if cat.minimumBundleReserve(b, 1.5) != 4 || cat.minimumBundleReserve(b, 8) != 8 {
		t.Fatal("TensorFold reserve must preserve the 4 GiB floor and larger user reserves")
	}
	b, _ = cat.Bundle("flash-next-radixark")
	if cat.minimumBundleReserve(b, 1.5) != 1.5 {
		t.Fatal("another runtime's reserve changed")
	}
}

func TestTensorFoldStartupProgressUsesEngineStages(t *testing.T) {
	x := Component{Controller: "ds41-cluster", ProgressKind: "service"}
	logs := ""
	for _, stage := range []struct{ line, key string }{
		{"images: native", "container"},
		{"info: tp: rank 0 of 2 up (roce)", "weights"},
		{"info: dsv41 load: weights 95000 ms", "pool"},
		{"info: graph cache row graphs: captured", "calibration"},
		{"[tensorfold] serving DeepSeek-V4.1-Flash-TF at http://127.0.0.1:8010/v1", "api"},
	} {
		logs += stage.line + "\n"
		if p := inferProgress(x, logs); p.Key != stage.key || strings.Contains(p.Phase, "보조 서비스") {
			t.Fatalf("wrong TensorFold startup stage: %+v", p)
		}
	}
}

// Execute the embedded shell entrypoint with fake Docker. This catches profile
// sourcing that overwrites rank-local paths or accidentally shares variant caches.
func TestTensorFoldLaunchUsesWorkerCacheAndSeparateVariantState(t *testing.T) {
	recipe := t.TempDir()
	for _, name := range []string{"env.sample", "manage.sh", "runtime.sh", "models.sh", "launch.sh", "profile.env", "paths.sh"} {
		data, err := os.ReadFile(filepath.Join("recipe_sources", "ds41", name))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(recipe, name), data, 0700); err != nil {
			t.Fatal(err)
		}
	}
	cache := t.TempDir()
	root := filepath.Join(cache, "tensorfold", "deepseek-v41-flash-1214")
	for _, file := range []string{"models/yaqa-abliterated/weights.safetensors", "models/yaqa-abliterated/config.json", "models/yaqa-abliterated/model.safetensors.index.json", "models/yaqa-abliterated/ABLIT_META.json", "engram-1589ebaa-r1/engram-l1-r1of2.bin", "engram-1589ebaa-r1/engram-l14-r1of2.bin", "yaqa-assets/engram-token-map.bin", "yaqa-assets/aot/aot.json", "yaqa-assets/sigs.json", "models/yaqa-abliterated/tokenizer.json"} {
		path := filepath.Join(root, file)
		if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("fixture"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "models/yaqa-abliterated/model.safetensors.index.json"), []byte(`{"weight_map":{"x":"weights.safetensors"}}`), 0600); err != nil {
		t.Fatal(err)
	}
	rope := make([]byte, 12)
	copy(rope, "DSV41RP1")
	binary.LittleEndian.PutUint32(rope[8:], 1050624)
	if err := os.WriteFile(filepath.Join(root, "yaqa-assets/rope.bin"), rope, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(recipe, "rank-secret"), []byte("test"), 0600); err != nil {
		t.Fatal(err)
	}
	mock := t.TempDir()
	docker := "#!/bin/bash\nif [[ $1 == image ]]; then echo \"$DSV41_IMAGE_ID\"; exit; fi\nprintf '%s\\n' \"$@\"\necho \"PROFILE=$TF_DSV41_POOL_TOKENS/$TF_DSV41_LOOKUP/$TF_DSV41_KV_SPLIT\"\necho \"DEPTH=$TF_DSV41_DEPTH/$TF_DSV41_DRAFT_DEPTH\"\n"
	if err := os.WriteFile(filepath.Join(mock, "docker"), []byte(docker), 0700); err != nil {
		t.Fatal(err)
	}
	env := "DSV41_CACHE=" + shellQuote(root) + "\nMODEL_VARIANT=abliterated\nWORKER_HF_CACHE=" + shellQuote(cache) + "\nHF_CACHE=/missing-head-cache\nHEAD_RAIL_IP=10.200.0.1\nWORKER_NCCL_IF=enp1s0f1np1\nWORKER_NCCL_HCA=rocep1s0f1\n"
	if err := os.WriteFile(filepath.Join(recipe, ".env"), []byte(env), 0600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("bash", "manage.sh", "rank", "1")
	cmd.Dir = recipe
	cmd.Env = append(os.Environ(), "PATH="+mock+":"+os.Getenv("PATH"))
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("worker launch: %v %s", err, out)
	}
	for _, expected := range []string{filepath.Join(root, "models/yaqa-abliterated") + ":/model:ro", filepath.Join(root, "prepared/mia-yaqa-abliterated/rank1") + ":/prepared", filepath.Join(root, "state/mia-yaqa-abliterated/rank1/sessions") + ":/sessions", filepath.Join(root, "cache/mia-yaqa-abliterated/rank1") + ":/cache", "sparktalk-ds41-tf-r1", "TF_TP_RANK=1", "/opt/sparktalk/rank.py", "TF_DSV41_SESSION_SLOTS=1", "TF_DSV41_IMAGES=0", "PROFILE=2097152/1/0"} {
		if !strings.Contains(string(out), expected) {
			t.Fatalf("missing %q in %s", expected, out)
		}
	}
	if strings.Contains(string(out), "/missing-head-cache") || strings.Contains(string(out), "prepared/mia-yaqa-official") {
		t.Fatal("rank/variant cache isolation lost", string(out))
	}
	for _, value := range []string{"auto", "1", "2", "3", "4", "5"} {
		if err := os.WriteFile(filepath.Join(recipe, ".env"), []byte(env+"MTP_TOKENS="+value+"\n"), 0600); err != nil {
			t.Fatal(err)
		}
		cmd = exec.Command("bash", "manage.sh", "rank", "1")
		cmd.Dir = recipe
		cmd.Env = append(os.Environ(), "PATH="+mock+":"+os.Getenv("PATH"))
		output, err := cmd.CombinedOutput()
		want := "DEPTH=static/" + value
		if value == "auto" {
			want = "DEPTH=cost/5"
		}
		if err != nil || !strings.Contains(string(output), want) {
			t.Fatalf("MTP policy did not reach worker: %s: %v %s", value, err, output)
		}
	}
	if err := os.WriteFile(filepath.Join(recipe, ".env"), []byte(env+"DSV41_PENALTIES=1\n"), 0600); err != nil {
		t.Fatal(err)
	}
	patched := exec.Command("bash", "manage.sh", "rank", "1")
	patched.Dir, patched.Env = recipe, cmd.Env
	raw, err := patched.CombinedOutput()
	if err != nil || !strings.Contains(string(raw), "ghcr.io/edp1096/tsfold-dsv41f1214-exl3:") || !strings.Contains(string(raw), "DSV41_PENALTIES=1") {
		t.Fatalf("YAQA sampling image: %v %s", err, raw)
	}
	if err := os.Remove(filepath.Join(root, "engram-1589ebaa-r1/engram-l14-r1of2.bin")); err != nil {
		t.Fatal(err)
	}
	cmd = exec.Command("bash", "manage.sh", "rank", "1")
	cmd.Dir = recipe
	cmd.Env = append(os.Environ(), "PATH="+mock+":"+os.Getenv("PATH"))
	out, err = cmd.CombinedOutput()
	if err == nil || !strings.Contains(string(out), "prerequisite missing") || strings.Contains(string(out), "--gpus") {
		t.Fatalf("incomplete rank started: %v %s", err, out)
	}
}

func TestMicachiDS41Selection(t *testing.T) {
	c := Component{ID: "ds41", Controller: "ds41-cluster", RuntimeOptions: map[string]string{"DSV41_WEIGHTS": "micachi-50", "MODEL_VARIANT": "abliterated", "DSV41_RUNTIME": "mia-yaqa", "DSV41_VISION": "0", "DSV41_PENALTIES": "1"}}
	if err := validateRecipeOptions(c); err != nil {
		t.Fatal(err)
	}
	p := modelPresentation(c)
	if p.SelectedVariant != "abliterated" || !strings.Contains(p.Weights[1].Label, "Diablo 50%") || !strings.HasPrefix(p.Weights[0].Repositories[0], "micachi/") {
		t.Fatal(p)
	}
	c.RuntimeOptions["DSV41_WEIGHTS"] = "invalid"
	if validateRecipeOptions(c) == nil {
		t.Fatal("unexpected checkpoint accepted")
	}
}

func TestJoaosumpDS41Selection(t *testing.T) {
	c := Component{ID: "ds41", Controller: "ds41-cluster", RuntimeOptions: map[string]string{"DSV41_WEIGHTS": "joaosump-50", "MODEL_VARIANT": "abliterated", "DSV41_RUNTIME": "mia-yaqa", "DSV41_VISION": "1", "DSV41_PENALTIES": "1"}}
	if err := validateRecipeOptions(c); err != nil {
		t.Fatal(err)
	}
	p := modelPresentation(c)
	if p.SelectedVariant != "abliterated" || !strings.Contains(p.Weights[1].Label, "Diablo 50%") || !strings.Contains(p.Weights[1].Format, "2.25bpw") || !strings.HasPrefix(p.Weights[0].Repositories[0], "joaosump/") || !strings.HasPrefix(p.Weights[1].Repositories[1], "micachi/") {
		t.Fatal(p)
	}
}

func TestDS41UnifiedRankLauncher(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"env.sample", "launch.sh", "paths.sh", "profile.env"} {
		raw, err := os.ReadFile(filepath.Join("recipe_sources", "ds41", name))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "rank-secret"), []byte("fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	for name, script := range map[string]string{"docker": "#!/bin/sh\nprintf '%s\\n' \"$@\"\n", "od": "#!/bin/sh\necho 1100000\n"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(script), 0700); err != nil {
			t.Fatal(err)
		}
	}
	for _, rank := range []string{"0", "1"} {
		cmd := exec.Command("bash", "-c", "set -a;source env.sample;DSV41_VISION=1;bash launch.sh "+rank)
		cmd.Dir = dir
		cmd.Env = append(os.Environ(), "PATH="+dir+":"+os.Getenv("PATH"), "HF_CACHE="+dir, "DSV41_WEIGHTS=joaosump-50", "DSV41_PENALTIES=1", "HEAD_NCCL_IF=test", "WORKER_NCCL_IF=test", "HEAD_NCCL_HCA=test", "WORKER_NCCL_HCA=test", "HEAD_RAIL_IP=10.200.0.1", "API_PORT=8010", "SERVED_MODEL_NAME=ds41")
		raw, err := cmd.CombinedOutput()
		out := string(raw)
		if err != nil || strings.Count(out, "run\n") != 1 || strings.Contains(out, ":/vision") || !strings.Contains(out, "TF_TP_RANK="+rank) || !strings.Contains(out, "/opt/sparktalk/rank.py") || !strings.Contains(out, "TF_DSV41_IMAGES=native") || strings.Contains(out, "--port") != (rank == "0") {
			t.Fatalf("rank %s: %v %s", rank, err, out)
		}
	}
}
