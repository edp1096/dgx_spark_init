package orchestrator

import (
	"bytes"
	"context"
	"strconv"
	"strings"
	"time"
)

// Sample a single managed GB10 container in one SSH round trip. PID and cgroup
// membership must match that container. File-backed weights are reclaimable
// cache, already included in MemAvailable. Never count them a second time.
const remoteLLMProbe = `
set -eu
id=$(docker inspect -f '{{.Id}} {{.State.Pid}}' "$1")
pid=${id##* }
id=${id% *}
test "$pid" -gt 0
group=$(awk -F: '$1 == "0" {print $3}' "/proc/$pid/cgroup")
case "$group" in */docker-"$id".scope|*/"$id") ;; *) exit 1 ;; esac
members=$(docker top "$id" -eo pid)
gpu=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
printf '%s\n' "$members"
printf '%s\n' '--gpu--' "$gpu" '--stat--'
cat "/sys/fs/cgroup$group/memory.stat"
test "$(docker inspect -f '{{.Id}} {{.State.Pid}}' "$1")" = "$id $pid"
`

func measureRemoteLLM(ctx context.Context, host Host, container string) (gpu, cpu float64, measured bool) {
	if host.Address == "" || container == "" {
		return
	}
	probeCtx, cancel := context.WithTimeout(ctx, 6*time.Second)
	defer cancel()
	data, err := executeHost(probeCtx, host, nil, "sh", "-c", remoteLLMProbe, "sh", container)
	if err != nil {
		return
	}
	return parseRemoteLLMMemory(data)
}

func parseRemoteLLMMemory(data []byte) (gpu, cpu float64, measured bool) {
	top, tail, ok := bytes.Cut(data, []byte("\n--gpu--\n"))
	if !ok {
		return
	}
	raw, stat, ok := bytes.Cut(tail, []byte("\n--stat--\n"))
	if !ok || !bytes.HasPrefix(stat, []byte("anon ")) && !bytes.Contains(stat, []byte("\nanon ")) {
		return
	}
	pids := map[int]bool{}
	for _, word := range strings.Fields(string(top)) {
		if pid, err := strconv.Atoi(word); err == nil && pid > 0 {
			pids[pid] = true
		}
	}
	for _, line := range strings.Split(string(raw), "\n") {
		p, v, ok := strings.Cut(line, ",")
		pid, err := strconv.Atoi(strings.TrimSpace(p))
		if !ok || err != nil || !pids[pid] {
			continue
		}
		mib, err := strconv.ParseUint(strings.TrimSpace(v), 10, 32)
		if err != nil {
			return 0, 0, false
		}
		gpu += float64(mib) / 1024
	}
	cpu = hostResidentMemoryGiB(stat)
	return gpu, cpu, gpu > 0 && cpu > 0
}

// The replacement loop in runBundleStart stops a cluster's worker only when
// its head is running. A stranded rank must not earn any credit here.
func (c *Controller) replacingRemoteLLMs(ctx context.Context, bundle Bundle, hostID string) []string {
	cat := c.Catalog()
	keep := map[string]bool{}
	for _, id := range bundle.Components {
		component, _ := cat.ResolveComponent(bundle.ID, id)
		keep[component.DeploymentKey()] = true
		if component.isCluster() {
			keep[component.WorkerHost+"/"+component.WorkerContainer] = true
		}
	}
	var out []string
	for _, old := range cat.Deployments(bundle.ID) {
		if old.Role != "llm" || old.Controller == "external" || keep[old.DeploymentKey()] {
			continue
		}
		name := ""
		if old.Host == hostID {
			name = old.Container
		}
		if old.isCluster() && old.WorkerHost == hostID && c.componentRunning(ctx, old) {
			name = old.WorkerContainer
		}
		key := hostID + "/" + name
		if name != "" && !keep[key] {
			out = append(out, name)
			keep[key] = true
		}
	}
	return out
}
