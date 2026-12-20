package orchestrator

import (
	"context"
	"fmt"
	"net"
	"slices"
	"sparktalk/internal/embedding"
	"time"
)

func (c *Controller) embeddingCoreRunning(ctx context.Context, b Bundle) bool {
	for _, id := range b.Components {
		x, ok := c.Catalog().ResolveComponent(b.ID, id)
		if ok && x.Role == "llm" {
			return c.componentRunning(ctx, x)
		}
	}
	return false
}

// Shared embedding weights belong only to sets that explicitly contain them.
func (c *Controller) stopUnselectedEmbedding(ctx context.Context, b Bundle) error {
	for _, x := range c.Catalog().Deployments(b.ID) {
		if x.ServiceRole() != "embedding" || x.Controller != "compose" {
			continue
		}
		if selected, member := c.Catalog().ResolveComponent(b.ID, x.ID); member && selected.DeploymentKey() == x.DeploymentKey() {
			continue
		}
		if err := c.stopIdleWorkload(ctx, x); err != nil {
			return fmt.Errorf("의미 검색 종료: %w", err)
		}
	}
	return nil
}

func embeddingLoadPlan(x Component) memoryPlan {
	plan := memoryPlan{NeededGiB: x.MemoryGiB, MinimumCUDAFreeGiB: managedColdCUDAFreeGiB(x)}
	plan.addCUDAStart(x)
	return plan
}

// HTTP health is available before the lazy CUDA model has been loaded. A
// resident set is ready only after an actual finite embedding is returned.
func (c *Controller) prepareResidentEmbedding(parent context.Context, x Component) error {
	ctx, cancel := context.WithTimeout(parent, 90*time.Second)
	defer cancel()
	state, err := c.workloadIdleState(ctx, x)
	if err != nil {
		return err
	}
	if state.Ready != nil && *state.Ready {
		return nil
	}
	if err := c.reclaimEmbeddingFileCache(ctx, x); err != nil {
		return err
	}
	if err := c.checkEmbeddingMemory(ctx, x, minimumCUDAImmediateFreeGiB); err != nil {
		return err
	}
	c.updateOperation(x.ID, progressInfo{Key: "embedding:load", Phase: "의미 검색 모델 GPU 적재"})
	_, err = embedding.Encode(ctx, x.Endpoint, "query", []embedding.Input{{Text: "의미 검색 준비 확인"}})
	return err
}

// MigrateEmbeddingPlacement upgrades the stock embedding service once. Other
// presets continue to inherit the local service. A user-specified placement,
// custom service or disabled membership remains authoritative.
func MigrateEmbeddingPlacement(cat *Catalog) {
	const id = "extra-embedding"
	var base, llm Component
	for i := range cat.Components {
		x := &cat.Components[i]
		switch x.ID {
		case id:
			if x.Controller != "compose" || x.ComposeAsset != "compose.extra-embedding.yaml" || x.Model != "google/embeddinggemma-2" {
				return
			}
			if x.MemoryGiB == 4 {
				x.MemoryGiB = 6
			}
			base = *x
		case "ds41":
			llm = *x
		}
	}
	if base.ID == "" || !base.AutoAddress || base.Host != "local" || base.BindAddress != "127.0.0.1" || base.Endpoint != "http://127.0.0.1:8701" || base.HealthURL != base.Endpoint+"/health" || base.Port != 8701 {
		return
	}
	for i := range cat.Bundles {
		b := &cat.Bundles[i]
		if b.ID != "ds41" || cat.SupportDisabled(b.ID, id) || !slices.Contains(b.Components, "ds41") {
			continue
		}
		core := b.Bindings["ds41"].Apply(llm)
		addr := cat.Hosts[core.WorkerHost].Address
		if core.Controller != "ds41-cluster" || !net.ParseIP(addr).IsGlobalUnicast() || core.WorkerHost == core.Host {
			continue
		}
		d := b.Bindings[id]
		if d.Host != nil || d.Endpoint != nil || d.HealthURL != nil || d.BindAddress != nil || d.Port != nil || d.Controller != nil || d.AutoAddress != nil || d.Model != nil || d.Container != nil {
			continue
		}
		if !slices.Contains(b.Components, id) {
			b.Components = append(b.Components, id)
		}
		if b.Bindings == nil {
			b.Bindings = map[string]Deployment{}
		}
		endpoint, health := mapURL(base.Endpoint, addr, base.Port), mapURL(base.HealthURL, addr, base.Port)
		d.Host, d.Endpoint, d.HealthURL, d.BindAddress = &core.WorkerHost, &endpoint, &health, &addr
		b.Bindings[id] = d
	}
}

func (c *Controller) checkEmbeddingMemory(ctx context.Context, x Component, reserve float64) error {
	plan := embeddingLoadPlan(x)
	if c.local(x) {
		return validateMemoryHeadroom(c.startupMemory(), plan, reserve)
	}
	memory, err := c.hostMemory(ctx, x.Host)
	if err != nil {
		return fmt.Errorf("호스트 %s 임베딩 메모리 확인: %w", x.Host, err)
	}
	return validateMemoryHeadroom(memory, plan, max(reserve, c.host(x.Host).MemoryReserveGiB))
}
