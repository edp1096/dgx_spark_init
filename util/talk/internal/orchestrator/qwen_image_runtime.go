package orchestrator

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"time"
)

const managedWorkloadIdleGrace = 2 * time.Minute

// MemAvailable can be ample while clean model/library pages leave too few
// immediate pages for a new GB10 CUDA context beside the resident QAD engine.
const managedAuxiliaryCUDAFreeGiB = 10.0

func managedColdCUDAFreeGiB(x Component) float64 {
	if x.ComposeAsset == "compose.extra-fish.yaml" {
		// Keep the GB10 bootstrap floor separate from the Fish serving budget.
		// Lower it only after measuring cold CUDA startup alongside a prefilled LLM.
		return 16
	}
	if isManagedTTS(x) {
		// GB10 with EXL3 1M + both DiTs + ASR + embedding resident: cudaSetDevice
		// failed at 1.8 GiB free, but full Q8 TTS loaded in 3.9 s at 5.6 GiB.
		// Keep a 6 GiB bootstrap allowance, separate from its 4 GiB serving budget.
		return 6
	}
	if x.ComposeAsset == "compose.extra-embedding.yaml" {
		return 4
	}
	return managedAuxiliaryCUDAFreeGiB
}

func isManagedTTS(x Component) bool {
	return x.ComposeAsset == "compose.extra-fish.yaml" || (x.ComposeAsset == "compose.qwen3-tts.yaml" && x.Model == "qwen3-tts-0.6b-q8")
}

func isManagedMusic(x Component) bool {
	return x.ComposeAsset == "compose.extra-music-ace.yaml"
}

func isManagedAudio(x Component) bool {
	return isManagedTTS(x) || isManagedMusic(x) || x.ComposeAsset == "compose.extra-sfx.yaml"
}

func isOnDemandAudio(x Component) bool {
	return x.ComposeAsset == "compose.extra-fish.yaml" || isManagedMusic(x) || x.ComposeAsset == "compose.extra-sfx.yaml"
}

func isQwenImage21(x Component) bool {
	return x.ComposeAsset == "compose.qwen-image21.yaml" || x.ComposeAsset == "compose.qwim-mmh3.yaml"
}

// Residency belongs to the selected set. An image deployment absent from the
// next set must release its weights even when that set has no image member.
func (c *Controller) unselectedManagedImage(b Bundle, x Component) bool {
	if !isQwenImage21(x) || x.Controller != "compose" || !c.local(x) {
		return false
	}
	for _, desired := range c.Catalog().BundleComponents(b.ID) {
		if desired.DeploymentKey() == x.DeploymentKey() {
			return false
		}
	}
	return true
}

func (c *Controller) stopUnselectedManagedImages(ctx context.Context, b Bundle) error {
	for _, x := range c.Catalog().Deployments(b.ID) {
		if !c.unselectedManagedImage(b, x) || !c.componentRunning(ctx, x) {
			continue
		}
		c.updateOperation(x.ID, progressInfo{Key: "replace:" + x.ID, Phase: x.Name + " 중지", Detail: "다음 세트에 포함되지 않은 이미지 모델의 메모리를 반환합니다."})
		if err := c.stopIdleWorkload(ctx, x); err != nil {
			return fmt.Errorf("%s 종료: %w", x.Name, err)
		}
	}
	return nil
}

type idleWorkloadState struct {
	Status    string   `json:"status"`
	Ready     *bool    `json:"ready"`
	Busy      *bool    `json:"busy"`
	Queued    int      `json:"queued"`
	Quiescing bool     `json:"quiescing"`
	IdleFor   *float64 `json:"idle_for_seconds"`
}

type idleWorkloadLease struct {
	component Component
	host      Host
	users     int
	lastUsed  time.Time
	timer     *time.Timer
	epoch     uint64
}

func (c *Controller) workloadIdleState(ctx context.Context, x Component) (idleWorkloadState, error) {
	ctx, cancel := context.WithTimeout(ctx, 2500*time.Millisecond)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(x.Endpoint, "/")+"/v1/runtime/memory", nil)
	if err != nil {
		return idleWorkloadState{}, err
	}
	response, err := c.client.Do(req)
	if err != nil {
		return idleWorkloadState{}, err
	}
	defer response.Body.Close()
	var state idleWorkloadState
	if response.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(response.Body, 4096)).Decode(&state) != nil || state.Status != "ok" || state.Busy == nil {
		return state, fmt.Errorf("%s 사용 상태를 확인할 수 없습니다", x.Name)
	}
	return state, nil
}

func (c *Controller) idleWorkloadAction(ctx context.Context, x Component, action string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(x.Endpoint, "/")+"/v1/runtime/"+action, nil)
	if err != nil {
		return err
	}
	response, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("%s %s HTTP %d", x.Name, action, response.StatusCode)
	}
	var state struct {
		Status string `json:"status"`
	}
	if json.NewDecoder(io.LimitReader(response.Body, 4096)).Decode(&state) != nil || state.Status != "ok" {
		return fmt.Errorf("%s %s 응답 확인 실패", x.Name, action)
	}
	return nil
}

// Quiesce atomically refuses new API jobs before Docker stops the process.
// Both active inference and requests queued behind it protect the process.
func (c *Controller) stopIdleWorkload(ctx context.Context, x Component, ownLease ...int) error {
	allowed := 0
	if len(ownLease) > 0 {
		allowed = ownLease[0]
	}
	c.idleMu.Lock()
	lease := c.idleLeases[x.DeploymentKey()]
	protected := lease != nil && lease.users > allowed
	c.idleMu.Unlock()
	if protected {
		if allowed > 0 {
			return nil
		} // The following image lease will recheck headroom.
		return fmt.Errorf("%s has queued Talk work", x.Name)
	}
	if !c.componentRunning(ctx, x) {
		return nil
	}
	if err := c.idleWorkloadAction(ctx, x, "quiesce"); err != nil {
		return err
	}
	if err := c.stopComponent(ctx, x); err != nil {
		_ = c.idleWorkloadAction(ctx, x, "resume")
		return err
	}
	state, err := c.inspectComponent(ctx, x)
	if err != nil || (state != "exited" && state != "dead") {
		return fmt.Errorf("%s 종료 확인 실패: %s %v", x.Name, state, err)
	}
	return nil
}

func (c *Controller) workloadActivity(x Component) func() {
	key := x.DeploymentKey()
	c.idleMu.Lock()
	if c.idleClosed {
		c.idleMu.Unlock()
		return func() {}
	}
	if c.idleLeases == nil {
		c.idleLeases = map[string]*idleWorkloadLease{}
	}
	lease := c.idleLeases[key]
	if lease == nil {
		lease = &idleWorkloadLease{component: x, host: c.host(x.Host)}
		c.idleLeases[key] = lease
	}
	lease.component = x
	lease.host = c.host(x.Host)
	lease.users++
	lease.epoch++
	if lease.timer != nil {
		lease.timer.Stop()
		lease.timer = nil
	}
	c.idleMu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			c.idleMu.Lock()
			defer c.idleMu.Unlock()
			lease.users--
			lease.lastUsed = time.Now()
			if lease.users == 0 && !c.idleClosed && !lease.component.KeepResident {
				c.scheduleWorkloadIdleLocked(key, lease, c.workloadGrace())
			}
		})
	}
}

func (c *Controller) workloadGrace() time.Duration {
	if c.idleDuration > 0 {
		return c.idleDuration
	}
	return managedWorkloadIdleGrace
}

func (c *Controller) scheduleWorkloadIdleLocked(key string, lease *idleWorkloadLease, delay time.Duration) {
	lease.epoch++
	epoch := lease.epoch
	lease.timer = time.AfterFunc(delay, func() { c.reapIdleWorkload(key, epoch) })
}

func (c *Controller) reapIdleWorkload(key string, epoch uint64) {
	c.idleMu.Lock()
	lease := c.idleLeases[key]
	if c.idleClosed || lease == nil || lease.component.KeepResident || lease.epoch != epoch || lease.users != 0 {
		c.idleMu.Unlock()
		return
	}
	x, host := lease.component, lease.host
	c.idleMu.Unlock()
	c.workloadOnce.Do(func() { c.workloadQueue = make(chan struct{}, 1) })
	select {
	case c.workloadQueue <- struct{}{}:
		defer func() { <-c.workloadQueue }()
	default:
		c.retryWorkloadIdle(key, epoch, 5*time.Second)
		return
	}
	c.idleMu.Lock()
	protected := c.idleClosed || lease.epoch != epoch || lease.users != 0
	c.idleMu.Unlock()
	if protected || !reflect.DeepEqual(c.host(x.Host), host) || !c.componentRunning(context.Background(), x) {
		return
	}
	ctx, cancel := context.WithTimeout(c.idleLifecycle, time.Minute)
	defer cancel()
	state, err := c.workloadIdleState(ctx, x)
	if err != nil || *state.Busy || state.Queued > 0 {
		c.retryWorkloadIdle(key, epoch, 5*time.Second)
		return
	}
	if state.IdleFor != nil && *state.IdleFor >= 0 && time.Duration(*state.IdleFor*float64(time.Second)) < c.workloadGrace() {
		c.retryWorkloadIdle(key, epoch, c.workloadGrace()-time.Duration(*state.IdleFor*float64(time.Second)))
		return
	}
	c.idleMu.Lock()
	protected = c.idleClosed || lease.epoch != epoch || lease.users != 0
	if !protected {
		lease.epoch++
	}
	c.idleMu.Unlock()
	if protected {
		return
	}
	epoch++
	if err := c.begin(Operation{Action: "idle-reclaim", ComponentID: x.ID, State: "running", Phase: x.Name + " 유휴 메모리 반환", StartedAt: time.Now()}); err != nil {
		c.retryWorkloadIdle(key, epoch, 5*time.Second)
		return
	}
	if err := c.stopIdleWorkload(ctx, x); err != nil {
		c.finishOperation("failed", err.Error())
		c.retryWorkloadIdle(key, epoch, 5*time.Second)
		return
	}
	c.finishOperation("complete", "")
}

func (c *Controller) retryWorkloadIdle(key string, epoch uint64, delay time.Duration) {
	c.idleMu.Lock()
	defer c.idleMu.Unlock()
	lease := c.idleLeases[key]
	if !c.idleClosed && lease != nil && lease.users == 0 && lease.epoch == epoch {
		c.scheduleWorkloadIdleLocked(key, lease, delay)
	}
}

// Close cancels only automatic background reclamation, not a user's operation.
func (c *Controller) Close() {
	c.idleMu.Lock()
	defer c.idleMu.Unlock()
	c.idleClosed = true
	for _, lease := range c.idleLeases {
		if lease.timer != nil {
			lease.timer.Stop()
		}
	}
	if c.idleCancel != nil {
		c.idleCancel()
	}
}

func (c *Controller) acquireManagedWorkload(ctx context.Context, b Bundle, x Component, reserve float64, requested ...float64) (func() error, error) {
	// Check an existing worker before any lease, eviction, or failure cleanup.
	if c.localFlashMusic(x) && c.componentRunning(ctx, x) {
		if _, err := c.probeHealth(ctx, x); err != nil {
			return nil, err
		}
	}
	requestedAt := time.Now()
	endActivity := c.workloadActivity(x) // Includes callers waiting for the lease.
	c.workloadOnce.Do(func() { c.workloadQueue = make(chan struct{}, 1) })
	select {
	case c.workloadQueue <- struct{}{}:
	case <-ctx.Done():
		endActivity()
		return nil, ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		<-c.workloadQueue
		endActivity()
		return nil, err
	}
	if err := c.begin(Operation{Action: "workload", requestedAt: requestedAt, BundleID: b.ID, ComponentID: x.ID, State: "running", Phase: x.Name + " 작업 준비", StartedAt: time.Now()}); err != nil {
		<-c.workloadQueue
		endActivity()
		return nil, err
	}
	var once sync.Once
	var failure, cleanupErr error
	var displaced []Component
	release := func() error {
		once.Do(func() {
			cleanupCtx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
			defer cancel()
			if failure == nil {
				failure = context.Cause(ctx)
			}
			memory := readSystemMemory()
			if c.memoryProbe != nil {
				memory = c.memoryProbe()
			}
			if !x.KeepResident && !errors.Is(failure, errMusicUpgrade) && c.componentRunning(cleanupCtx, x) && (len(displaced) > 0 || failure != nil || memory.AvailableGiB < normalizedMemoryReserve(reserve)) {
				cleanupErr = c.stopIdleWorkload(cleanupCtx, x, 1)
			}
			for _, image := range displaced {
				if cleanupErr == nil {
					cleanupErr = c.startAndWaitContext(cleanupCtx, image)
				}
			}
			if cleanupErr != nil {
				c.finishOperation("failed", cleanupErr.Error())
			} else if x.ComposeAsset == "compose.extra-fish.yaml" && errors.Is(failure, context.Canceled) {
				c.updateOperation(x.ID, progressInfo{Key: "workload:canceled", Phase: "쇼츠 음성 작업 취소·복구 완료"})
				c.finishOperation("complete", "")
			} else if failure != nil {
				c.finishOperation("failed", failure.Error())
			} else {
				c.finishOperation("complete", "")
			}
			<-c.workloadQueue
			endActivity()
		})
		return cleanupErr
	}
	fail := func(err error) (func() error, error) {
		failure = err
		if cleanup := release(); cleanup != nil {
			err = errors.Join(err, cleanup)
		}
		return nil, err
	}
	if x.ServiceRole() == "embedding" && !c.embeddingCoreRunning(ctx, b) {
		return fail(fmt.Errorf("의미 검색을 사용하려면 모델 세트를 먼저 시작하세요"))
	}
	if len(requested) > 0 && requested[0] > 0 {
		x.MemoryGiB = max(x.MemoryGiB, requested[0])
	}
	cacheReclaimed := false
	for {
		if err := ctx.Err(); err != nil {
			return fail(err)
		}
		running := c.componentRunning(ctx, x)
		remoteEmbedding := x.ServiceRole() == "embedding" && !c.local(x)
		if remoteEmbedding && !running {
			if err := c.checkEmbeddingMemory(ctx, x, normalizedMemoryReserve(reserve)); err != nil {
				return fail(err)
			}
			break
		}
		resident := 0.0
		if running {
			state, err := c.workloadIdleState(ctx, x)
			if err != nil {
				return fail(err)
			}
			if *state.Busy || state.Queued > 0 {
				c.updateOperation(x.ID, progressInfo{Key: "workload:wait-image", Phase: x.Name + " 기존 작업 완료 대기"})
				select {
				case <-ctx.Done():
					return fail(ctx.Err())
				case <-time.After(time.Second):
				}
				continue
			}
			// Remote resident memory is already charged on the worker. A
			// lazy load is checked on that host after readiness probing.
			if remoteEmbedding {
				break
			}
			gpu := gpuMemoryByPID(ctx)
			for _, pid := range containerPIDs(ctx, x.Container) {
				resident += gpu[pid]
			}
			resident += containerHostResidentMemoryGiB(ctx, x.Container)
		}
		memory := readSystemMemory()
		if c.memoryProbe != nil {
			memory = c.memoryProbe()
		}
		needed := workloadAdditionalMemory(x, resident)
		coldFree := managedColdCUDAFreeGiB(x)
		plan := memoryPlan{NeededGiB: needed, RequiresCUDAStart: !running, MinimumCUDAFreeGiB: coldFree}
		if !running && x.ComposeAsset == "compose.extra-embedding.yaml" {
			plan = embeddingLoadPlan(x)
			plan.NeededGiB = needed
		}
		err := validateMemoryHeadroom(memory, plan, normalizedMemoryReserve(reserve))
		if err == nil {
			break
		}
		reclaimed, reclaimErr := c.reclaimIdleAuxiliary(ctx, b, x.ID, true)
		if reclaimErr != nil {
			return fail(reclaimErr)
		}
		if reclaimed {
			continue
		}
		// Audio cold starts may only lack immediate pages after loading
		// weights. Reclaim closed file pages before displacing a resident image.
		if isOnDemandAudio(x) && !running && !cacheReclaimed && memory.AvailableGiB >= needed+normalizedMemoryReserve(reserve) {
			var cold *cudaStartMemoryError
			if errors.As(err, &cold) {
				cacheReclaimed = true
				if e := c.reclaimAuxiliaryFileCache(ctx, b); e != nil {
					return fail(e)
				}
				continue
			}
		}
		// Cold audio startup may temporarily displace an idle image
		// model. This applies only to this lease; KeepResident remains unchanged.
		if isOnDemandAudio(x) {
			didDisplace := false
			for _, image := range c.Catalog().BundleComponents(b.ID) {
				if isQwenImage21(image) && image.KeepResident && c.local(image) && c.componentRunning(ctx, image) {
					if e := c.stopIdleWorkload(ctx, image); e != nil {
						return fail(e)
					}
					displaced = append(displaced, image)
					didDisplace = true
				}
			}
			if didDisplace {
				continue
			}
		}
		if x.ID != "flux2" {
			if image, ok := c.Catalog().ResolveComponent(b.ID, "flux2"); ok && !image.KeepResident && isQwenImage21(image) && c.componentRunning(ctx, image) {
				if e := c.stopIdleWorkload(ctx, image); e == nil {
					continue
				}
			}
		}
		var cold *cudaStartMemoryError
		if !running && !cacheReclaimed && errors.As(err, &cold) {
			cacheReclaimed = true
			var cacheErr error
			if x.ComposeAsset == "compose.extra-embedding.yaml" {
				cacheErr = c.reclaimEmbeddingFileCache(ctx, x)
			} else {
				cacheErr = c.reclaimAuxiliaryFileCache(ctx, b)
			}
			if cacheErr != nil {
				return fail(cacheErr)
			}
			continue
		}
		return fail(fmt.Errorf("%s 작업 전 메모리 확인: %w", x.Name, err))
	}
	if err := c.startAndWaitContext(ctx, x); err != nil {
		return fail(err)
	}
	if x.ComposeAsset == "compose.extra-embedding.yaml" {
		state, err := c.workloadIdleState(ctx, x)
		if err != nil {
			return fail(err)
		}
		if state.Ready == nil {
			return fail(fmt.Errorf("embedding readiness was not reported"))
		}
		if !*state.Ready {
			// Preparation hashes the checkpoint and warms its file cache. Reclaim
			// those closed pages after preparation, before the first CUDA model load.
			if err := c.reclaimEmbeddingFileCache(ctx, x); err != nil {
				return fail(err)
			}
			if err := c.checkEmbeddingMemory(ctx, x, normalizedMemoryReserve(reserve)); err != nil {
				return fail(err)
			}
		}
	}
	c.updateOperation(x.ID, progressInfo{Key: "workload:execute", Phase: x.Name + " 처리 중", Detail: "연속 요청은 같은 프로세스를 이어서 사용합니다."})
	return release, nil
}

// Register already running native image services after a Talk restart. The API
// idle age protects direct calls that completed more recently than this timer.
func (c *Controller) AdoptIdleWorkloads(bundleID string) {
	b, ok := c.Catalog().Bundle(bundleID)
	if !ok {
		return
	}
	for _, id := range c.workloadBundle(b).Components {
		x, found := c.Catalog().ResolveSupport(bundleID, id)
		if found && (x.ComposeAsset == "compose.extra-embedding.yaml" || isQwenImage21(x) || (isManagedAudio(x) && c.local(x))) {
			c.workloadActivity(x)()
		}
	}
}
