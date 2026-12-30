<script>
  import Select from './Select.svelte';
  import { componentForDisplay, runtimeOperationLabel } from '../lib/runtime-state.js';
  import RuntimeComponent from './RuntimeComponent.svelte';
  export let runtime = null;
  export let busy = false;
  export let onAction = async () => {};
  export let onRefresh = async () => {};

  let targetBundle = '';
  let lastSelectedBundle = '';
  $: selectedBundle = runtime?.bundles?.find((bundle) => bundle.id === runtime.selected_bundle) || runtime?.bundles?.[0];
  $: if (selectedBundle?.id && selectedBundle.id !== lastSelectedBundle) {
    lastSelectedBundle = selectedBundle.id;
    targetBundle = selectedBundle.id;
  }
  $: selectedComponents = (runtime?.components || []).filter((component) => selectedBundle?.components?.includes(component.id));
  $: sharedModels = (runtime?.support_services || []).filter(isModel);
  $: panelComponents = [...selectedComponents, ...(runtime?.support_services || []).filter(component => !selectedComponents.some(selected => selected.id === component.id))].filter(component => !selectedBundle?.disabled_support?.includes(component.id)).map(component => componentForDisplay(component, runtime?.operation));
  $: displayedModels = panelComponents.filter(isModel);
  $: extraServices = panelComponents.filter(component => !isModel(component));
  $: residentServices = selectedComponents.filter(c => c.keep_resident).map(c => c.id === 'extra-embedding' ? '의미 검색' : ({ image: '이미지', asr: 'ASR', tts: 'TTS' }[c.role] || c.name));
  $: operationRunning = runtime?.operation?.state === 'running';
  $: selectedBundleOnline = selectedComponents.length > 0 && selectedComponents.every((component) => component.health === 'online' || isOnDemand(component));
  $: targetIsSelected = targetBundle === runtime?.selected_bundle;
  $: primaryLabel = operationRunning ? runtimeOperationLabel(runtime.operation) : !targetIsSelected ? '전환' : selectedBundleOnline ? '실행 중' : '시작';
  $: memoryPercent = runtime?.memory?.total_gib ? Math.min(100, Math.max(0, runtime.memory.used_gib / runtime.memory.total_gib * 100)) : 0;
  $: operationSteps = (runtime?.operation?.steps || []).slice(-7);
  $: operationETA = /^\d+(?::\d+){1,2}$/.test(runtime?.operation?.eta || '') ? runtime.operation.eta : '';

  function formatGiB(value) {
    return Number.isFinite(Number(value)) ? `${Number(value).toFixed(1)} GiB` : '—';
  }

  function isOnDemand(component) {
    if (!selectedComponents.some(model => model.role === 'llm' && ['online', 'starting'].includes(model.health))) return false;
    if (!component.keep_resident && sharedModels.some(model => model.id === component.id)) return true;
    return selectedBundle?.workload_swap && !component.keep_resident && ['nemotron-asr', 'qwen3-tts', 'extra-embedding', 'extra-media', 'extra-documents', 'extra-collector', 'extra-sfx'].includes(component.id);
  }

  function isModel(component) {
    return ['extra-music-ace', 'extra-sfx', 'extra-embedding'].includes(component.id) || ['llm', 'asr', 'tts', 'image', 'embedding', 'music', 'sfx'].includes(component.role);
  }

  function stateLabel(component) {
    if (component.busy === true) return '작업 중';
    if (component.core_ready === false) return '본체 미적재';
    if (component.health === 'online') return '실행 중';
    if (component.health === 'starting') return '기동 중';
    if (component.health === 'unresponsive') return component.phase || '연결 이상';
    if (component.health === 'failed') return '실패';
    if (isOnDemand(component) && ['exited', 'missing'].includes(component.status)) return '요청 시 실행';
    if (component.status === 'exited') return '중지됨';
    if (component.status === 'missing') return '컨테이너 없음';
    return '오프라인';
  }

  function formatElapsed(value) {
    if (!value) return '';
    const seconds = Math.max(0, Math.floor((Date.now() - new Date(value).getTime()) / 1000));
    if (seconds < 60) return `${seconds}초`;
    const minutes = Math.floor(seconds / 60);
    return `${minutes}분 ${seconds % 60}초`;
  }
</script>

<section class="runtime-panel" aria-label="DGX Spark 운영">
  <div class="runtime-heading">
    <div><strong>{selectedBundle?.name || 'AI 세트'}</strong><small>{selectedBundle?.description || '상태 확인 중'}</small></div>
    <button type="button" onclick={onRefresh} title="운영 상태 새로고침" aria-label="운영 상태 새로고침">↻</button>
  </div>

  {#if runtime?.memory}
    <div class="runtime-memory">
      <div><span>시스템 전체 통합메모리</span><b>{formatGiB(runtime.memory.used_gib)} / {formatGiB(runtime.memory.total_gib)}</b></div>
      <div class="runtime-memory-track"><i style={`width:${memoryPercent}%`}></i></div>
      <small>시스템 가용 {formatGiB(runtime.memory.available_gib)} · 즉시 여유 {formatGiB(runtime.memory.free_gib)}</small>
    </div>
  {/if}

  {#if operationRunning}
    <div class="runtime-operation">
      <div><strong>{runtime.operation.phase || '처리 중'}</strong><b>{Math.round((runtime.operation.progress || 0) * 100)}%</b></div>
      <div class="runtime-progress"><i style={`width:${Math.round((runtime.operation.progress || 0) * 100)}%`}></i></div>
      {#if runtime.operation.detail}<p>{runtime.operation.detail}</p>{/if}
      <small>{operationETA ? `예상 ${operationETA} 남음` : `경과 ${formatElapsed(runtime.operation.started_at)} · 로그를 계속 확인 중`}</small>
      {#if operationSteps.length > 1}
        <ol class="runtime-steps" aria-label="진행 단계">
          {#each operationSteps as step}
            <li class:current={step.state === 'current'} class:failed={step.state === 'failed'}>
              <i>{step.state === 'complete' ? '✓' : step.state === 'failed' ? '!' : ''}</i>
              <span><b>{step.phase}</b>{#if step.detail}<small>{step.detail}</small>{/if}</span>
            </li>
          {/each}
        </ol>
      {/if}
    </div>
  {:else if runtime?.operation?.state === 'failed'}
    <p class="runtime-error">{runtime.operation.error}</p>
  {/if}

  {#if selectedBundle?.disabled_support?.includes('extra-fish') && selectedBundle?.disabled_support?.includes('extra-music-ace')}
    <small class="runtime-workload-note">메모리 확보를 위해 Fish 음성·음악 생성 제외</small>
  {/if}
  <div class="runtime-components" role="group" aria-label="모델">
    {#each displayedModels as component (component.id)}
      <RuntimeComponent {component} state={stateLabel(component)} />
    {/each}
  </div>

  {#if extraServices.length}
    <section class="runtime-support" aria-label="Extra 서비스">
      <strong>Extra 서비스</strong>
      <div class="runtime-components">
        {#each extraServices as component (component.id)}
          <RuntimeComponent {component} state={stateLabel(component)} />
        {/each}
      </div>
    </section>
  {/if}

  {#if selectedBundle?.workload_swap}
    <small class="runtime-workload-note">{selectedComponents.some(component => ['image', 'asr', 'tts'].includes(component.role)) ? (residentServices.length ? `${residentServices.join('·')} 상주 · 같은 프로세스 재사용` : (selectedComponents.some(component => ['image', 'tts'].includes(component.role)) ? '부가 서비스 재사용 · 2분 유휴 또는 메모리 부족 시 회수' : 'ASR·Extra 요청 시 실행 · 대화 모델 상주 유지')) : 'Extra 요청 시 실행 · 대화 모델 상주 유지'}</small>
  {/if}
  <div class="runtime-switch">
    <Select bind:value={targetBundle} aria-label="전환할 AI 세트">
      {#each runtime?.bundles || [] as bundle}
        <option value={bundle.id}>{bundle.name}</option>
      {/each}
    </Select>
    <button type="button" class="primary" disabled={busy || operationRunning || !targetBundle || (targetIsSelected && selectedBundleOnline)} onclick={() => onAction('start', targetBundle)}>{primaryLabel}</button>
    <button type="button" disabled={busy || operationRunning || !runtime?.selected_bundle} onclick={() => onAction('stop', runtime.selected_bundle)}>모델 세트 중지</button>
  </div>
  {#each Object.entries(runtime?.hosts || {}) as [host, status]}
    <small class="runtime-docker" class:offline={!!status.error}>{host} · {status.error ? '연결 실패: ' + status.error : '가용 ' + formatGiB(status.memory.available_gib) + ' / 즉시 여유 ' + formatGiB(status.memory.free_gib)}</small>
  {/each}
  <small class="runtime-docker" class:offline={runtime?.docker !== 'online'}>Docker · {runtime?.docker === 'online' ? '정상' : '연결 오류'}</small>
</section>
