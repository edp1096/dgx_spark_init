<script>
  import { onMount } from 'svelte';
  import { copyText } from '../../lib/clipboard.js';
  import { requestYtdlp } from '../../lib/media-runtime.js';

  let state = null, busy = false, error = '';
  let storage = null, storageError = '', copyStatus = '';
  let generation = 0;
  const size = bytes => (bytes / 1048576).toFixed(1) + ' MiB';

  async function refreshStorage() {
    const id = ++generation;
    try {
      const response = await fetch('/api/media/yt-dlp/storage', { cache: 'no-store' });
      if (!response.ok) throw Error();
      const data = await response.json();
      if (id === generation) {
        storage = data;
        storageError = '';
      }
    } catch {
      if (id === generation) storageError = '저장 경로 정보를 불러오지 못했습니다.';
    }
  }
  onMount(() => { refreshStorage(); });

  async function copyPath() {
    try {
      await copyText(storage.directory);
      copyStatus = '경로를 복사했습니다.';
    } catch {
      copyStatus = '경로를 직접 선택해 복사하세요.';
    }
  }

  async function request(action = '') {
    busy = true;
    error = '';
    try {
      state = await requestYtdlp(action);
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
      refreshStorage();
    }
  }
</script>
<div class="runtime">
  <strong>yt-dlp 다운로드 엔진</strong>
  {#if storageError}
    <p role="alert">{storageError}</p>
  {:else if storage?.directory}
    <p>실행 파일 저장 폴더 · {storage.local ? 'Talk 서버' : storage.host}</p>
    <div class="path">
      <code>{storage.directory}</code>
      <button type="button" onclick={copyPath}>경로 복사</button>
    </div>
    {#if copyStatus}<small role="status">{copyStatus}</small>{/if}
    {#if storage.unavailable}
      <p>일부 실행 파일의 크기를 확인할 수 없습니다.</p>
    {:else if storage.sizes}
      {@const current = storage.sizes['yt-dlp']}
      {@const previous = storage.sizes['yt-dlp.previous']}
      <p>yt-dlp {current == null ? '없음 (이미지 내장 버전 사용)' : size(current)}
        · yt-dlp.previous {previous == null ? '없음' : size(previous)}
        · 합계 {size((current ?? 0) + (previous ?? 0))}</p>
    {:else}
      <p>원격 호스트에서 파일 크기를 확인할 수 있습니다.</p>
    {/if}
    <small>업데이트 파일과 복원본 1개를 보관합니다. 내려받은 영상은 이 폴더에 저장하지 않습니다.</small>
  {:else if storage}
    <p>저장 경로는 미디어 서비스를 실행하는 호스트에서 확인하세요.</p>
  {/if}
  <p>{state ? `현재 버전 ${state.current}` : '업데이트 확인을 누르면 현재 버전과 최신 버전을 비교합니다.'}{state?.latest ? ` · 최신 버전 ${state.latest}` : ''}</p>
  <div class="actions">
    <button type="button" disabled={busy} onclick={() => request()}>버전 확인</button>
    <button type="button" disabled={busy} onclick={() => request('check')}>업데이트 확인</button>
    <button type="button" disabled={busy || !state?.update_available} onclick={() => request('update')}>최신 버전 설치</button>
    <button type="button" disabled={busy || !state?.can_rollback} onclick={() => request('rollback')}>이전 버전 복원</button>
  </div>
  {#if busy}<p role="status">처리 중…</p>
  {:else if error}<p role="alert">{error}</p>
  {:else if state?.latest && !state.update_available}<p role="status">최신 버전을 사용 중입니다.</p>{/if}
  <small>새 버전이 있으면 설치 버튼이 활성화됩니다. 설치 전에 공식 배포 파일의 SHA256과 실행 버전을 검증합니다.</small>
</div>
<style>
  .runtime{margin:14px 0;padding:12px;border:1px solid #80808040;border-radius:8px;min-width:0}
  .actions,.path{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
  code{overflow-wrap:anywhere;user-select:all;font-size:13px}
  p{font-size:13px;overflow-wrap:anywhere}
  small{display:block;margin-top:10px;opacity:.8}
</style>
