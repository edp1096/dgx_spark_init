<script>
  import { requestYtdlp } from '../lib/media-runtime.js';

  export let notice;
  let busy = false;
  let error = '';
  let installed = '';

  async function install() {
    if (busy || installed) return;
    busy = true;
    error = '';
    try {
      const result = await requestYtdlp('update');
      installed = result.current;
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }
</script>

<div class="media-update" role="status">
  {#if installed}
    yt-dlp {installed} 적용 완료. 미디어 가져오기를 다시 요청하세요.
  {:else if notice.failed}
    미디어 다운로드가 거부됐고 yt-dlp 버전 확인에도 실패했습니다. 설정의 웹·미디어에서 다시 확인할 수 있습니다.
  {:else if notice.update_available}
    <span>다운로드가 거부됐습니다(403). yt-dlp {notice.current} → {notice.latest}</span>
    <button type="button" disabled={busy} onclick={install}>{busy ? '설치 중…' : 'yt-dlp 업데이트'}</button>
    {#if error}<span role="alert">{error}</span>{/if}
  {/if}
</div>

<style>
  .media-update { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin:8px 0; font-size:13px; overflow-wrap:anywhere; }
  button { padding:5px 10px; }
</style>
