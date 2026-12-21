<script>
  import {apiCommand, apiExamples, jobCommands} from '../../lib/external-api.js';
  export let baseURL;
  let index = 0;
  let direct = false;
  let notice = '';
  $: item = apiExamples[index];
  $: example = apiCommand(baseURL,item,!item.group && direct);
  async function copy(value, label) {
    try { await navigator.clipboard.writeText(value); }
    catch {
      const box=document.createElement('textarea');
      box.value=value; document.body.append(box); box.select();
      try { if (!document.execCommand('copy')) throw Error(); }
      catch { notice='코드 영역을 선택해 직접 복사하세요.'; return; }
      finally { box.remove(); }
    }
    notice=label+' 명령을 복사했습니다.';
  }
</script>
<details class="api-guide">
  <summary>API 사용법 · 호출 예시</summary>
  <p>대화방 없이 호출할 수 있습니다. 예시를 복사해 터미널에서 실행하세요. 서버에 접속할 수 있는 사람은 키 없이 작업을 요청할 수 있습니다.</p>
  <label>기능 선택
    <select bind:value={index} onchange={() => notice=''}>
      {#each ['OpenAI 호환','SparkTalk 확장'] as group}
        <optgroup label={group}>
          {#each apiExamples as option,i}
            {#if (option.group || 'SparkTalk 확장') === group}<option value={i}>{option.name}</option>{/if}
          {/each}
        </optgroup>
      {/each}
    </select>
  </label>
  {#if !item.group}
    <label><input type="checkbox" bind:checked={direct} onchange={()=>notice=''} />완성 파일 바로 받기</label>
    {#if direct}
      <p>stream을 false로 지정하면 대기열에서 작업이 끝날 때까지 연결을 유지하고 파일을 한 번에 받습니다. 연결을 끊으면 취소를 요청합니다. 긴 작업은 클라이언트와 프록시의 시간 제한을 확인하세요.</p>
    {:else}
      <p>stream을 생략하면 작업 ID를 먼저 받고 나중에 파일을 다운로드합니다.</p>
    {/if}
  {/if}
  <div class="line"><code>POST /v1/{item.path}</code><button type="button" onclick={()=>copy(example,item.name)}>예시 복사</button></div>
  <p>{item.help}</p>
  <pre><code>{example}</code></pre>
  {#if !item.group && !direct}
    <strong>작업 관리</strong>
    <p>접수 응답의 id로 아래 JOB_ID를 바꾸세요. status가 completed이면 파일을 받을 수 있습니다. progress는 진행률이며 eta_seconds는 추정이 가능할 때만 표시됩니다.</p>
    <p>작업 ID를 비공개로 보관하세요. 결과는 완료 후 1시간 동안 유지되며 Talk 재시작 시 만료됩니다. 실패하거나 취소된 작업의 재시도는 새 ID로 처음부터 실행됩니다.</p>
    {#each jobCommands(baseURL,item.out) as action}
      <div class="line"><span>{action.name}</span><button type="button" onclick={()=>copy(action.command,action.name)}>복사</button></div>
      <pre><code>{action.command}</code></pre>
    {/each}
  {:else if item.group}
    <small>표시된 요청 형식을 지원합니다. OpenAI의 모든 모델과 선택 옵션을 지원하지는 않습니다.</small>
  {/if}
  <small role="status">{notice}</small>
</details>
<style>
  .api-guide{margin-top:12px;border-top:1px solid #8885;padding-top:12px;min-width:0}
  summary{font-weight:650;cursor:pointer}
  label,.line{display:flex;align-items:center;gap:8px;justify-content:space-between;flex-wrap:wrap;margin:12px 0 6px}
  select{flex:1;min-width:0;max-width:100%}
  p,small{line-height:1.55;font-size:.88rem;overflow-wrap:anywhere}
  pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:12px;background:#80808016;border-radius:8px;margin:6px 0 14px;font-size:.8rem;user-select:text}
  code{overflow-wrap:anywhere}
  button{font-size:.83rem}
</style>
