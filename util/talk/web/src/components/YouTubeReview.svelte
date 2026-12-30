<script>
  import {onDestroy} from 'svelte';
  import {youtube,youtubeSecure,youtubeTunnel} from '../api/youtube.js';
  export let messageSessionId;
  let dialog, item, session, account={}, job={}, form={}, error='', loading=false, timer, version=0, when='', edited=false;
  $: locked=!!job.Status && job.Status!=='completed' && job.Resumable;
  $: running=job.Status==='uploading';
  function stop(){clearTimeout(timer);version++;item=null}
  onDestroy(stop);
  async function review({detail}){
    if(!detail?.session || messageSessionId!==detail.session || dialog.open)return;
    stop();
    const v=version;
    ({session,item}=detail);
    error='';account={};job={};when='';edited=false;
    form={ID:item.id,Session:session,Title:item.name.replace(/\.[^.]+$/,''),Description:'',Tags:'',Privacy:'private',PublishAt:'',Kids:false,Synthetic:true};
    dialog.showModal();

    loading=true;
    try{
      const a=await youtube('status');
      if(v!==version)return;
      account=a;
      if(!account.connected)return;
      form.Channel=account.channel;
      await refresh(v);
      if(v===version&&!job.Status&&!error)await draft(v);
    }catch(e){if(v===version)error=e.message}
    finally{if(v===version)loading=false}
  }
  async function draft(v){
    loading=true;edited=false;
    try{
      const fields=await youtube('draft',{ID:item.id,Session:session});
      if(v===version&&!edited)form={...form,...fields};
    }catch(e){if(v===version)error=e.message}
    finally{if(v===version)loading=false}
  }
  async function refresh(v){
    try{
      const next=await youtube('progress',{ID:item.id,Session:session});
      if(v!==version)return;
      job=next;
      if(job.Status){
        form={...job.Input};
        if(form.PublishAt){
          const d=new Date(form.PublishAt);
          when=new Date(+d-d.getTimezoneOffset()*60000).toISOString().slice(0,16);
        }
      }
      if(job.Status==='uploading')timer=setTimeout(()=>refresh(v),1500);
    }catch(e){if(v===version)error=e.message}
  }
  async function send(){
    if(loading||running||!account.connected)return;
    const v=version;
    loading=true;error='';
    try{
      if(!locked)form.PublishAt=form.Privacy==='scheduled'?new Date(when).toISOString():'';
      await youtube('upload',{...form,Approve:true});
      if(v===version)await refresh(v);
    }catch(e){if(v===version)error=e.message}
    finally{if(v===version)loading=false}
  }
  async function cancel(){
    try{await youtube('cancel',{ID:item.id,Session:session})}
    catch(e){error=e.message}
  }
</script>

<svelte:window onyoutube-review={review}/>
<dialog bind:this={dialog} onclose={stop} aria-label="YouTube 업로드 검토">
  <header><strong>YouTube 업로드 검토</strong><button type="button" onclick={()=>dialog.close()}>닫기</button></header>
  {#if item}
    {#if !youtubeSecure && !account.connected && !account.other && !loading}
      <p>PC 터미널에서 실행한 뒤 <a href="http://localhost:8585/#youtube" target="_blank" rel="noreferrer">로컬 Talk</a>에서 채널 연결과 내부망 공유 설정을 확인하세요.</p>
      <code>{youtubeTunnel}</code>
    {:else if !account.connected}
      <p>{loading?'연결 확인 중':'설정 → 시스템 → 시작·연결 → YouTube 업로드에서 채널 연결과 내부망 공유 설정을 확인하세요.'}</p>
    {:else}
      <p>{account.name} · {item.name}</p>
      <!-- svelte-ignore a11y_media_has_caption -->
      <video src={item.url} controls preload="metadata"></video>
      {#if job.Status==='completed'}
        <a href={'https://www.youtube.com/watch?v='+encodeURIComponent(job.Video)} target="_blank" rel="noreferrer">업로드 완료 · YouTube에서 보기</a>
      {:else if running}
        <progress value={job.Sent} max={job.Size}></progress>
        <p>전송 중 · {Math.floor(100*job.Sent/job.Size)}% · 창을 닫아도 계속 전송합니다.</p>
        <button type="button" onclick={cancel}>전송 중지</button>
      {:else}
        <fieldset disabled={locked} oninput={()=>edited=true}>
          <label>제목<input maxlength="100" bind:value={form.Title}/></label>
          <label>설명<textarea rows="3" bind:value={form.Description}></textarea></label>
          <label>태그 (쉼표로 구분)<input bind:value={form.Tags}/></label>
          <label>공개 범위<select bind:value={form.Privacy}>
            <option value="private">비공개</option><option value="unlisted">일부 공개</option>
            <option value="public">공개</option><option value="scheduled">예약 공개</option>
          </select></label>
          {#if form.Privacy==='scheduled'}<label>공개 시간 ({Intl.DateTimeFormat().resolvedOptions().timeZone})<input type="datetime-local" bind:value={when}/></label>{/if}
          <label><input type="checkbox" bind:checked={form.Kids}/> 아동용 콘텐츠</label>
          <label><input type="checkbox" bind:checked={form.Synthetic}/> 변경되거나 합성된 콘텐츠</label>
        </fieldset>
        {#if job.Status==='paused'}<p>전송이 중지되었습니다.</p>{/if}
        <small>초안과 공개 범위를 확인하세요. 업로드 시 <a href="https://www.youtube.com/t/terms" target="_blank" rel="noreferrer">YouTube 서비스 약관</a>이 적용됩니다. 타인의 권리를 침해하는 콘텐츠를 올리지 마세요.</small>
        <button type="button" class="approve" disabled={loading||!form.Title?.trim()||(form.Privacy==='scheduled'&&!when)} onclick={send}>{loading?'준비 중…':locked?'승인하고 전송 재개':'승인하고 업로드'}</button>
      {/if}
      {#if job.Problem}<p role="alert">{job.Problem}</p>{/if}
    {/if}
    {#if error}<p role="alert">{error}</p>{/if}
  {/if}
</dialog>
<style>
 dialog{width:min(520px,94vw);max-height:90dvh;box-sizing:border-box;border:1px solid #64748b;border-radius:14px;background:#192131;color:#f1f5f9;padding:18px;overflow:auto;overflow-wrap:anywhere}
 dialog::backdrop{background:#000a}header{display:flex;align-items:center;justify-content:space-between}
 video,progress{display:block;width:100%;max-height:26vh;margin-bottom:12px}
 fieldset{padding:0;border:0;min-width:0}label{display:block;margin-bottom:10px}
 input:not([type=checkbox]),textarea,select{width:100%;box-sizing:border-box;padding:7px;display:block;background:#101827;color:inherit;border-radius:6px;border:1px solid #64748b}
 button{color:inherit;border-radius:6px;padding:8px 12px;background:#344155;border:0;cursor:pointer}
 .approve{background:#245ac6;display:block;margin:14px 0 0 auto}button:disabled{opacity:.55}a{color:#a9ceff}p[role=alert]{color:#ffb8ad}
</style>
