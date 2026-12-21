<script>
  import { onMount } from 'svelte';
  import {youtube,youtubeLocal,youtubeRedirect,youtubeSecure,youtubeTunnel} from '../../api/youtube.js';
  let info={}, id='', secret='', notice='', busy=false, timer;
  async function refresh(){
    if(!youtubeSecure && location.hash.startsWith('#youtube-link=')){
      const Code=location.hash.slice('#youtube-link='.length);
      history.replaceState(null,'','/#youtube');
      try{await youtube('claim',{Code})}catch(e){notice=e.message;return}
    }
    try {
      info=await youtube('status');
      if(info.connected){ clearInterval(timer);notice=''; }
    } catch(e){notice=e.message}
  }
  const localOrigin='http://localhost:8585';
  let bridge, timeout, parentOrigin='';
  function resetBridge(){
    clearTimeout(timeout);
    bridge=null;
    busy=false;
  }
  function receive(event){
    if(!youtubeSecure && bridge && event.source===bridge && event.origin===localOrigin && event.data==='yt-ready'){
      bridge.postMessage({type:'yt-fill',id:id.trim(),secret:secret.trim()},localOrigin);
      secret='';
      resetBridge();
      notice='로컬 창에서 채널 연결을 누르세요.';
    } else if(parentOrigin && event.origin===parentOrigin && event.source===window.opener && event.data?.type==='yt-fill'){
      id=event.data.id;
      secret=event.data.secret;
      parentOrigin='';
      window.opener=null;
      notice='값을 확인한 뒤 채널 연결을 누르세요.';
    }
  }
  onMount(()=>{
    window.addEventListener('message',receive);
    if(location.origin===localOrigin && window.opener && location.hash==='#youtube-transfer'){
      history.replaceState(null,'','/#youtube');
      youtube('origin').then(({target})=>{
        if(target && window.opener){
          parentOrigin=target;
          window.opener.postMessage('yt-ready',target);
        }
      }).catch(e=>notice=e.message);
    }
    refresh();
    return ()=>{clearInterval(timer);resetBridge();window.removeEventListener('message',receive)};
  });
  async function pair(){
    try{const result=await youtube('pair');location.assign(result.url)}
    catch(e){notice=e.message}
  }
  async function unpair(){
    try{await youtube('unpair');await refresh()}catch(e){notice=e.message}
  }
  async function connect(){
    if(!youtubeSecure){
      bridge=window.open(localOrigin+'/#youtube-transfer','_blank');
      if(!bridge){notice='팝업을 허용하세요.';return}
      busy=true;
      notice='로컬 연결 확인 중…';
      timeout=setTimeout(()=>{
        resetBridge();
        notice='로컬 Talk에 연결하지 못했습니다. SSH 명령을 실행한 뒤 다시 누르세요.';
      },10000);
      return;
    }
    const popup=window.open('about:blank','_blank');
    if(!popup){notice='팝업을 허용하세요.';return}
    popup.opener=null;
    busy=true;
    try{
      const result=await youtube('connect',{ID:id.trim(),Secret:secret.trim()});
      secret='';popup.location.replace(result.url);
      clearInterval(timer);
      timer=setInterval(()=>{if(popup.closed)clearInterval(timer); refresh()},2500);
      notice='새 탭에서 채널을 선택하고 허용하세요.';
    }catch(e){popup.close();notice=e.message}
    finally{busy=false}
  }
  async function disconnect(){
    if(!confirm('YouTube 연결을 해제할까요?'))return;
    try{const {revoked}=await youtube('disconnect'); info={};notice=revoked?'연결을 해제했습니다.':'저장된 인증 정보를 삭제했습니다. Google 계정에서도 권한을 해제하세요.'}
    catch(e){notice=e.message}
  }
  async function copy(){
    try{await navigator.clipboard.writeText(youtubeRedirect);notice='복사했습니다.'}
    catch{document.querySelector('#yt-redirect').select();notice='선택한 주소를 복사하세요.'}
  }
</script>
<fieldset id="youtube-account">
  <legend>YouTube 업로드</legend>
  {#if info.connected}
    <strong>{info.name}</strong> · 연결됨
    {#if youtubeSecure}
    {#if youtubeLocal && info.target}
      <p>SSH 없이 사용할 주소 · {info.target}</p>
      <button type="button" onclick={pair}>{info.paired?'이 브라우저로 다시 연결':'내부망 Talk 연결'}</button>
      {#if info.paired}<button type="button" onclick={unpair}>내부망 연결 해제</button>{/if}
    {/if}
    <button type="button" onclick={disconnect}>연결 해제</button>
    <button type="button" onclick={()=>{info={other:true};notice=''}}>재인증</button>
    {:else}
      <p>이제 SSH 창을 닫아도 됩니다. 이 브라우저에서 업로드할 수 있습니다.</p>
    {/if}
    <p>영상 아래의 YouTube 업로드를 눌러 검토하세요.</p>
  {:else}
    {#if !youtubeSecure}
      <p>처음 연결할 때만 SSH가 필요합니다.</p>
      <p>① PC 터미널에서 실행하고 창을 열어 두세요.</p>
      <code>{youtubeTunnel}</code>
      <p>② 아래 두 값 입력 → 로컬 창에서 채널 연결 → 내부망 Talk 연결</p>
    {/if}
    {#if youtubeSecure || !info.other}
    <label>클라이언트 ID<input bind:value={id} autocomplete="off" /></label>
    <label>클라이언트 보안 비밀번호<input type="password" bind:value={secret} autocomplete="new-password" /></label>
    <button type="button" disabled={busy||!id.trim()||!secret.trim()} onclick={connect}>{youtubeSecure?'채널 연결':'로컬 인증 창 열기'}</button>
    {/if}
    {#if info.other}
      {#if youtubeSecure}<p>기존 클라이언트 정보로 같은 채널에 다시 연결하세요.</p>{:else}<p>이미 인증했다면 <a href="http://localhost:8585/#youtube" target="_blank" rel="noreferrer">로컬 Talk</a>에서 ‘내부망 Talk 연결’만 누르세요.</p>{/if}
    {:else}
    <ol>
      <li><a href="https://console.cloud.google.com/projectcreate" target="_blank" rel="noreferrer">프로젝트 만들기</a> → SparkTalk 생성·선택</li>
      <li><a href="https://console.cloud.google.com/apis/library/youtube.googleapis.com" target="_blank" rel="noreferrer">YouTube Data API v3</a> → 사용</li>
      <li><a href="https://console.cloud.google.com/auth/branding" target="_blank" rel="noreferrer">브랜딩</a> → 시작하기 → 앱 이름·이메일 입력 → 외부</li>
      <li><a href="https://console.cloud.google.com/auth/audience" target="_blank" rel="noreferrer">대상</a> → 테스트 사용자에 본인 Google 계정 추가</li>
      <li><a href="https://console.cloud.google.com/auth/clients/create" target="_blank" rel="noreferrer">OAuth 클라이언트 만들기</a> → 웹 애플리케이션 → 승인된 리디렉션 URI에 아래 주소 추가 → 만들기
        <input id="yt-redirect" aria-label="승인된 리디렉션 URI" value={youtubeRedirect} readonly onclick={(e)=>e.target.select()} />
        <button type="button" onclick={copy}>주소 복사</button>
      </li>
      <li>발급된 두 값을 입력하고 채널 연결</li>
    </ol>
    {/if}
  {/if}
  <p role="status">{notice}</p>
</fieldset>
<style>
  fieldset{min-width:0}ol{padding-left:1.4rem}li{margin:.5rem 0;line-height:1.55}
  input{display:block;width:100%;box-sizing:border-box;min-width:0;margin:6px 0}
  a{color:inherit;text-decoration:underline}code{overflow-wrap:anywhere}
</style>
