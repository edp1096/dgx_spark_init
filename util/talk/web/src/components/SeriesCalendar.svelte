<script>
 import {onMount} from 'svelte';
 import {youtube} from '../api/youtube.js';
 export let topics=[],project,close,initialClock='09:00';
 let el,clock=initialClock,account={},error='',loading=false,posts=[],slots=[],confirmed=false,version=0,done=false;
 const kst=(value)=>new Date(value).toLocaleString('ko-KR',{timeZone:'Asia/Seoul',dateStyle:'medium',timeStyle:'short'});
 const input=()=>({Project:project,IDs:topics.map(t=>t.id),Channel:account.channel,Clock:clock});
 async function preview(){
   const v=++version;loading=true;error='';posts=[];slots=[];confirmed=false;
   try {
    account=await youtube('status');
    if(account.other&&!account.connected)throw Error("관리 PC에서 내부망 공유 주소와 설정을 확인하세요.");
    if(!account.connected)throw Error('설정 → 시스템 → 시작·연결에서 YouTube 채널을 연결하세요.');
    const next=await youtube('calendar',input());
    if(v===version){posts=next.posts;slots=next.slots}
   }catch(e){error=e.message}
   finally{if(v===version)loading=false}
 }
 onMount(()=>{el.showModal();preview()});
 async function approve(){
  if(!confirmed||loading||!posts.length||done)return;
  loading=true;error='';
  try{await youtube('schedule',{...input(),Posts:posts,Approve:true});done=true}
  catch(e){error=e.message;confirmed=false}
  finally{loading=false}
 }
</script>
<dialog bind:this={el} onclose={close} aria-label="YouTube 연속 예약">
 <header><strong>YouTube 연속 예약</strong><button onclick={()=>el.close()}>닫기</button></header>
 {#if done}
 <p>승인한 {posts.length}편의 전송을 시작했습니다. 프로젝트에서 각 영상의 예약 완료 여부를 확인하세요.</p>
 {:else}
 <p>{account.name||''} · 한국 시간 · 하루 한 편</p>
 <label>게시 시각 <input type="time" bind:value={clock} disabled={loading} oninput={()=>{posts=[];confirmed=false}}/></label>
 <button onclick={preview} disabled={!clock||loading}>일정 다시 조회</button>
 {#if loading}<p>확인 중…</p>{:else if error}<p role="alert">{error}</p>
 {:else}
 <p>{slots.length?'마지막 예약 '+kst(slots.at(-1).At):'예약된 영상이 없습니다.'}</p>
 {#if slots.length}
 <details><summary>기존 예약 {slots.length}편</summary>{#each slots as slot}<p>{kst(slot.At)} · {slot.Title}</p>{/each}</details>
 {/if}
 {#each posts as post,i}
 <section>
   <strong>{i+1}. {kst(post.PublishAt)}</strong>
   <a href={'/api/series/video/'+topics[i].id} target="_blank" rel="noreferrer">영상 확인</a>
   <label>제목<input type="text" maxlength="100" bind:value={post.Title}/></label>
   <label>설명<textarea bind:value={post.Description}></textarea></label>
   <label>태그<input type="text" bind:value={post.Tags}/></label>
   <label><input type="checkbox" bind:checked={post.Kids}/> 아동용</label>
   <label><input type="checkbox" bind:checked={post.Synthetic}/> 합성 콘텐츠</label>
 </section>
 {/each}
 {#if posts.length}
 <p>지금 비공개로 업로드하고 각 날짜에 공개합니다. 중단 시 나머지는 대기로 돌아갑니다. <a href="https://www.youtube.com/t/terms" target="_blank" rel="noreferrer">YouTube 약관</a></p>
 <label><input type="checkbox" bind:checked={confirmed}/> 채널·영상·권리·공개 일정을 확인했습니다.</label>
 <button disabled={!confirmed} onclick={approve}>{posts.length}편 일괄 승인 및 예약 업로드</button>
 {/if}
 {/if}
 {/if}
</dialog>
<style>
 dialog{width:min(560px,94vw);box-sizing:border-box;max-height:90dvh;border:1px solid #748099;background:#172135;color:#f0f4ff;border-radius:14px;padding:20px;overflow:auto;overflow-wrap:anywhere}
 dialog::backdrop{background:#000a}header{display:flex;align-items:center;justify-content:space-between}
 button,input,textarea{background:#26374f;color:inherit;padding:8px;border:1px solid #637799;border-radius:6px}
 button{cursor:pointer;margin:5px}button:disabled{opacity:.5}a{color:#a5d2ff}section{padding:14px 0;border-top:1px solid #637799}
 input[type=text],textarea{display:block;width:100%;box-sizing:border-box;margin:4px 0 10px}
</style>
