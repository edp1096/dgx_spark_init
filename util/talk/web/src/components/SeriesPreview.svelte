<script>
 import {onMount} from 'svelte';
 export let id, live=false;
 let opened=live, data=null, issue='', pending=false, playing;
 function play(event){
  if(playing&&playing!==event.currentTarget)playing.pause();
  playing=event.currentTarget;
 }
 async function refresh(){
  if(pending||!opened)return;
  pending=true;
  try{
   const res=await fetch('/api/series/preview/'+id,{cache:'no-store'});
   if(res.status===404){data=null;issue=live?'대본을 기다리는 중입니다.':'저장된 중간 결과가 없습니다.';return}
   if(!res.ok)throw Error();
   data=await res.json();issue='';
  }catch{issue='중간 결과를 불러오지 못했습니다.'}
  finally{pending=false}
 }
 onMount(()=>{
  refresh();
  const timer=live?setInterval(refresh,4000):null;
  return ()=>clearInterval(timer);
 });
</script>
<details bind:open={opened} ontoggle={e=>{opened=e.currentTarget.open;if(opened)refresh();else playing?.pause()}}>
 <summary>대본 · 음성 미리보기{#if data?.scenes?.length} · {data.scenes.length}장면{#if data.narration_enabled!==false} · 음성 {data.scenes.filter(x=>x.audio).length}개{/if}{/if}</summary>
 {#if issue}<p>{issue}</p>{/if}
 {#if opened && data}
 <div class="tracks">
 {#each [[data.narration,'전체 나레이션'],[data.music,'배경음악']] as track}
 {#if track[0]}<div>{track[1]}<audio controls preload="none" aria-label={track[1]} onplay={play} src={track[0]}></audio></div>{/if}
 {/each}
 </div>
 {#if data.sheet}<a href={data.sheet} target="_blank" rel="noreferrer">장면 모아보기</a>{/if}
 {#if live && data.narration_enabled!==false && !data.scenes?.some(x=>x.audio)}<p>합성 음성이 저장되면 장면별로 재생할 수 있습니다.</p>{/if}
 <ol>
 {#each data.scenes||[] as scene,i}
 <li>
 {#if scene.reference}
 {@const ref=scene.reference}
 <small>{#if ref.source?.foreign_landing_url?.startsWith('https://')}<a href={ref.source.foreign_landing_url} target="_blank" rel="noreferrer">실물 참조 · {ref.query} ({ref.source.license})</a>{/if}
 {#if ref.reframed}구도 변경 · {/if}
 {#if ref.anchor} · {ref.anchor}번 장면 기준 컷 사용{/if}
 {#if !ref.source && !ref.anchor && !ref.reframed}{ref.status==='text_fallback'?'참조 생성 실패 · ':ref.query?'적합한 사진 없음 · ':''}텍스트 생성{/if}</small>
 {/if}
 <div><p>{scene.narration||'대사 없음'}</p>
 {#if scene.audio}<audio controls preload="none" aria-label={(i+1)+'번 장면 음성'} onplay={play} src={scene.audio}></audio>{/if}
 </div></li>
 {/each}
 </ol>
 {/if}
</details>
<style>
 details{margin:10px 0;color:#e0ecff}
 summary,a{color:#95cfff;cursor:pointer}
 ol{max-height:32dvh;overflow:auto;padding-left:28px;margin:6px 0}
 li{border-top:1px solid #435472;padding:6px 0}
 li div,.tracks{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
 p{flex:1 1 240px;line-height:1.55;font-size:.93rem;white-space:pre-wrap;margin:5px 0}
 audio{display:block;height:36px;width:min(280px,100%);margin:4px 0}
 .tracks div{flex:1 1 240px;min-width:0;font-size:.9rem}
</style>
