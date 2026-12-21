<script>
 import SeriesPreview from './SeriesPreview.svelte';
 import {onMount} from 'svelte';
 export let close,schedule,intent={};
 let bulk='', live=null, refreshError='', loading=false;
 function elapsed(seconds){
   const n=Math.max(0,Math.floor(seconds));
   return [Math.floor(n/3600),Math.floor(n/60)%60,n%60].map(x=>String(x).padStart(2,'0')).join(':')
 }
 $: entries=bulk.split(/\r?\n/).filter(line=>line.trim()).map(line=>{
  const [category,title,brief,...rest]=line.split('\t').map(v=>v.trim());
  return {category,title,brief,source:rest.join(' ')};
 });
 let speaker='',lookup="",el,projects=[],topics=[],project=intent.project||0,filter='unused',category='',query='',hits=null,selected=[],page=0,error='',busy=false,mode='',name='',goal=365,title='',brief='',source='',group='',loaded=false;
 let audience=intent.audience||'',tone=intent.tone||'',subject='',refs=0,showRefs=false,refRows=[],refTotal=0,refOffset=0,refKeyword='',origin='',refSeq=0;
 let bodies={};
 function sourceLink(source){return source?.match(/https?:\/\/[^\s]+/)?.[0]||''}
 async function viewReading(e,t){
  if(!e.currentTarget.open||bodies[t.id]||t.category!=='따뜻한 하루'||!t.audience)return;
  try{const res=await api('?reading='+t.id);bodies[t.id]=res.body}
  catch{error='저장된 본문을 불러오지 못했습니다.'}
 }
 const limit=30;
 function fits(t,a,b,c){return (!a||a===t.audience)&&(!b||b===t.tone)&&(!c||c===t.subject)}
 function facets(list,key){return [...new Set(list.map(t=>t[key]).filter(Boolean))].sort((a,b)=>a.localeCompare(b,'ko'))}
 async function readRefs(start=0){
  const seq=++refSeq;refRows=[];refTotal=0;refOffset=0;
  try{
   const res=await api('?'+new URLSearchParams({library:'quotes',audience,tone,subject,origin,keyword:refKeyword,offset:start}));
   if(seq!==refSeq)return;
   refRows=res.rows||[];refTotal=res.total;refOffset=start;
  }catch(e){error=e.message}
 }
 function changeFacet(){reset();if(showRefs)queueMicrotask(()=>readRefs())}
 async function saveRef(t){
  busy=true;error='';
  try{await api('',{action:'add',project,title:t.title,category:t.category,source:t.source,brief:t.brief});await load()}
  catch(e){error=e.message}finally{busy=false}
 }

 function switchStatus(state){reset();filter=state;speaker=category=query=audience=tone=subject='';showRefs=false}
 let selectionMode=intent.sequential?'sequential':'random',batchOrder=[];
 function selectBatch(n,source=candidates){
   const state=filter==='ready'?'ready':'unused';
   const ids=source.filter(t=>t.project===project&&t.status===state&&fits(t,audience,tone,subject)&&!(intent.excludeQuotes&&/어록|명언/.test(t.category))).map(t=>t.id);
   const size=Math.min(n,ids.length,limit);
   if(state==='unused'&&selectionMode==='random'){
     for(let i=0;i<size;i++){
       const j=i+Math.floor(Math.random()*(ids.length-i));
       [ids[i],ids[j]]=[ids[j],ids[i]];
     }
   }
   selected=ids.slice(0,size);
   batchOrder=state==='unused'?[...selected]:[];
   page=0;
 }
 const labels={unused:'미사용',queued:'대기',producing:'제작 중',ready:'검토 대기',uploading:'전송 중',scheduled:'예약',published:'게시 완료',failed:'실패',discarded:'폐기'};
 $: current=projects.find(x=>x.id===project);
 $: pool=topics.filter(t=>t.project===project);
 let running=false,dragged=null,over=null,revision=0;
 $: queue=topics.filter(t=>t.status==='queued').sort((a,b)=>a.queue_position-b.queue_position);
 $: active=topics.find(t=>t.status==='producing');
 $: speakers=[...new Set(pool.map(t=>t.speaker).filter(Boolean))].sort((a,b)=>a.localeCompare(b,'ko'));
 function matchSpeaker(t,key){
  if(!key)return true;
  if(key==='스님'||key==='추기경')return t.speaker?.endsWith(key);
  return t.speaker===key;
 }
 $: candidates=pool.filter(t=>fits(t,audience,tone,subject)&&(!filter||t.status===filter)&&(!category||t.category===category)&&matchSpeaker(t,speaker)&&(hits?hits.includes(t.id):[t.title,t.brief,t.source,t.audience,t.tone,t.subject].join(' ').toLowerCase().includes(query.trim().toLowerCase()))).sort((a,b)=>filter==='queued'?a.queue_position-b.queue_position:hits?hits.indexOf(a.id)-hits.indexOf(b.id):0);
 $: rank=new Map(batchOrder.map((id,i)=>[id,i]));
 $: visible=batchOrder.length?[...candidates].sort((a,b)=>(rank.get(a.id)??limit)-(rank.get(b.id)??limit)):candidates;
 $: rows=selected.map(id=>pool.find(t=>t.id===id)).filter(Boolean);
 $: canMake=rows.length>0&&rows.every(t=>['unused','failed'].includes(t.status));
 $: ready=rows.length>0&&rows.every(t=>t.status==='ready');
 $: count=state=>pool.filter(t=>t.status===state).length;
 $: if(page>0&&page*12>=visible.length)page=0;
 function reset(){batchOrder=[];selected=[];page=0;hits=null}
 async function api(url,body){
   const r=await fetch('/api/series'+url,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
   if(!r.ok)throw Error((await r.text()).slice(0,350));
   return r.json();
 }
 async function load(){
  const request=++revision;
  try{
   const data=await api('');
   if(request!==revision)return;
   refs=data.references||0;running=!!data.running;live=data.live;refreshError='';projects=data.projects||[];topics=data.topics||[];
   if(!project)project=projects[0]?.id;
   if(!loaded && ['produce','schedule'].includes(intent.mode)){
    filter=intent.mode==='produce'?'unused':intent.mode==='schedule'?'ready':'';
    if(filter)selectBatch(intent.count,topics)
   }
   loaded=true;
  }catch(e){refreshError="상태 갱신 실패 · 마지막 수신 정보 표시 중"}
 }
 onMount(()=>{el.showModal();load();let last=0;const timer=setInterval(async()=>{
   if(busy||loading)return;
   if(!refreshError&&!topics.some(t=>['producing','queued','uploading'].includes(t.status))&&Date.now()-last<20000)return;
   loading=true;last=Date.now();try{await load()}finally{loading=false}
 },4000);return ()=>clearInterval(timer)});
 function unlink(t){
   if(window.confirm('「'+t.title+'」의 로컬 영상·장면·음성·작업 기록을 영구 삭제하고 소재를 미사용으로 돌릴까요? YouTube 영상과 예약은 유지됩니다.'))act('unlink',[t.id],t.video,t.status)
 }
 function move(id,target){
   const item=queue.find(t=>t.id===id);
   dragged=over=null;
   if(item&&target&&id!==target.id)act('reorder',[id,target.id],'','',item.project);
 }
 async function act(action,ids=selected,video='',state='',owner=project){
  if(busy)return;
  busy=true;error='';
  try{
   await api('',action==='bulk'?{action,project,entries}:{action,ids,video,state,project:owner,name,goal,title,brief,category:group,source});
   if(['enqueue','start','cancel','reorder'].includes(action)){
     if(action==='enqueue'){
       selected=selected.filter(id=>!ids.includes(id));
       batchOrder=batchOrder.filter(id=>!ids.includes(id));
     }
     await load();return;
   }
   if(action==='bulk')bulk='';
   reset();mode='';name='';title='';brief='';source='';group='';query='';category='';filter=action==='unlink'?filter:'unused';
   await load();if(action==='create')project=projects.at(-1).id;
  }catch(e){error=e.message;await load()}finally{busy=false}
 }
 async function suggest(){
  if(busy||!lookup.trim())return;
  busy=true;error='';
  try{
    const draft=await api('',{action:'suggest',project,title:lookup});
    title=draft.Title;group=draft.Category;brief=draft.Brief;source=draft.Source;
  }catch(e){error=e.message}finally{busy=false}
 }
 async function search(){
  if(!query.trim())return;
  error='';busy=true;
  try{hits=await api('?project='+project+'&q='+encodeURIComponent(query));page=0}catch(e){error=e.message}finally{busy=false}
 }
 function toggle(id){
  if(selected.includes(id))selected=selected.filter(n=>n!==id);
  else if(selected.length<limit)selected=[...selected,id];
 }
</script>
<dialog bind:this={el} onclose={close} aria-label="쇼츠 프로젝트">
 <header><strong>쇼츠 프로젝트</strong><button onclick={()=>el.close()}>닫기</button></header>
 <div class="bar">
 <select aria-label="프로젝트" bind:value={project} onchange={()=>{reset();filter='unused';speaker=category=query=audience=tone=subject='';showRefs=false}}>{#each projects as p}<option value={p.id}>{p.name}</option>{/each}</select>
 <button onclick={()=>mode=mode==='create'?'':'create'}>새 프로젝트</button>
 <button onclick={()=>mode=mode==='add'?'':'add'}>소재 추가</button>
 <button onclick={()=>mode=mode==='bulk'?'':'bulk'}>여러 소재 추가</button>
 <button onclick={()=>schedule([],project)}>예약 현황</button>
 </div>
 {#if mode==='create'}
 <div class="bar"><input placeholder="프로젝트 이름" bind:value={name}/><label>목표 <input type="number" min="1" bind:value={goal}/></label><button disabled={busy||!name.trim()} onclick={()=>act('create')}>생성</button></div>
 {:else if mode==='bulk'}
 <p>스프레드시트에서 분류, 제목, 내용, 출처 순으로 최대 30행을 복사하세요. 출처가 비어 있으면 창작으로 저장합니다.</p>
 <textarea bind:value={bulk} rows="5" aria-label="소재 여러 행" placeholder="탭으로 구분한 소재 붙여넣기"></textarea>
 {#each entries.slice(0,limit) as entry,i}
 <details><summary>{i+1}. {entry.category} · {entry.title||'제목 필요'}</summary><p>{entry.brief||'내용 필요'} · {entry.source||'창작'}</p></details>
 {/each}
 <button disabled={busy||!entries.length||entries.length>limit||entries.some(t=>!t.category||!t.title||!t.brief)} onclick={()=>act('bulk')}>{busy?'중복 검사 중…':entries.length+'건 확인 후 저장'}</button>
 {:else if mode==='add'}
 <div class="bar"><input placeholder="웹에서 찾을 주제" bind:value={lookup}/><button disabled={busy||!lookup.trim()} onclick={suggest}>원문 검색 및 소재 제안</button></div>
 <small>출처와 내용을 확인한 뒤 저장하세요.</small>
 <div class="bar"><input placeholder="분류" bind:value={group}/><input placeholder="제목" bind:value={title}/></div><textarea rows="2" placeholder="출처·원문 (생략 시 창작)" bind:value={source}></textarea>
 <textarea rows="3" placeholder="핵심 내용과 제작 방향" bind:value={brief}></textarea>
 <button disabled={busy||!group.trim()||!title.trim()||!brief.trim()} onclick={()=>act('add')}>중복 검사 후 지식에 저장</button>
 {/if}
 {#if refreshError}<p role="alert">{refreshError}</p>{/if}
 {#if current}
 {#if active}
 <section class="live" aria-label="현재 제작 상황">
 <div class="bar"><strong>{active.title}</strong><span>제작 중 · {active.progress}%</span>
 <button disabled={busy} onclick={()=>act('cancel',[active.id],'','producing',active.project)}>제작 중지</button></div>
 <progress aria-label="전체 제작 진행률" max="100" value={active.progress}></progress>
 <p aria-live="polite">{active.stage||'제작 준비 중'}</p>
 <small>{#if live?.id===active.id}전체 경과 {elapsed(live.elapsed)} · 현재 단계 {elapsed(live.stage_elapsed)} · {/if}대기 {queue.length}편</small>
 {#key active.id}<SeriesPreview id={active.id} live={true}/>{/key}
 </section>
 {/if}
 <section class="queue" aria-label="제작 대기열">
 <div class="bar"><strong>제작 대기열 · {queue.length}편</strong>
 {#if active||running}
 <small>제작 중 · 추가한 소재는 순서대로 이어서 제작합니다.</small>
 {:else}
 <button class="action" disabled={busy||!queue.length} onclick={()=>act('start',[queue[0].id],'','',queue[0].project)}>제작 시작</button>
 <small>{queue.length?'드래그 또는 화살표로 순서를 정한 뒤 제작 시작을 누르세요.':'소재를 추가하고 제작 시작을 누르세요.'}</small>
 {/if}
 </div>
 <ol>
 {#each queue as item,i (item.id)}
 <li draggable={!busy} class:over={over===item.id}
 ondragstart={e=>{dragged=item.id;e.dataTransfer.setData('text/plain',String(item.id));e.dataTransfer.effectAllowed='move'}}
 ondragover={e=>{if(dragged){e.preventDefault();over=item.id}}}
 ondrop={e=>{e.preventDefault();move(dragged,item)}}
 ondragend={()=>{dragged=over=null}}>
 <b>{i+1}</b><div>{#if projects.length>1}<small>{projects.find(p=>p.id===item.project)?.name} · </small>{/if}{item.title}</div>
 <button disabled={busy||!i} aria-label={item.title+' 위로'} onclick={()=>move(item.id,queue[i-1])}>↑</button>
 <button disabled={busy||i===queue.length-1} aria-label={item.title+' 아래로'} onclick={()=>move(item.id,queue[i+1])}>↓</button>
 <button disabled={busy} aria-label={item.title+' 대기 취소'} onclick={()=>act('cancel',[item.id],'','queued',item.project)}>대기 취소</button>
 </li>
 {/each}
 </ol>
 </section>
 <p>연간 게시 {count('published')} / {current.goal}편 · 전체 소재 {pool.length}개</p>
 <div class="bar" role="group" aria-label="상태별 소재">
 {#each ['unused','queued','producing','ready','uploading','scheduled','published','failed'] as state}
 {#if count(state)||['unused','ready','published','scheduled'].includes(state)}
 <button aria-pressed={filter===state} onclick={()=>switchStatus(state)}>{labels[state]} {count(state)}</button>
 {/if}
 {/each}
 </div>
 <div class="bar">
 <select aria-label="상태" bind:value={filter} onchange={reset}><option value="">전체 상태</option>{#each Object.entries(labels) as [key,value]}<option value={key}>{value} {count(key)}</option>{/each}</select>
 <select aria-label="분류" bind:value={category} onchange={()=>{speaker='';reset()}}><option value="">전체 분류</option>{#each [...new Set(pool.map(t=>t.category))] as g}<option>{g}</option>{/each}</select>
 {#if category==='명사 어록'&&speakers.length}
 <select aria-label="국내 어록 인물" bind:value={speaker} onchange={reset}>
 <option value="">전체 인물</option>
 {#each ['스님','추기경',...speakers] as who}
 <option value={who}>{who}{['스님','추기경'].includes(who)?' 전체':''} ({pool.filter(t=>(!filter||filter===t.status)&&matchSpeaker(t,who)).length})</option>
 {/each}
 </select>
 {/if}
 <select aria-label="대상" bind:value={audience} onchange={changeFacet}><option value="">전체 대상</option>{#each facets(pool,'audience') as v}<option>{v}</option>{/each}</select>
 <select aria-label="전달 방식" bind:value={tone} onchange={changeFacet}><option value="">전체 정서</option>{#each facets(pool,'tone') as v}<option>{v}</option>{/each}</select>
 <select aria-label="주제" bind:value={subject} onchange={changeFacet}><option value="">전체 주제</option>{#each facets(pool,'subject') as v}<option>{v}</option>{/each}</select>
 <span>해당 소재 {candidates.length}건</span>
 {#if refs}<button aria-expanded={showRefs} onclick={()=>{showRefs=!showRefs;if(showRefs)readRefs()}}>어록 자료실</button>{/if}
 <input placeholder="제목·내용·출처 검색" bind:value={query} oninput={reset}/>
 <button disabled={busy||!query.trim()} onclick={search}>지식 검색</button>
 </div>
 {#if showRefs}
 <section aria-label="어록 자료실">
 <strong>어록 자료실 · {refTotal}건</strong>
 <p>위의 대상·정서·주제 필터를 적용합니다. 수록처의 인물 표기는 원전 미확인입니다. 번역과 문맥을 확인하세요. 추가하면 인명과 직접 인용 없이 의미만 사용합니다.</p>
 <div class="bar">
 <select aria-label="수록처" bind:value={origin} onchange={()=>queueMicrotask(()=>readRefs())}><option value="">전체 수록처</option><option>따뜻한 하루 명언</option><option>다음 카페 어록</option></select>
 <input placeholder="인물·어록 검색" bind:value={refKeyword} onkeydown={e=>{if(e.key==='Enter')readRefs()}}/>
 <button onclick={()=>readRefs()}>자료 검색</button>
 <button disabled={!refOffset} onclick={()=>readRefs(refOffset-20)}>이전 자료</button>
 <span>{refTotal?refOffset+1:0}–{refOffset+refRows.length}</span>
 <button disabled={refOffset+20>=refTotal} onclick={()=>readRefs(refOffset+20)}>다음 자료</button>
 </div>
 {#each refRows as v}
 <article><small>{v.audience} · {v.tone} · {v.subject}</small><p>{v.brief}</p><small>{v.source.split('http')[0]}</small> <a target="_blank" rel="noreferrer" href={sourceLink(v.source)}>수록처 열기</a>
 {#if pool.some(t=>t.source===v.source)}<span>등록됨</span>{:else}<button disabled={busy} onclick={()=>saveRef(v)}>소재로 추가</button>{/if}</article>
 {/each}
 </section>
 {/if}
 <div class="bar sticky">
 {#if ['','unused','ready'].includes(filter)}
 {#if filter!=='ready'}
 <select aria-label="미사용 소재 선택 방식" bind:value={selectionMode} onchange={()=>{batchOrder=[];selected=[];page=0}}>
 <option value="random">랜덤 선택</option><option value="sequential">순차 선택</option>
 </select>
 {/if}
 <button onclick={()=>selectBatch(7)}>{filter==='ready'?'검토 대기':'미사용'} 7편 선택</button>
 <button onclick={()=>selectBatch(limit)}>{filter==='ready'?'검토 대기':'미사용'} 30편 선택</button>
 {/if}
 <button onclick={()=>{selected=[];batchOrder=[]}}>해제 ({rows.length}/{limit})</button>
 <button class="action" disabled={!canMake||busy} onclick={()=>act('enqueue')}>선택 항목 대기열 추가</button>
 <button class="action" disabled={!ready||busy} onclick={()=>schedule(rows,project)}>연속 예약</button>
 <button disabled={busy||page===0} onclick={()=>page--}>이전</button>{page+1} / {Math.max(1,Math.ceil(visible.length/12))}<button disabled={busy||(page+1)*12>=visible.length} onclick={()=>page++}>다음</button>
 </div>
 {/if}
 {#if error}<p role="alert">{error}</p>{/if}
 {#each visible.slice(page*12,page*12+12) as t (t.id)}
 <article>
 <div class="bar">
 {#if ['unused','failed','ready'].includes(t.status)}
 <input type="checkbox" aria-label={t.title} checked={selected.includes(t.id)} disabled={selected.length>=limit&&!selected.includes(t.id)} onchange={()=>toggle(t.id)}/>
 {#if selected.includes(t.id)}<small>선택 {selected.indexOf(t.id)+1}</small>{/if}
 {/if}
 <small>{[t.category,t.audience,t.tone,t.subject].filter(Boolean).join(' · ')}</small><strong>{t.title}</strong><span>{labels[t.status]} {t.scheduled?new Date(t.scheduled).toLocaleString('ko-KR',{timeZone:'Asia/Seoul'}):''}</span>
 </div>
 <p>{t.audience?t.brief.split('영상 구상 · ')[0].split('이야기:')[0]:t.brief}</p>
 <details ontoggle={e=>viewReading(e,t)}><summary>자료와 출처</summary>
 {#if bodies[t.id]}<p style="white-space:pre-wrap">{bodies[t.id]}</p>{/if}
 <p>{t.source}</p>
 {#if sourceLink(t.source)}<a target="_blank" rel="noreferrer" href={sourceLink(t.source)}>원문 열기</a>{/if}</details>
 {#if t.local && !["queued","producing"].includes(t.status)}<SeriesPreview id={t.id}/>{/if}
 {#if t.stage&&active?.id!==t.id}<p>{t.stage}</p>{/if}
 {#if t.video}<a href={'https://www.youtube.com/watch?v='+encodeURIComponent(t.video)} target="_blank" rel="noreferrer">YouTube에서 보기</a>
 {:else if t.status==='ready'}<a href={'/api/series/video/'+t.id} target="_blank" rel="noreferrer">완성 영상 확인</a>
 {:else if ['producing','queued'].includes(t.status)}<button disabled={busy} onclick={()=>act('cancel',[t.id],'',t.status)}>{t.status==='queued'?'대기 취소':'제작 중지'}</button>
 {:else if t.status==='discarded'}<button disabled={busy} onclick={()=>act('restore',[t.id])}>복원</button>
 {:else if ['unused','failed'].includes(t.status)}<button class="action" disabled={busy} onclick={()=>act('enqueue',[t.id])}>대기열 추가</button>
 <button disabled={busy} onclick={()=>act('discard',[t.id])}>후보 제외</button>{/if}
 {#if t.local && ['ready','failed','scheduled','published','unused','discarded'].includes(t.status)}
 <button disabled={busy} onclick={()=>unlink(t)}>로컬 영상 삭제</button>
 {/if}
 </article>
 {:else}<p>{loaded?'해당 소재가 없습니다.':'소재 불러오는 중…'}</p>{/each}
</dialog>
<style>
 .queue{margin-block:10px;padding:2px 12px;background:#182437;border-radius:10px}
 .queue ol{margin:0;padding:0;max-height:28dvh;overflow:auto}
 .queue li{display:flex;align-items:center;gap:6px;padding:5px 0;border-top:1px solid #37495e;cursor:grab}
 .queue li.over{background:#244c77}
 .queue li div{flex:1;min-width:0}
 .queue li b{color:#95cfff;min-width:2ch;text-align:center}
 .queue li button{padding:6px 9px}

 .live{background:#172b42;border:1px solid #345779;border-radius:10px;padding:10px 14px;font-variant-numeric:tabular-nums}
 .live .bar{margin:0 0 6px}.live progress{display:block;width:100%;height:8px;accent-color:#65c5f5}

 dialog{width:min(960px,96vw);max-height:92dvh;overflow:auto;box-sizing:border-box;background:#121b29;color:#edf3ff;border:1px solid #42536b;border-radius:16px;padding:clamp(12px,3vw,24px);overflow-wrap:anywhere}
 dialog::backdrop{background:#030915bc}header,.bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:8px 0}header{justify-content:space-between;font-size:1.2rem}
 .sticky{position:sticky;top:0;background:#121b29;padding:6px 0;z-index:1}
 button,input,textarea,select{border:1px solid #50637f;background:#213049;color:inherit;padding:7px 10px;border-radius:8px;min-width:0;max-width:100%;font-size:.88rem;box-sizing:border-box}
 textarea{width:100%}button,summary{cursor:pointer}button:disabled{opacity:.5;cursor:default}button[aria-pressed=true],.action{background:#2053a8}
 article{border-top:1px solid #37495e;padding:10px 0}small,a,summary{color:#95cfff}span{margin-left:auto;color:#97e7c4}
 p{white-space:pre-line;line-height:1.55;margin:6px 0;font-size:.91rem}p[role=alert]{color:#ffb7a6}details{margin-bottom:8px}
</style>
