package server

import (
	"net/http"
	"strings"
)

func (s *Server) extractionPage(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	id := strings.TrimPrefix(r.URL.Path, "/document-extractions/")
	if _, err := s.db.Extraction(r.URL.Query().Get("session_id"), id); err != nil {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write([]byte(extractionPageHTML))
}

const extractionPageHTML = `<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>문서 작업 진행</title>
<style>body{font:17px/1.6 system-ui;max-width:46rem;margin:3rem auto;padding:0 1.5rem;color:#202a35;background:#fafbfc}progress{width:100%;height:1.5rem}button,a{font:inherit;margin:.4rem .7rem .4rem 0}button{padding:.4rem 1rem;cursor:pointer}#task{border-top:1px solid #ced6de;margin-top:2rem}#error,#task-error,#action-error{overflow-wrap:anywhere;color:#a52c25;white-space:pre-wrap}#downloads a,#results a{display:block}button:disabled{cursor:default}h1,h2{font-size:1.35rem;margin:1rem 0 .2rem}p{margin:.6rem 0}.note{color:#56616d}</style>
<h1>문서 추출</h1><p id="status" role="status">진행 상태를 불러오는 중입니다.</p><progress id="progress"></progress><p id="pages"></p>
<p class="note">원본 그림과 수식을 보존합니다. 인식한 글자와 수식은 원본과 대조가 필요합니다.</p>
<div id="extraction-actions"><button id="pause">일시정지</button><button id="resume">재개</button><button id="cancel">취소</button></div><p id="error" role="alert"></p><div id="downloads"></div>
<section id="task" hidden>
<h2 id="task-title">후속 문서 작업</h2>
<p id="next" role="status"></p><progress id="task-progress" aria-label="후속 작업 진행률"></progress>
<p id="counts"></p><p class="note" id="detail"></p>
<p id="task-error" role="alert"></p>
<button id="task-pause" hidden>일시정지</button><button id="task-resume" hidden>재개</button>
<div id="results"></div></section><p id="action-error" role="alert"></p>
<script>
const el=id=>document.getElementById(id);
const extraction='/api'+location.pathname;
const labels={uploading:'원본 전송 중',running:'페이지 추출 중',importing:'결과 검증 및 등록 중',completed:'추출 완료',paused:'일시정지됨',pausing:'일시정지 중',canceled:'취소됨',failed:'처리 실패',needs_review:'확인 필요',waiting_model:'모델 대기 중'};
const phases={process:'구간 처리 중',translate:'번역 중',synthesis:'요약 정리 중',review:'검수 중',repair:'교정 중',terms_extract:'용어 대조 중',terms_decide:'용어 확인 중',terms_repair:'용어 교정 중',terms_verify:'용어 검증 중',language_check:'번역 어휘 검사 중',language_verify:'번역 어휘 검증 중',export:'결과 저장 중',convert:'파일 변환 중'};
function link(parent,url,text){
 const a=document.createElement('a');a.href=url;a.textContent=text;el(parent).append(a)
}
async function read(url){
 const response=await fetch(url,{cache:'no-store'});
 if(!response.ok)throw Error(await response.text());
 return response.json();
}
function showTask(task){
 const d=task.document, running=task.status==='running', done=task.finished;
 const title={translate:'번역',summarize:'요약',compare:'비교'}[d.kind]||'문서 작업';
 el('task').hidden=false;
 el('task-title').textContent=title;
 el('next').textContent=done?(task.status==='needs_review'?'완료 · 확인 필요':'완료'):
   running?(phases[d.phase]||'진행 중'):task.status==='needs_review'?'작업 중단 · 확인 필요':labels[task.status]||task.status;
 el('task-progress').max=Math.max(1,d.total);el('task-progress').value=d.completed;
 el('counts').textContent=d.completed+' / '+d.total+'구간 완료';
 const detail=[];
 if(!done && d.active_units?.length)detail.push('구간 '+d.active_units.join(', '));
 if(!done && d.current_chapter)detail.push(d.current_chapter);
 if(d.terms_total)detail.push('용어 '+d.terms_checked+' / '+d.terms_total);
 if(d.language_total)detail.push('어휘 '+d.language_checked+' / '+d.language_total);
 el('detail').textContent=detail.join(' · ');
 el('task-error').textContent=d.error||'';
 el('task-pause').hidden=done||!running;
 el('task-resume').hidden=done||running||task.status==='canceled';
 el('task-resume').textContent=d.budget_reached?'한도 연장 후 재개':'재개';
 el('task-resume').dataset.extend=d.budget_reached?'1':'0';
 el('results').replaceChildren();
 for(const [format,url] of Object.entries(task.outputs||{}))link('results',url,format.toUpperCase()+' 결과 다운로드');
 for(const [format,url] of Object.entries(task.draft_outputs||{}))if(!task.outputs?.[format])link('results',url,format.toUpperCase()+' 초안 다운로드');
}
let polling=false,acting=false,taskPath='';
async function update(){
 if(polling||acting)return;
 polling=true;
 try{
  const job=await read(extraction+location.search);
  if(acting)return;
  el('status').textContent=labels[job.status]||job.status;
  if(job.total_pages){el('progress').max=job.total_pages;el('progress').value=job.completed_pages}else el('progress').removeAttribute('value');
  el('pages').textContent=job.total_pages?job.completed_pages+' / '+job.total_pages+'쪽':'';
  el('error').textContent=job.error||'';
  const terminal=['completed','canceled'].includes(job.status);
  el('extraction-actions').hidden=terminal;
  el('pause').disabled=terminal||job.status==='paused';el('resume').disabled=terminal||!['paused','failed'].includes(job.status);el('cancel').disabled=terminal;
  el('downloads').replaceChildren();
  if(job.zip_url)link('downloads',job.zip_url,'원본·추출 결과 ZIP 다운로드');
  el('task').hidden=!job.document_run_id;
  if(job.document_run_id){
   taskPath='/api/document-tasks/'+encodeURIComponent(job.document_run_id);
   const query=new URLSearchParams(location.search);query.set('progress','1');
   const task=await read(taskPath+'?'+query);
   if(!acting)showTask(task)
  }
 }catch(error){el('error').textContent=error.message}finally{polling=false}
}
async function act(path,action,body){
 if(acting||!path)return;
 acting=true;el('action-error').textContent='';
 try{
  const response=await fetch(path+'/'+action+location.search,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!response.ok)throw Error(await response.text())
 }catch(error){el('action-error').textContent=error.message}finally{acting=false;update()}
}
for(const action of ['pause','resume','cancel'])el(action).onclick=()=>act(extraction,action,{});
el('task-pause').onclick=()=>act(taskPath,'pause',{});
el('task-resume').onclick=()=>act(taskPath,'resume',el('task-resume').dataset.extend==='1'?{extend_budget:true}:{});
update();setInterval(update,2000);
</script></html>`
