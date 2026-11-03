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

const extractionPageHTML = `<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>문서 추출 진행</title>
<style>body{font:17px/1.6 system-ui;max-width:46rem;margin:3rem auto;padding:0 1.5rem;color:#202a35;background:#fafbfc}progress{width:100%;height:1.5rem}button,a{font:inherit;margin:.4rem .7rem .4rem 0}button{padding:.4rem 1rem;cursor:pointer}#error{color:#a52c25;white-space:pre-wrap}#downloads a{display:block}.note{color:#56616d}</style>
<h1>문서 추출</h1><p id="status" role="status">진행 상태를 불러오는 중입니다.</p><progress id="progress"></progress><p id="pages"></p>
<p class="note">원본 그림과 수식을 보존합니다. 인식한 글자와 수식은 원본과 대조가 필요합니다.</p>
<div><button id="pause">일시정지</button><button id="resume">재개</button><button id="cancel">취소</button></div><p id="error" role="alert"></p><div id="downloads"></div><p id="next"></p>
<script>
const api='/api'+location.pathname+location.search;
const labels={uploading:'원본 전송 중',running:'페이지 추출 중',importing:'결과 검증 및 등록 중',completed:'추출 완료',paused:'일시정지됨',pausing:'일시정지 중',canceled:'취소됨',failed:'처리 중 문제가 발생했습니다',needs_review:'처리 완료 · 검토 필요',waiting_model:'모델 대기 중'};
let busy=false;
async function update(){if(busy)return;busy=true;try{
 const response=await fetch(api);if(!response.ok)throw Error(await response.text());const job=await response.json();
 document.getElementById('status').textContent=labels[job.status]||job.status;
 const progress=document.getElementById('progress');if(job.total_pages){progress.max=job.total_pages;progress.value=job.completed_pages}else progress.removeAttribute('value');
 document.getElementById('pages').textContent=job.total_pages?job.completed_pages+' / '+job.total_pages+'쪽':'';
 document.getElementById('error').textContent=job.error||'';
 const terminal=['completed','canceled'].includes(job.status);
 document.getElementById('pause').disabled=terminal||job.status==='paused';document.getElementById('resume').disabled=terminal||!['paused','failed'].includes(job.status);document.getElementById('cancel').disabled=terminal;
 const downloads=document.getElementById('downloads');downloads.replaceChildren();
 function link(url,text){const a=document.createElement('a');a.href=url;a.textContent=text;downloads.append(a)}
 if(job.zip_url)link(job.zip_url,'원본·추출 결과 ZIP 다운로드');
 if(job.document_run_id){const r=await fetch('/api/document-tasks/'+encodeURIComponent(job.document_run_id)+location.search);if(r.ok){const task=await r.json();document.getElementById('next').textContent='후속 문서 작업: '+(labels[task.status]||task.status);for(const [format,url] of Object.entries(task.outputs||{}))link(url,format.toUpperCase()+' 결과 다운로드')}}
}catch(error){document.getElementById('error').textContent=error.message}finally{busy=false}}
for(const action of ['pause','resume','cancel'])document.getElementById(action).onclick=async()=>{if(busy)return;busy=true;try{const r=await fetch('/api'+location.pathname+'/'+action+location.search,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});if(!r.ok)throw Error(await r.text())}catch(error){document.getElementById('error').textContent=error.message}finally{busy=false;update()}};
update();setInterval(update,2000);
</script></html>`
