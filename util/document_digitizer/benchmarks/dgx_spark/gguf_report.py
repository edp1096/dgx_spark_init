"""Generate a compact, reviewable evaluation report from measured results."""
import html
import json
from pathlib import Path
import statistics

root=Path(__file__).parent
d=json.loads((root/'gguf_evaluation.json').read_text())
b=d['models']['baidu--Unlimited-OCR-2-bf16'];q=d['models']['AtomicChat--Unlimited-OCR-2-GGUF-q8']
e=html.escape
parts=['''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Unlimited-OCR-2: llama.cpp Q8 평가</title><style>body{font:16px/1.65 system-ui,sans-serif;max-width:1000px;margin:32px auto;padding:0 20px;color:#192531}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd5df;text-align:left;padding:8px}th{background:#edf2f7}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7f9;padding:16px}.note{padding:16px;background:#eef6ed}h1,h2{line-height:1.3}a{color:#145da0}</style>
<h1>Unlimited-OCR-2 · llama.cpp Q8 평가</h1><p>DGX Spark GB10 · 2026-10-29 · SGLang 추가 작업 중단 · 실제 배포 변경 없음</p>
<p class="note"><strong>판정: llama.cpp Q8은 실용적인 OCR 실행 후보다.</strong> 이 자료에서는 기존 native BF16보다 빠르고 본문 오류율은 비슷했다. SGLang 없이 추론할 수 있다. 다만 무검수 책 전체 변환을 보장할 정도의 정확도는 아니다.</p>
<h2>같은 자료로 비교한 결과</h2><table><tr><th>항목</th><th>native Transformers BF16</th><th>llama.cpp Q8 + F16 비전</th></tr>''']
for label,bv,qv in [('실행 완료',f"{b['all']['ok']}/60",f"{q['all']['ok']}/60"),
 ('실문서 본문 146개 문단 평균 CER',f"{b['all']['prose_block_cer_macro']*100:.2f}%",f"{q['all']['prose_block_cer_macro']*100:.2f}%"),
 ('페이지 25건 처리시간 중앙값',f"{b['partitions']['kind/page']['latency_p50_seconds']:.2f}초",f"{q['partitions']['kind/page']['latency_p50_seconds']:.2f}초"),
 ('페이지 25건 처리시간 p95',f"{b['partitions']['kind/page']['latency_p95_seconds']:.2f}초",f"{q['partitions']['kind/page']['latency_p95_seconds']:.2f}초")]:
 parts.append('<tr>'+''.join('<td>'+e(x)+'</td>' for x in (label,bv,qv))+'</tr>')
parts.append('''</table><p>CER은 원문 대비 문자 편집 오류율로 낮을수록 좋다. 문단별 대조는 중복·순서 문제를 모두 검출하지 못하므로 전체 페이지 점수와 별도로 보존했다. 60건에는 실문서·부분 영역·합성·PDF 내장 텍스트 대조·시각 검수 자료가 포함된다. 위 정확도는 독립 주석이 있는 실문서 본문에 한정한다. 속도는 첫 비교 실행의 전처리 포함 측정이며 서로 다른 초기 커널 준비 비용이 포함될 수 있다.</p>
<h2>반복 실행과 여러 페이지 입력</h2><table><tr><th>자료</th><th>측정값</th><th>확인 범위</th></tr>''')
for cid in ('synthetic-ko-clean','spice-page20','mdp-en-1'):
 values=[r['seconds'] for r in d['warm_latency'] if r['id']==cid]
 parts.append(f'<tr><td>{e(cid)} · 3회 반복</td><td>{statistics.median(values):.2f}초 중앙값</td><td>입력 캐시 비활성화, 모델 상주</td></tr>')
for r in d['multipage']:
 parts.append(f"<tr><td>{e(r['id'])}</td><td>{r['seconds']:.2f}초</td><td>{r.get('output_pages',0)}/{r['expected_pages']} 페이지 표식 · 구조 파싱 {e(r['structure_status'])}</td></tr>")
parts.append('''</table><p>혼합 자료의 문자 페이지는 대응 원문을 같은 순서로 찾았다. 수식은 텍스트 유사도로 페이지를 식별하지 않고 별도 수식 점수로 확인했다. 실제 스캔은 출력 페이지 수·구조를 검사했고, 전체 본문을 사람이 교정한 결과는 아니다. 여러 페이지는 1024 전역 보기(base), 단일 페이지는 타일 보기(gundam)로 입력 전처리가 다르다. 16쪽 완료를 수백 쪽 무제한 입력 보장으로 확대하지 않는다.</p>''')
parts.append(f"<p>Q8와 프로젝터 파일 합계: {sum(f['bytes'] for f in d['files'])/1024**3:.2f} GiB. 시험 중 nvidia-smi 관측 최대: {d['memory']['sampled_nvidia_smi_peak_mib']/1024:.2f} GiB. GB10 공유 메모리이므로 GPU·RSS·컨테이너 메모리를 합산하지 않는다. 샘플링 수치이며 BF16의 PyTorch allocator 수치와 직접 비교하지 않는다.</p>")
parts.append('''<h2>확인한 오류와 필요한 설정</h2><ul>
<li><code>--special</code>이 필수다. 기본 설정은 특수 토큰인 <code>&lt;tr&gt;</code>, <code>&lt;td&gt;</code>를 숨겨 표를 손상시킨다. 수정 후 중국어 원본 표의 32개 셀 및 병합 구조, 합성 표 2건이 기준과 일치했다.</li>
<li>출력의 종료 토큰은 제거하되 표 태그와 제목 수준 <code>&lt;LEVEL1&gt;</code>은 구조로 해석해야 한다. 초기 파서 오류를 수정했고, 같은 원시 출력을 다시 집계했다.</li>
<li>원문 “찾을 수 없습니다”를 BF16과 Q8 모두 “찾을 수 있습니다”로 읽었다. 모델 간 유사성은 정답의 증거가 아니다.</li>
<li>SPICE 수식 4.8의 분자·분모·번호는 확인한 페이지에서 유지됐다. 그림은 이미지 영역으로 검출되며 그림 내부 문자가 모두 편집 가능한 텍스트로 추출되는 것은 아니다.</li>
<li>혼합 언어 자료의 큰 문자열 CER 일부는 LaTeX 단위 표현 차이였다. 이 점수를 그대로 의미 오류 비율로 해석하면 안 된다.</li>
<li>패치의 DASH는 dense attention에 마스크를 적용한다. 장문에서 희소 연산 가속을 보장하지 않으며, 비전 연산 일부는 CPU로 넘어간다. 서버는 단일 슬롯(<code>-np 1</code>)으로 측정했다.</li>
</ul><p>운용 후보는 페이지별 처리 또는 작은 묶음, 체크포인트 저장, 원본 그림·수식 보존, 검수 상태 표시를 갖춘 구성이다. 이번 범위는 실행·비교 평가이며 Talk 기본 엔진 전환이나 전체 책 GPU 연동 완료를 의미하지 않는다.</p>
<h2>재현 자료</h2><p><a href="gguf_evaluation.json">전체 지표·모델 해시·실행 명령 JSON</a> · <a href="gguf_visual_audit.json">시각 대조 기록</a> · <a href="run_gguf.py">단일 페이지 평가 코드</a> · <a href="run_gguf_multipage.py">여러 페이지 평가 코드</a></p><p>llama.cpp b11913 / 7aca0d2ea8d92b56911233b822db01f9fbb1ae50 + RX5950XT 패치 c2c2db75c9759a4caa32ea156d2be85111174191. 모델 revision과 파일 SHA-256은 JSON에 보존했다. 원시 출력·서버 로그·수정 전 실패 시도는 작업 공간의 .cache/dgx-ocr-comparison에 보존했다.</p></html>''')
(root/'gguf_evaluation.html').write_text('\n'.join(parts))
