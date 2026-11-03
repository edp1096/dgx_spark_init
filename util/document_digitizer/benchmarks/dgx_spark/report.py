"""Render the measured comparison into a standalone Korean review artifact."""
import argparse
import html
import json
from pathlib import Path


def esc(value):return html.escape(str(value))
def num(value,scale=1):return '—' if value is None else f'{value*scale:.2f}'


def main():
    p=argparse.ArgumentParser();p.add_argument('--comparison',required=True);p.add_argument('--selection',required=True);p.add_argument('--output',required=True);p.add_argument('--accepted',required=True);a=p.parse_args()
    comparison=json.loads(Path(a.comparison).read_text());selection=json.loads(Path(a.selection).read_text());accepted=json.loads(Path(a.accepted).read_text())
    inventory={s['repo']:s for s in json.loads(Path(__file__).with_name('model_inventory.json').read_text())}
    inventory.update({
        'baidu/Unlimited-OCR-2':{'repo':'baidu/Unlimited-OCR-2','url':'https://huggingface.co/baidu/Unlimited-OCR-2','revision':'5632329a32e103d5f1add270681e0f5c1233c6e4','license':'MIT (model card)'},
        'AtomicChat/Unlimited-OCR-2-GGUF':{'repo':'AtomicChat/Unlimited-OCR-2-GGUF','url':'https://huggingface.co/AtomicChat/Unlimited-OCR-2-GGUF','revision':'b2cda9bb25ad9dd5585194a528d66a8f2d068c54','license':'MIT (model card)'}
    })
    parts=['<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DGX Spark 문서 OCR 비교</title><style>body{font:16px/1.65 system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#17212b}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d4dce3;padding:8px;text-align:left}th{background:#eef3f7}.scroll{overflow:auto}.selected{background:#e8f5eb}.note{background:#f5f7f9;padding:16px;border-left:4px solid #607d8b}code{overflow-wrap:anywhere}details{margin:16px 0}h1,h2{line-height:1.3}a{color:#135c9e}</style><h1>DGX Spark 문서 OCR 비교</h1>']
    parts.append('<p>NVIDIA GB10 · ARM64 · BF16 및 Q8_0/F16 · GPU 모델 1개씩 실행 · 공통 자료 60건</p>')
    parts.append('<div class="note"><strong>선택 상태: '+esc(selection.get('status'))+'</strong><p>'+esc(selection.get('summary_ko',''))+'</p><p>기존 Talk 서버와 모델 서버를 재시작하거나 배포 구성을 적용하지 않았다. 아래 구성은 검증 후 사용할 배포 입력이다.</p></div>')
    for split,title in [('calibration','선정용 자료'),('holdout','분리된 확인용 자료')]:
        parts.append('<h2>'+title+'</h2><div class="scroll"><table><tr><th>모델</th><th>실행 완료</th><th>실문서 문단 CER</th><th>실영역 CER</th><th>페이지 첫 실행 p50 / p95 (초)</th><th>관측 CUDA 할당 피크 (GiB)</th><th>가중치 라이선스</th></tr>')
        for repo,run in accepted.items():
            result=comparison['models'][run];stats=result['all'];part=result['partitions'];prose=part.get(split+'/real_document',{});region=part.get(split+'/real_region',{});pages=part.get('kind/page',{})
            rowclass=' class="selected"' if repo==selection.get('default',{}).get('repo') else ''
            spec=inventory[repo];url=spec['url']+'/tree/'+spec['revision']
            parts.append('<tr'+rowclass+'><td><a href="'+esc(url)+'">'+esc(repo)+'</a></td><td>'+str(stats['ok'])+'/'+str(stats['cases'])+'</td><td>'+num(prose.get('prose_block_cer_macro'),100)+'%</td><td>'+num(region.get('normalized_cer_macro'),100)+'%</td><td>'+num(pages.get('latency_p50_seconds'))+' / '+num(pages.get('latency_p95_seconds'))+'</td><td>'+num(stats.get('cuda_peak_allocated_gib'))+'</td><td>'+esc(spec['license'])+'</td></tr>')
        parts.append('</table></div>')
    parts.append('<h2>해석 범위</h2><ul><li>CER은 낮을수록 좋다. 문단 CER은 독립 주석의 본문을 비교하며, 표·LaTeX의 표현 차이와 읽기 순서는 별도 항목으로 확인한다.</li><li>첫 실행 시간에는 전처리·페이지 영역 분할·초기 커널 준비가 포함될 수 있다. 모델 적재 시간과 반복 실행 측정은 별도 JSON에 보존한다. 문서 난도가 다른 소수 사례의 측정값이며 전체 문서의 무오류를 의미하지 않는다.</li><li>GPU 피크와 프로세스 RSS는 합산할 수 없다. Qwen과의 동시 추론 성능을 측정한 결과가 아니다.</li><li>출력 잘림·시간 초과·실패한 사례는 분모에서 제외하지 않는다. 실행 환경 수정 전의 실패 기록도 별도로 남긴다.</li><li>공개 주석, 합성 자료, 사용자 스캔, PDF 내장 텍스트 대조 자료는 혼합해서 하나의 정확도로 주장하지 않는다.</li></ul>')
    parts.append('<h2>선택 구성 및 검증</h2><pre><code>'+esc(json.dumps(selection,ensure_ascii=False,indent=2))+'</code></pre>')
    for repo,run in accepted.items():
        result=comparison['models'][run]
        parts.append('<details><summary>'+esc(repo)+' 사례별 결과</summary><table><tr><th>사례</th><th>상태</th><th>정규화 CER</th><th>본문 문단 CER</th><th>표/수식</th></tr>')
        for r in result['case_metrics']:
            m=r['metrics'];structure={k:v for k,v in m.items() if k in ('publisher_tables','table_cell_accuracy','formula_exact','equation_label_present')}
            parts.append('<tr><td>'+esc(r['id'])+'</td><td>'+esc(r['status'])+'</td><td>'+num((m.get('normalized') or {}).get('cer'),100)+'%</td><td>'+num(m.get('prose_block_cer_macro'),100)+'%</td><td>'+esc(json.dumps(structure,ensure_ascii=False))+'</td></tr>')
        parts.append('</table></details>')
    parts.append('<p>자료 지문: <code>'+esc(comparison['corpus_fingerprint'])+'</code></p></html>')
    Path(a.output).write_text('\n'.join(parts))

if __name__=='__main__':main()
