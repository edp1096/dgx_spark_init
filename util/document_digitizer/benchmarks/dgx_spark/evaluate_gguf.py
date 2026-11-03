"""Compare GGUF with existing BF16 measurements, never treating BF16 as truth."""
import argparse
import json
import struct
from document_digitizer.unlimited_format import parse_pages
from pathlib import Path
from metrics import score, plain, normalized, cer


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',default='.');a=p.parse_args()
    root=Path(a.workspace);work=root/'.cache/dgx-ocr-comparison';bench=root/'util/document_digitizer/benchmarks/dgx_spark'
    comparison=json.loads((work/'comparison-gguf.json').read_text())
    manifest=json.loads((work/'corpus/manifest.json').read_text());cases={c['id']:c for c in manifest['cases']}
    modelkeys=['baidu--Unlimited-OCR-2-bf16','AtomicChat--Unlimited-OCR-2-GGUF-q8']
    selected={k:comparison['models'][k] for k in modelkeys}
    for k,v in selected.items():
        if not v['complete'] or v['all']['cases']!=60:raise ValueError('incomplete model run '+k)
    rows={k:{r['id']:r for r in v['case_metrics']} for k,v in selected.items()}
    paired=[]
    for cid in cases:
        b=rows[modelkeys[0]][cid];q=rows[modelkeys[1]][cid]
        bm=b['metrics'].get('normalized');qm=q['metrics'].get('normalized')
        if bm and qm:paired.append({'id':cid,'bf16_cer':bm['cer'],'q8_cer':qm['cer'],'q8_minus_bf16':qm['cer']-bm['cer']})
    multi=[]
    for line in (work/'unlimited-gguf-multipage.jsonl').read_text().splitlines():
        row=json.loads(line);response=row.pop('response',{});raw=(response.get('choices') or [{}])[0].get('message',{}).get('content','')
        pages=raw.split('<PAGE>')[1:];row['page_metrics']=[]
        if 'structure_error' in row:row['initial_parser_error']=row.pop('structure_error')
        paths=([work/'corpus'/cases[cid]['image'] for cid in row['case_ids']] if row['case_ids'] else
               [work/'gguf-consecutive-pages'/Path(path).name for path in row['source_images']])
        try:
            sizes=[struct.unpack('>II',path.read_bytes()[16:24]) for path in paths]
            row['parsed_block_counts']=[len(b) for b in parse_pages(raw,sizes)]
            row['structure_status']='ok'
        except ValueError as exc:row.update(structure_status='invalid',structure_error=str(exc))
        for index,cid in enumerate(row['case_ids']):
            text=pages[index] if index<len(pages) else ''
            metrics=score(cases[cid],{'status':row['status'],'prediction':{'raw':'<PAGE>'+text}})
            # Wrong-page best matches detect reordering in the controlled unique-page fixture.
            candidates=[other for other in row['case_ids'] if cases[other]['kind']==cases[cid]['kind']]
            distances=[(cer(plain(cases[other]['reference']),plain('<PAGE>'+text),normalized) or {}).get('cer',999) for other in candidates]
            best=candidates[min(range(len(distances)),key=distances.__getitem__)] if cases[cid]['kind']!='formula' else None
            row['page_metrics'].append({'expected':cid,'best_reference_match':best,'metrics':metrics})
        multi.append(row)
    gpu=[json.loads(s) for s in (work/'unlimited-gguf-gpu-memory.jsonl').read_text().splitlines()]
    mem=[json.loads(s) for s in (work/'unlimited-gguf-memory.jsonl').read_text().splitlines()]
    result={'status':'evaluated','scope':'llama.cpp Q8 evaluation only; SGLang cancelled by user; no application deployment',
      'corpus_fingerprint':manifest['fingerprint'],'models':selected,
      'paired_cer':{'better':sum(r['q8_minus_bf16'] < -1e-9 for r in paired),'equal':sum(abs(r['q8_minus_bf16'])<=1e-9 for r in paired),
                    'worse':sum(r['q8_minus_bf16']>1e-9 for r in paired),'largest_regressions':sorted(paired,key=lambda r:-r['q8_minus_bf16'])[:10]},
      'multipage':multi,
      'memory':{'scope':'sampled across isolated single/multi-page qualification attempts', 'sampled_nvidia_smi_peak_mib':max(float(s.rsplit(',',1)[1]) for r in gpu for s in r['rows']),
                'sampled_process_rss_peak_bytes':max(r['VmRSS'] for r in mem),
                'sampled_process_hwm_bytes':max(r['VmHWM'] for r in mem),
                'warning':'GB10 unified memory: GPU, RSS and cgroup numbers overlap and must not be added. Sampling is not a guaranteed peak. BF16 PyTorch allocated/reserved figures use a different accounting method.'},
      'visual_audit':json.loads((bench/'gguf_visual_audit.json').read_text()),
      'warm_latency':[{k:v for k,v in r.items() if k!='response'} for r in json.loads((work/'unlimited-gguf-warm.json').read_text())],
      'files':json.loads((work/'unlimited-gguf-files.json').read_text()),
      'command':json.loads((work/'unlimited-gguf-command.json').read_text()),
      'limitations':['Common 60-case frozen corpus is a small qualification sample, not population accuracy.',
        'BF16 is another candidate, not reference truth; all CER compares with the frozen independent references.',
        'First-pass timing includes processing overhead; BF16 cold/JIT effects differ. Repeated Q8 timings are reported separately.',
        'llama.cpp uses dense attention with routing mask and single sequence; long-document speed cannot be inferred from short-page results.',
        'The vision graph falls back for unsupported CUDA operators; this run is not fully GPU-native.',
        'Multi-page base resolution differs from single-page gundam cropping; compare these modes separately.',
        'Visual audit cases and native-PDF proxies are separate from independent reference cases.']}
    (bench/'gguf_evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('paired_cer','memory')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
