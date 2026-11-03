"""Repeated warm-page latency, separate from first-pass accuracy measurements."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import statistics
from PIL import Image
from document_digitizer.gpu_inference import GPURecognizer


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--corpus',required=True);p.add_argument('--output',required=True)
    p.add_argument('--repeats',type=int,default=5);p.add_argument('--structured',action='store_true');p.add_argument('--pipeline',choices=['native','layout'],default='native');a=p.parse_args()
    if a.repeats<2:raise ValueError('need at least two repeats')
    model_specs=json.loads(Path(__file__).with_name('model_inventory.json').read_text())
    model=GPURecognizer(next(s for s in model_specs if s['repo']==a.repo))
    try:measure(model,a.corpus,a.output,a.repeats,a.structured,a.pipeline,only_if_selected=False)
    finally:model.close()


def measure(model,corpus_path,output,repeats=5,structured=False,pipeline='native',only_if_selected=True):
    if only_if_selected:
        path=Path(__file__).with_name('selection.json')
        selection=json.loads(path.read_text()) if path.exists() else {}
        selected={selection.get(k,{}).get('repo') for k in ('default','fallback')}
        if model.repo not in selected:
            print(json.dumps({'event':'warm_repeats_deferred','repo':model.repo,'reason':'Repeated-input measurements are reserved for selected production profiles; resident-model corpus timings are already retained.'}),flush=True)
            return None
    root=Path(corpus_path).parent;corpus=json.loads(Path(corpus_path).read_text())
    cases=[c for c in corpus['cases'] if c['id'] in ('spice-page20','mdp-ko-1')]
    result={'runtime':model.metadata,'corpus_fingerprint':corpus['fingerprint'],'mode':{'structured':structured,'pipeline':pipeline},'cases':[]}
    for case in cases:
        image=Image.open(root/case['image']).convert('RGB');rows=[]
        for trial in range(repeats+1):
            if pipeline=='layout':prediction=model.infer_page_regions(image,max_new_tokens=8192,timeout=300)
            else:prediction=model.infer(image,kind='page',structured=structured,max_new_tokens=8192,timeout=300)
            row=asdict(prediction);row['raw_sha256']=hashlib.sha256(row.pop('raw').encode()).hexdigest();row.pop('regions',None)
            rows.append(row)
        timings=[r['seconds'] for r in rows[1:]]
        result['cases'].append({'id':case['id'],'warmup':rows[0],'repeats':rows[1:],'p50_seconds':statistics.median(timings),'p95_seconds':sorted(timings)[math.ceil(.95*len(timings))-1],
            'all_completed':all(not r['truncated'] and not r['timed_out'] for r in rows),'deterministic_text':len({r['raw_sha256'] for r in rows})==1})
        print(json.dumps({'repo':model.repo,**{k:v for k,v in result['cases'][-1].items() if k not in ('warmup','repeats')}},ensure_ascii=False),flush=True)
        Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result

if __name__=='__main__':main()
