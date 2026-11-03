"""Run a pinned candidate against a frozen corpus; retain failures and raw output."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import traceback
from PIL import Image
from document_digitizer.gpu_inference import GPURecognizer, ADAPTER_FINGERPRINT


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True);p.add_argument('--corpus',required=True);p.add_argument('--output',required=True)
    p.add_argument('--inventory',default=str(Path(__file__).with_name('model_inventory.json')))
    p.add_argument('--page-tokens',type=int,default=0);p.add_argument('--page-timeout',type=int,default=0);p.add_argument('--warm-repeats',type=int,default=0);p.add_argument('--structured',action='store_true');p.add_argument('--pipeline',choices=['native','layout'],default='native');p.add_argument('--ids',default='');p.add_argument('--split',default='all');a=p.parse_args()
    manifest=json.loads(Path(a.corpus).read_text());root=Path(a.corpus).parent
    cases=[c for c in manifest['cases'] if (not a.ids or c['id'] in a.ids.split(',')) and (a.split=='all' or c['split']==a.split)]
    spec=next(s for s in json.loads(Path(a.inventory).read_text()) if s['repo']==a.repo)
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    done=set()
    if output.exists():
        for line in output.read_text().splitlines():
            row=json.loads(line)
            if row['corpus_fingerprint']!=manifest['fingerprint']:raise ValueError('corpus changed; use a new output')
            if row['revision']!=spec['revision']:raise ValueError('model changed; use a new output')
            if row.get('adapter_sha256')!=ADAPTER_FINGERPRINT:raise ValueError('adapter changed; use a new output')
            if row.get('evaluation_mode',{'structured_pages':False,'pipeline':'native','page_tokens':0,'page_timeout':0})!={'structured_pages':a.structured,'pipeline':a.pipeline,'page_tokens':a.page_tokens,'page_timeout':a.page_timeout}:raise ValueError('evaluation mode changed; use a new output')
            done.add(row['id'])
    mode={'structured_pages':a.structured,'pipeline':a.pipeline,'page_tokens':a.page_tokens,'page_timeout':a.page_timeout}
    model=None;load_error=None
    try:model=GPURecognizer(spec)
    except Exception:load_error=traceback.format_exc()
    try:
        for case in cases:
            if case['id'] in done:continue
            row={'evaluation_mode':mode,'adapter_sha256':ADAPTER_FINGERPRINT,'id':case['id'],'repo':a.repo,'revision':spec['revision'],'corpus_fingerprint':manifest['fingerprint'],'split':case['split'],'group':case['group'],'language':case['language'],'kind':case['kind']}
            started=time.monotonic()
            try:
                if load_error:raise RuntimeError(load_error)
                path=root/case['image']
                if hashlib.sha256(path.read_bytes()).hexdigest()!=case['image_sha256']:raise ValueError('image hash mismatch')
                tokens=a.page_tokens if case['kind']=='page' and a.page_tokens else case['max_new_tokens']
                timeout=a.page_timeout if case['kind']=='page' and a.page_timeout else case['timeout_seconds']
                if a.pipeline=='layout' and case['kind']=='page':
                    result=model.infer_page_regions(Image.open(path).convert('RGB'),max_new_tokens=tokens,timeout=timeout)
                else:
                    result=model.infer(Image.open(path),kind=case['kind'],structured=a.structured and case['kind']=='page',max_new_tokens=tokens,timeout=timeout)
                row.update(status='timeout' if result.timed_out else 'truncated' if result.truncated else 'ok',prediction=asdict(result),runtime=model.metadata)
            except Exception:row.update(status='error',error=traceback.format_exc())
            row['wall_seconds']=time.monotonic()-started
            row['process_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            row['host_meminfo']={k:int(v.split()[0])*1024 for k,v in (s.split(':',1) for s in Path('/proc/meminfo').read_text().splitlines()) if k in ('MemAvailable','MemTotal')}
            with output.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
            print(json.dumps({k:row[k] for k in ('id','repo','status','wall_seconds')},ensure_ascii=False),flush=True)
        if model and not a.ids and a.split=='all' and a.warm_repeats>=2:
            from warm_latency import measure
            measure(model,a.corpus,output.with_suffix('.warm.json'),a.warm_repeats,a.structured,a.pipeline)
    finally:
        if model:model.close()

if __name__=='__main__':main()
