"""Evaluate the native Unlimited backend against the existing frozen references."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import time
import traceback
from PIL import Image
from document_digitizer.unlimited_inference import UnlimitedRecognizer


def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True);p.add_argument('--output',required=True);p.add_argument('--ids',default='');a=p.parse_args()
    source=Path(a.corpus);manifest=json.loads(source.read_text());model=UnlimitedRecognizer()
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise ValueError('output exists; preserve previous measurements')
    try:
        for case in manifest['cases']:
            if a.ids and case['id'] not in a.ids.split(','):continue
            row={k:case[k] for k in ('id','split','group','language','kind')}
            row.update(repo=model.repo,revision=model.revision,corpus_fingerprint=manifest['fingerprint'],runtime=model.metadata)
            start=time.monotonic()
            try:
                result=model.infer(Image.open(source.parent/case['image']),max_new_tokens=case['max_new_tokens'],timeout=case['timeout_seconds'])
                row.update(prediction=asdict(result),status='timeout' if result.timed_out else 'truncated' if result.truncated else 'ok')
            except Exception:row.update(status='error',error=traceback.format_exc())
            row['wall_seconds']=time.monotonic()-start;row['process_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            with output.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            print(json.dumps({k:row[k] for k in ('id','status','wall_seconds')}),flush=True)
    finally:model.close()

if __name__=='__main__':main()
