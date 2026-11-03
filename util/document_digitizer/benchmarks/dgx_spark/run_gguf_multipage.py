"""Bounded multi-page checks; known references stay distinct from visual audit pages."""
import argparse
import json
from pathlib import Path
import struct
import time
from run_gguf import request_pages
from document_digitizer.unlimited_format import parse_pages


def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True);p.add_argument('--output',required=True)
    p.add_argument('--url',default='http://127.0.0.1:18943');p.add_argument('--real-images',default='')
    a=p.parse_args();source=Path(a.corpus);m=json.loads(source.read_text());out=Path(a.output)
    if out.exists():raise ValueError('preserve previous results')
    cases={c['id']:c for c in m['cases']}
    ids=['synthetic-ko-clean','synthetic-ja-clean','synthetic-zh-clean','synthetic-zh-hant',
         'synthetic-fr-de-accents','synthetic-mixed-clean','synthetic-numeric-confusions','synthetic-en-small',
         'synthetic-formula-fraction','synthetic-table-simple','synthetic-ko-blur','synthetic-mixed-skew',
         'synthetic-formula-polynomial','synthetic-table-merged','synthetic-ja-vertical','synthetic-en-clipped']
    batches=[('controlled-'+str(n),ids[:n],[source.parent/cases[i]['image'] for i in ids[:n]]) for n in (1,3,8,16)]
    if a.real_images:
        paths=sorted(Path(a.real_images).glob('*.png'))
        batches += [('real-consecutive-'+str(n),[],paths[:n]) for n in (3,8)]
    for label,selected,paths in batches:
        row={'id':label,'mode':'multi_base','expected_pages':len(paths),'case_ids':selected,
             'source_images':[str(x) for x in paths],'scoring':'independent_reference' if selected else 'visual_audit_only'}
        started=time.monotonic()
        try:
            response=request_pages(a.url,paths,24000,360)
            raw=response['choices'][0]['message']['content'];row['response']=response
            row['output_pages']=raw.count('<PAGE>')
            row['status']='ok' if response['choices'][0]['finish_reason']=='stop' and row['output_pages']==len(paths) else 'truncated'
            sizes=[struct.unpack('>II',path.read_bytes()[16:24]) for path in paths]
            try:row['block_counts']=[len(b) for b in parse_pages(raw,sizes)]
            except ValueError as exc:row['structure_error']=str(exc)
        except Exception as exc:row.update(status='error',error=repr(exc))
        row['seconds']=time.monotonic()-started
        with out.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k not in ('response','source_images')}),flush=True)
        if row['status']=='error':break


if __name__=='__main__':main()
