"""Audit-friendly metrics, partitioned by split and reference provenance."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
from metrics import score, real_table_metrics


def quantile(values,q):
    values=sorted(values)
    return values[min(len(values)-1,math.ceil(len(values)*q)-1)] if values else None


def measured_peak(values, scale):
    values=list(values)
    return max(values)/scale if values else None


def aggregate(rows):
    scored=[r for r in rows if r['metrics'].get('normalized')]
    allchars=sum(r['metrics']['normalized']['reference_chars'] for r in scored)
    edits=sum(r['metrics']['normalized']['cer']*r['metrics']['normalized']['reference_chars'] for r in scored)
    times=[r['prediction']['seconds'] for r in rows if r.get('prediction')]
    prose=[b for r in rows for b in r['metrics'].get('prose_blocks',[])]
    return {'cases':len(rows),'ok':sum(r['status']=='ok' for r in rows),'failures':sum(r['status']!='ok' for r in rows),
      'prose_blocks':len(prose),'prose_block_cer_macro':statistics.mean(b['cer'] for b in prose) if prose else None,
      'prose_blocks_over_20pct':sum(b['cer']>.2 for b in prose),
      'scored_cases':len(scored),'normalized_cer_macro':statistics.mean(r['metrics']['normalized']['cer'] for r in scored) if scored else None,
      'normalized_cer_micro':edits/allchars if allchars else None,
      'strict_cer_macro':statistics.mean(r['metrics']['strict']['cer'] for r in scored) if scored else None,
      'quality_pass_5pct':sum(r['metrics'].get('quality_pass',False) for r in scored),
      'inference_seconds_total':sum(times),'cases_per_second':len(times)/sum(times) if times and sum(times) else None,
      'load_seconds':next((r['runtime']['load_seconds'] for r in rows if 'runtime' in r),None),
      'latency_p50_seconds':quantile(times,.5),'latency_p95_seconds':quantile(times,.95),
      'cuda_peak_allocated_gib':measured_peak((r['prediction']['cuda_allocated_peak'] for r in rows if 'cuda_allocated_peak' in r.get('prediction',{})),1024**3),
      'cuda_peak_reserved_gib':measured_peak((r['prediction']['cuda_reserved_peak'] for r in rows if 'cuda_reserved_peak' in r.get('prediction',{})),1024**3),
      'process_peak_rss_gib':measured_peak((r['process_peak_rss_kib'] for r in rows if 'process_peak_rss_kib' in r),1024**2)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True);p.add_argument('--results',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    corpus=json.loads(Path(a.corpus).read_text());cases={c['id']:c for c in corpus['cases']};models={}
    structure_path=Path(a.corpus).with_name('structure_references.json')
    structures=json.loads(structure_path.read_text()) if structure_path.exists() else {'cases':{}}
    if structures.get('corpus_fingerprint',corpus['fingerprint'])!=corpus['fingerprint']:raise ValueError('structure reference mismatch')
    for path in sorted(Path(a.results).glob('*.jsonl')):
        if '-smoke' in path.name or path.name=='ovis3.jsonl':continue
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        if not rows:continue
        if any(r['corpus_fingerprint']!=corpus['fingerprint'] for r in rows):raise ValueError('mixed corpus fingerprints')
        for index,r in enumerate(rows):
            r['first_inference']=index==0
            r['metrics']=score(cases[r['id']],r)
            if r['id'] in structures['cases']:r['metrics']['publisher_tables']=real_table_metrics(structures['cases'][r['id']],r)
        partitions=defaultdict(list)
        for r in rows:
            partitions[r['split']+'/'+r['group']].append(r)
            partitions[r['split']+'/language/'+r['language']].append(r)
            partitions['kind/'+r['kind']].append(r)
            if r['kind']=='page' and not r['first_inference']:partitions['resident_model/page'].append(r)
        models[path.stem]={'repo':rows[0]['repo'],'revision':rows[0]['revision'],'complete':len({r['id'] for r in rows})==len(cases),
           'all':aggregate(rows),'partitions':{k:aggregate(v) for k,v in partitions.items()},
           'case_metrics':[{k:r[k] for k in ('id','status','split','group','language','metrics')} for r in rows]}
    out={'corpus_fingerprint':corpus['fingerprint'],'structure_reference_policy':structures.get('policy'),'models':models,
      'notes':['Resident-model page timings exclude the first inference in each process. Repeated-input timings are measured separately for selected production profiles.','CER is text edit distance, not semantic or formula equivalence.','Public annotations, synthetic fixtures, native-PDF proxies and visual-only cases are separate partitions.','Every failed case remains in its partition; partial output never passes the quality gate.','Latency is end-to-end inference including preprocessing; first invocation may include kernel compilation.','No model is selected automatically from holdout results.']}
    Path(a.output).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    for name,m in models.items():print(name,json.dumps(m['all'],ensure_ascii=False))

if __name__=='__main__':main()
