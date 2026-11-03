"""Sequential isolated GPU evaluation; never changes or restarts application services."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,default=Path.cwd());p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--page-tokens',type=int,default=0);p.add_argument('--page-timeout',type=int,default=0);p.add_argument('--structured',action='store_true');p.add_argument('--pipeline',choices=['native','layout'],default='native');p.add_argument('--split',default='all');p.add_argument('--suffix',default='');p.add_argument('--legacy-image',default='sparktalk-document-digitizer:gpu-legacy');p.add_argument('--only',default='');p.add_argument('--image',default='sparktalk-document-digitizer:gpu-qualified');p.add_argument('--wait-container',default='');p.add_argument('--skip',default='');p.add_argument('--ids',default='');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    root=a.workspace.resolve();out=root/'.cache/dgx-ocr-comparison';bench=Path('util/document_digitizer/benchmarks/dgx_spark')
    if a.wait_container:subprocess.run(['docker','wait',a.wait_container],check=False)
    inventory=json.loads((root/bench/'model_inventory.json').read_text())
    for index,spec in enumerate(inventory):
        if spec['repo'] in a.skip.split(',') or (a.only and spec['repo'] not in a.only.split(',')):continue
        slug=spec['repo'].replace('/','--');name='dgx-ocr-eval-'+str(index)
        result=f'.cache/dgx-ocr-comparison/results/{slug}'+('-smoke' if a.smoke else '')+a.suffix+'.jsonl'
        command=['docker','run','--rm','--name',name,'--gpus','all','--network','none','--shm-size','2g','--memory','40g',
          '-e','HF_HOME=/runtime/hf','-e','HF_HUB_CACHE=/models/hub','-e','HF_MODULES_CACHE=/runtime/modules','-e','HF_HUB_OFFLINE=1',
          '-e','PYTHONPATH=/work/util/document_digitizer','-e','TRITON_CACHE_DIR=/runtime/triton',
          '-v',str(a.cache.resolve())+':/models:ro','-v',str(root)+':/work','-v',str(out/'runtime-cache')+':/runtime','-w','/work',a.legacy_image if spec['repo'] in ('XingChen-AGI/TeleOCR','rednote-hilab/dots.mocr') else a.image,
          'python',str(bench/'run_model.py'),'--repo',spec['repo'],'--corpus','.cache/dgx-ocr-comparison/corpus/manifest.json','--output',result]
        ids=a.ids or ('synthetic-ko-clean,spice-page20,synthetic-formula-fraction' if a.smoke else '')
        if ids:command+=['--ids',ids]
        if a.structured:command+=['--structured']
        command+=['--pipeline',a.pipeline,'--split',a.split,'--page-tokens',str(a.page_tokens),'--page-timeout',str(a.page_timeout)]
        print(json.dumps({'event':'start','repo':spec['repo'],'command':command}),flush=True)
        with (out/(slug+('-smoke' if a.smoke else '')+a.suffix+'.log')).open('w') as log:
            completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        print(json.dumps({'event':'finished','repo':spec['repo'],'exit_code':completed.returncode}),flush=True)

if __name__=='__main__':main()
