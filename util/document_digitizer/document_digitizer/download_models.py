"""Download exact OCR revisions; never download during an extraction request."""
import argparse
import json
from pathlib import Path
from .gpu_layout import LAYOUT_SPEC


def main():
    from huggingface_hub import snapshot_download
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--cache',required=True);p.add_argument('--layout',action='store_true');a=p.parse_args()
    from .llama_inference import SPEC
    if a.repo==SPEC['repo']:
        from .store import digest_file
        path=Path(snapshot_download(SPEC['repo'],revision=SPEC['revision'],cache_dir=a.cache,allow_patterns=[f['name'] for f in SPEC['files']]))
        for item in SPEC['files']:
            if digest_file(path/item['name'])!=item['sha256']:raise ValueError('downloaded model hash mismatch: '+item['name'])
        print(json.dumps({'repo':SPEC['repo'],'revision':SPEC['revision'],'path':str(path)}),flush=True)
        return
    inventory=json.loads(Path(__file__).with_name('gpu_models.json').read_text())
    spec=next((s for s in inventory if s['repo']==a.repo),None)
    if spec is None:raise SystemExit('model is not in the pinned manifest')
    for model in [spec]+([LAYOUT_SPEC] if a.layout else []):
        path=snapshot_download(model['repo'],revision=model['revision'],cache_dir=a.cache,
              allow_patterns=['*.json','*.safetensors','*.py','*.txt','*.jinja','*.model','*.tiktoken','LICENSE*','README.md','prompts/*'])
        print(json.dumps({'repo':model['repo'],'revision':model['revision'],'path':path}),flush=True)

if __name__=='__main__':main()
