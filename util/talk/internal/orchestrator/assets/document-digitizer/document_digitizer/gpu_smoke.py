import argparse
from dataclasses import asdict
import json
from pathlib import Path
from PIL import Image
from .gpu_inference import GPURecognizer


def main():
    p=argparse.ArgumentParser();p.add_argument('--inventory',required=True);p.add_argument('--repo',required=True);p.add_argument('--image',required=True);p.add_argument('--output',required=True);p.add_argument('--tokens',type=int,default=1024);p.add_argument('--structured',action='store_true');p.add_argument('--attention',default='sdpa');a=p.parse_args()
    spec=next(x for x in json.loads(Path(a.inventory).read_text()) if x['repo']==a.repo)
    model=GPURecognizer(spec,attention=a.attention)
    try:
        result=model.infer(Image.open(a.image),max_new_tokens=a.tokens,structured=a.structured)
        out={'runtime':model.metadata,'prediction':asdict(result)}
        Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(out,ensure_ascii=False,indent=2))
        print(json.dumps({**model.metadata,'seconds':result.seconds,'tokens':result.generated_tokens,'truncated':result.truncated,'timed_out':result.timed_out,'preview':result.raw[:300]},ensure_ascii=False),flush=True)
    finally:model.close()

if __name__=='__main__':main()
