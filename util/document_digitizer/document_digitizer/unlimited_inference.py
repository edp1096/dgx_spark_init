"""Pinned native Unlimited-OCR-2 adapter for isolated Transformers 4.52.1."""
from collections import Counter
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
from .gpu_inference import Prediction

SPEC={'repo':'baidu/Unlimited-OCR-2','revision':'5632329a32e103d5f1add270681e0f5c1233c6e4','family':'unlimited'}


class UnlimitedRecognizer:
    def __init__(self,spec=None,cache=None):
        import torch
        from transformers import AutoModel,AutoTokenizer
        if not torch.cuda.is_available():raise RuntimeError('Unlimited OCR requires CUDA; no CPU fallback')
        self.spec=dict(spec or SPEC);self.repo=self.spec['repo'];self.revision=self.spec['revision'];self.family='unlimited'
        root=Path(cache or os.environ.get('HF_HUB_CACHE','/models/hub'));local=root/('models--'+self.repo.replace('/','--'))/'snapshots'/self.revision
        audit=json.loads(Path(__file__).with_name('unlimited_code.json').read_text())
        if audit['revision']!=self.revision:raise ValueError('unaudited Unlimited model revision')
        for name,digest in audit['files'].items():
            if hashlib.sha256((local/name).read_bytes()).hexdigest()!=digest:raise ValueError('custom code hash mismatch: '+name)
        started=time.monotonic();self.tokenizer=AutoTokenizer.from_pretrained(local,trust_remote_code=True,local_files_only=True)
        self.model=AutoModel.from_pretrained(local,trust_remote_code=True,use_safetensors=True,torch_dtype=torch.bfloat16,local_files_only=True).eval().cuda()
        if any(p.device.type!='cuda' for p in self.model.parameters()):raise RuntimeError('Unlimited model has CPU-offloaded parameters')
        torch.cuda.synchronize();self.deadline=float('inf')
        def check_deadline(module,args):
            if time.monotonic()>self.deadline:raise TimeoutError('Unlimited OCR inference deadline exceeded')
        self.hook=self.model.model.register_forward_pre_hook(check_deadline)
        self.metadata={'repo':self.repo,'revision':self.revision,'family':self.family,'backend':'native_transformers','load_seconds':time.monotonic()-started,
            'gpu':torch.cuda.get_device_name(),'capability':list(torch.cuda.get_device_capability()),'device':'cuda:0','torch':torch.__version__,
            'transformers':importlib.metadata.version('transformers'),'parameter_dtypes':dict(Counter(str(p.dtype) for p in self.model.parameters())),
            'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'custom_code_sha256':audit['files'],
            'attention':'upstream DASH sparse inference; topm=16','visualization_helper':'disabled; upstream eval-based drawing is never called'}

    def prompt(self,kind='text',structured=False):return '<PAGE><image>Multi page parsing.'

    def infer(self,image,*,kind='text',structured=False,max_new_tokens=4096,timeout=180):
        results,_=self.infer_many([image],max_new_tokens=max_new_tokens,timeout=timeout,base_mode=False)
        return results[0]

    def infer_many(self,images,*,max_new_tokens=8192,timeout=300,base_mode=True):
        import torch
        images=[image.convert('RGB') for image in images]
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.monotonic();self.deadline=started+timeout
        try:
            with torch.inference_mode():
                # Do not call upstream save_results/drawing: its coordinate helper uses eval().
                output=self.model.infer(self.tokenizer,image_file=images,save_results=False,eval_mode=True,return_dict=True,
                    crop_mode=False if base_mode else None,max_new_tokens=max_new_tokens,max_length=131072,
                    temperature=0.0,page_count_guard=True,max_page_tokens=4096,no_repeat_ngram_size=0,dash_topm=16)
            torch.cuda.synchronize();elapsed=time.monotonic()-started
            truncated=output['finish_reason']!='stop' or output['num_pages_out']!=len(images) or bool(output['text'].split('<PAGE>',1)[0].strip())
            page_id=self.tokenizer.convert_tokens_to_ids('<PAGE>');boundaries=[i for i,t in enumerate(output['token_ids']) if t==page_id]+[len(output['token_ids'])]
            # Upstream page guard can force the next page/EOS at its per-page cap.
            cap_hit=any(b-a>=4096 for a,b in zip(boundaries,boundaries[1:]))
            common={'elapsed_seconds':elapsed,'finish_reason':output['finish_reason'],'page_count':output['num_pages_out'],'expected_pages':len(images),
                    'prefill_seconds':output.get('prefill_time'),'total_generated_tokens':len(output['token_ids']),'total_input_tokens':len(output['prompt_token_ids']),
                    'truncated':truncated or cap_hit,'timed_out':elapsed>timeout,'cuda_allocated_peak':torch.cuda.max_memory_allocated(),
                    'cuda_reserved_peak':torch.cuda.max_memory_reserved(),'raw':output['text'],'base_mode':base_mode}
            page_text=output['text'].split('<PAGE>')[1:]
            predictions=[]
            for i,image in enumerate(images):
                raw=output['text'] if len(images)==1 else ('<PAGE>'+page_text[i] if i<len(page_text) else '')
                predictions.append(Prediction(raw,self.repo,self.revision,elapsed/len(images),len(self.tokenizer.encode(raw,add_special_tokens=False)),
                    len(output['prompt_token_ids'])//len(images),truncated or cap_hit,elapsed>timeout,
                    common['cuda_allocated_peak'],common['cuda_reserved_peak'],image.size,'multi_base' if base_mode else 'single_gundam'))
            return predictions,common
        except TimeoutError:
            elapsed=time.monotonic()-started
            predictions=[Prediction('',self.repo,self.revision,elapsed/len(images),0,0,False,True,torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),image.size,'timeout') for image in images]
            return predictions,{'elapsed_seconds':elapsed,'timed_out':True,'raw':'','partial_output_available':False}
        finally:self.deadline=float('inf')

    def close(self):
        import torch
        self.hook.remove();self.model=None;self.tokenizer=None;gc.collect();torch.cuda.empty_cache()
