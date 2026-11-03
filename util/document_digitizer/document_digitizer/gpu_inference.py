"""Pinned, CUDA-only OCR inference adapters used by qualification and service jobs."""
from collections import Counter
from dataclasses import dataclass, asdict
import gc
import hashlib
import importlib.metadata
import json
import os
import re
from pathlib import Path
import time


ADAPTER_FINGERPRINT = hashlib.sha256(b''.join(Path(__file__).with_name(n).read_bytes() for n in ('gpu_inference.py','gpu_layout.py','gpu_prompts.json'))).hexdigest()


@dataclass
class Prediction:
    raw: str
    model: str
    revision: str
    seconds: float
    generated_tokens: int
    input_tokens: int
    truncated: bool
    timed_out: bool
    cuda_allocated_peak: int
    cuda_reserved_peak: int
    image_size: tuple
    prompt_kind: str
    regions: list | None = None


class GPURecognizer:
    def __init__(self, spec, cache=None, attention="sdpa"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoModelForCausalLM, AutoProcessor
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA OCR requires a working GPU; CPU fallback is not allowed")
        self.spec = dict(spec)
        self.repo, self.revision = spec['repo'], spec['revision']
        self.layout = None
        self.attention = attention
        self.device = 'cuda:0'
        self.root = Path(cache or os.environ.get('HF_HUB_CACHE', '/data/models/hub'))
        local = self.root / ('models--'+self.repo.replace('/','--')) / 'snapshots' / self.revision
        if not local.is_dir():
            raise FileNotFoundError(f"pinned model snapshot is not downloaded: {self.repo}@{self.revision}")
        self.path = local
        self.family = spec.get('family') or self._family(self.repo)
        remote = self.family in ('teleocr', 'dots')
        if remote:
            audit=json.loads(Path(__file__).with_name('gpu_custom_code.json').read_text())[self.repo]
            if audit['revision']!=self.revision:raise ValueError('custom model revision is not audited')
            for name,digest in audit['files'].items():
                if hashlib.sha256((local/name).read_bytes()).hexdigest()!=digest:
                    raise ValueError('custom model code differs from pinned audit: '+name)
        cls = AutoModelForCausalLM if self.family == 'dots' else AutoModelForImageTextToText
        started = time.monotonic()
        self.processor = AutoProcessor.from_pretrained(local, trust_remote_code=remote, local_files_only=True)
        self.model = cls.from_pretrained(local, dtype=torch.bfloat16, device_map=self.device,
                                         attn_implementation=attention, trust_remote_code=remote,
                                         local_files_only=True).eval()
        if any(parameter.device.type != 'cuda' for parameter in self.model.parameters()):
            raise RuntimeError("OCR model was offloaded from CUDA")
        # HF model config and tokenizer may disagree about end-of-turn tokens
        # (OvisOCR2 has no generation_config.json). Honor both, as vLLM does.
        eos=self.model.generation_config.eos_token_id
        eos=[] if eos is None else [eos] if isinstance(eos,int) else list(eos)
        token_eos=self.processor.tokenizer.eos_token_id
        if token_eos is not None and token_eos not in eos:eos.append(token_eos)
        self.model.generation_config.eos_token_id=eos
        torch.cuda.synchronize()
        self.load_seconds = time.monotonic()-started
        self.metadata = {
            'repo':self.repo, 'revision':self.revision, 'family':self.family, 'adapter_sha256':ADAPTER_FINGERPRINT,
            'load_seconds':self.load_seconds, 'device':self.device,
            'gpu':torch.cuda.get_device_name(), 'capability':list(torch.cuda.get_device_capability()),
            'torch':torch.__version__, 'cuda':torch.version.cuda,
            'transformers':importlib.metadata.version('transformers'),
            'attention':attention, 'eos_token_ids':eos,
            'parameter_dtypes':dict(Counter(str(p.dtype) for p in self.model.parameters())),
        }

    @staticmethod
    def _family(repo):
        if 'OvisOCR3' in repo:return 'ovis3'
        if 'OvisOCR2' in repo:return 'ovis2'
        if 'LightOnOCR' in repo:return 'lighton'
        if 'TeleOCR' in repo:return 'teleocr'
        if 'PaddleOCR' in repo:return 'paddle'
        if 'GLM-OCR' in repo:return 'glm'
        if 'dots.mocr' in repo:return 'dots'
        if 'chandra' in repo:return 'chandra'
        raise ValueError('unregistered OCR model')

    def prompt(self, kind='text', structured=False):
        if self.family == 'ovis3':
            name='document_structured' if structured else 'document_markdown' if kind=='page' else 'formula_recognition' if kind=='formula' else 'plain_ocr'
            return (self.path/'prompts'/f'{name}.txt').read_text()
        if self.family == 'ovis2':
            return ('\nExtract all readable content from the image in natural human reading order and output the result as a single Markdown document. '
                    'For charts or images, represent them using an HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, '
                    'where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). '
                    'Format formulas as LaTeX. Format tables as HTML: <table>...</table>. '
                    'Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing.')
        if self.family == 'lighton':return 'grounding' if structured else ''
        if self.family == 'glm':return {'text':'Text Recognition:', 'formula':'Formula Recognition:', 'table':'Table Recognition:'}.get(kind,'Text Recognition:')
        if self.family == 'paddle':return {'text':'OCR:', 'formula':'Formula Recognition:', 'table':'Table Recognition:', 'chart':'Chart Recognition:'}.get(kind,'OCR:')
        if self.family in ('dots', 'chandra'):
            return json.loads(Path(__file__).with_name('gpu_prompts.json').read_text())[self.family]
        if self.family == 'teleocr':
            return {'layout':'\nAnalyze the image layout.',
                    'formula':'\nPlease write out the expression of the formula in the image using LaTeX format.',
                    'table':'\nThis is the image of a table. Please output the table in OTSL format.'}.get(kind,'\nPlease output the text content from the image.')
        raise ValueError(self.family)

    def infer(self, image, *, kind='text', structured=False, max_new_tokens=4096, timeout=180):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        image=image.convert('RGB')
        if kind == 'page' and self.family in ('glm','paddle','teleocr'):
            return self.infer_page_regions(image, max_new_tokens=max_new_tokens, timeout=timeout)
        prompt=self.prompt(kind,structured)
        content=[{'type':'image','image':image}]
        if prompt:content.append({'type':'text','text':prompt})
        messages=[{'role':'user','content':content}]
        if self.family == 'teleocr':
            messages.insert(0, {'role':'system','content':[{'type':'text','text':'You are a helpful assistant.'}]})
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        kwargs=dict(add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False)
        if self.family == 'dots':
            from qwen_vl_utils import process_vision_info
            text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            images,videos=process_vision_info(messages)
            inputs=self.processor(text=[text],images=images,videos=videos,padding=True,return_tensors='pt').to(self.device)
        else:
            inputs=self.processor.apply_chat_template(messages,**kwargs).to(self.device)
        # Preserve integer token/position fields while matching visual inputs to
        # BF16 model weights. No CPU offload/device_map=auto is used.
        for key,value in inputs.items():
            if torch.is_tensor(value) and value.is_floating_point():inputs[key]=value.to(dtype=torch.bfloat16)
        class Deadline(StoppingCriteria):
            expired=False
            def __call__(self,input_ids,scores,**kwargs):
                self.expired=time.monotonic()-started>timeout
                return self.expired
        deadline=Deadline()
        with torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,
                                       stopping_criteria=StoppingCriteriaList([deadline]),use_cache=True)
        torch.cuda.synchronize()
        count=inputs['input_ids'].shape[-1]
        tokens=output[0,count:]
        raw=self.processor.decode(tokens,skip_special_tokens=True)
        result=Prediction(raw,self.repo,self.revision,time.monotonic()-started,len(tokens),count,
                          len(tokens)>=max_new_tokens,deadline.expired,
                          torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),
                          image.size,'structured' if structured else kind)
        del inputs,output,tokens
        return result

    def infer_page_regions(self, image, *, max_new_tokens=4096, timeout=180):
        started=time.monotonic()
        predictions=[]
        if self.family == 'teleocr':
            layout=self.infer(image.resize((1036,1036)),kind='layout',max_new_tokens=max_new_tokens,timeout=timeout)
            predictions.append(layout)
            if layout.truncated or layout.timed_out:
                return layout
            blocks=[]
            for line in layout.raw.splitlines():
                match=re.fullmatch(r'<box:([\d\s]+)><label:(\w+)><([^>]+)>',line.strip())
                if not match:
                    if line.strip():raise ValueError('unparsed TeleOCR layout: '+line[:200])
                    continue
                points=[int(v) for v in match[1].split()]
                if len(points)!=4 or any(v<0 or v>1000 for v in points):raise ValueError('invalid TeleOCR detection box')
                bbox=[round(points[0]*image.width/1000),round(points[1]*image.height/1000),round(points[2]*image.width/1000),round(points[3]*image.height/1000)]
                blocks.append({'bbox':bbox,'category':match[2],'angle':next((v for k,v in {'up':0,'right':90,'down':180,'left':270}.items() if k in match[3]),0),'coordinate_space':'input_pixels','detector':self.repo})
        else:
            from .gpu_layout import GPULayout
            if self.layout is None:self.layout=GPULayout(self.root)
            blocks=self.layout.detect(image)
        if not blocks:raise ValueError('layout returned no regions; refusing silent empty page')
        texts=[]
        for block in blocks:
            label=block['category'].lower()
            if label in ('image','picture','figure','chart','list','equation_block'):
                block['text']='';continue
            remaining=timeout-(time.monotonic()-started)
            if remaining<=0:break
            bbox=block['bbox']
            if bbox[0]>=bbox[2] or bbox[1]>=bbox[3]:raise ValueError('invalid layout region')
            crop=image.crop(bbox)
            if block.get('angle'):crop=crop.rotate(block['angle'],expand=True)
            kind='table' if 'table' in label else 'formula' if 'formula' in label or 'equation' in label else 'text'
            result=self.infer(crop,kind=kind,max_new_tokens=max_new_tokens,timeout=remaining)
            predictions.append(result);block['text']=result.raw;block['kind']=kind
            block['truncated']=result.truncated;block['timed_out']=result.timed_out
            texts.append(result.raw)
            if result.timed_out:break
        elapsed=time.monotonic()-started
        return Prediction('\n\n'.join(texts),self.repo,self.revision,elapsed,
            sum(p.generated_tokens for p in predictions),sum(p.input_tokens for p in predictions),
            any(p.truncated for p in predictions),elapsed>=timeout or any(p.timed_out for p in predictions),
            max((p.cuda_allocated_peak for p in predictions),default=0),max((p.cuda_reserved_peak for p in predictions),default=0),
            image.size,'layout_then_recognition',blocks)

    def close(self):
        import torch
        self.layout=None
        self.model=None
        self.processor=None
        gc.collect()
        torch.cuda.empty_cache()
