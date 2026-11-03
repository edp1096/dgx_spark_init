"""GPU OCR → portable page checkpoints, preserving original regions and equations."""
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re

from .gpu_inference import GPURecognizer
from .gpu_layout import LAYOUT_SPEC


def available_memory():
    values={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
    return values['MemAvailable']


@contextlib.contextmanager
def gpu_lease(root=None):
    """Serialize GPU extraction across workers sharing the same job storage."""
    root=Path(root or os.environ.get('DIGITIZER_ROOT','/tmp/sparktalk-digitizer'))
    root.mkdir(parents=True,exist_ok=True)
    with (root/'gpu-worker.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('GPU extractor is busy; resume this job later')
        # GB10 shares RAM with the host. Do not rely on nvidia-smi free VRAM.
        required=int(os.environ.get('DIGITIZER_ADMISSION_GIB','32'))*1024**3
        if available_memory()<required:raise RuntimeError('insufficient shared RAM for GPU extraction; resume after freeing memory')
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)


def pixel_box(box,size,normalized=False):
    if not isinstance(box,(list,tuple)) or len(box)!=4 or any(not isinstance(v,(float,int)) or not math.isfinite(v) for v in box):
        raise ValueError('invalid OCR region coordinates')
    w,h=size
    if normalized:
        if any(v<0 or v>1000 for v in box):raise ValueError('OCR box outside normalized page')
        box=[box[0]*w/1000,box[1]*h/1000,box[2]*w/1000,box[3]*h/1000]
    x0,y0,x1,y1=box
    if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('OCR region outside original page')
    return [math.floor(x0),math.floor(y0),math.ceil(x1),math.ceil(y1)]


def structured_regions(prediction,family,size):
    from bs4 import BeautifulSoup
    if prediction.regions is not None:return prediction.regions
    raw=re.sub(r'^```[^\n]*\n|\n```\s*$','',prediction.raw.strip())
    regions=[]
    if family=='ovis3':
        values=json.loads(raw)
        if not isinstance(values,list):raise ValueError('expected structured page array')
        for value in values:
            if not isinstance(value.get('content',''),str) or re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f]',value.get('content','')):
                raise ValueError('invalid OCR control characters; check JSON/LaTeX escaping')
            regions.append({'bbox':pixel_box(value['bbox'],size,True),'category':value['category'],'text':value.get('content',''),'coordinate_space':'input_pixels'})
    elif family=='lighton':
        markers=list(re.finditer(r'!\[([^\]]+)\]\((\d+),(\d+),(\d+),(\d+)\)',raw))
        prefix=raw[:markers[0].start()] if markers else raw
        if prefix.strip():raise ValueError('unlocated text in grounding output')
        for i,m in enumerate(markers):
            text=raw[m.end():markers[i+1].start() if i+1<len(markers) else len(raw)].strip()
            regions.append({'bbox':pixel_box([int(m[k]) for k in range(2,6)],size,True),'category':m[1].rstrip('+'),'text':text,'coordinate_space':'input_pixels'})
    elif family=='chandra':
        soup=BeautifulSoup(raw,'html.parser')
        for node in soup.find_all('div',attrs={'data-bbox':True}):
            if node.find_parent('div',attrs={'data-bbox':True}):continue
            box=[float(v) for v in re.split(r'[,\s]+',node['data-bbox'].strip())]
            regions.append({'bbox':pixel_box(box,size,True),'category':node.get('data-label','text'),'text':node.decode_contents(),'coordinate_space':'input_pixels'})
    else:raise ValueError('structured production adapter not qualified for '+family)
    if not regions:raise ValueError('empty structured page; original retained but no successful checkpoint')
    return regions


def html_text(raw):
    import html
    from bs4 import BeautifulSoup
    # Markdown LaTeX may contain < and > which are not HTML tags.
    preserved=[]
    def protect(match):
        preserved.append(match[0]);return f'SPARKMATHPLACEHOLDER{len(preserved)-1}END'
    value=re.sub(r'\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|\$[^$\n]+\$',protect,raw,flags=re.S)
    if re.search(r'</?(?:math|p|div|span|table|tr|td|th|b|i|sup|sub|br|h[1-6])(?:\s|>|/)',value):
        soup=BeautifulSoup(value,'html.parser')
        for math_node in soup.find_all('math'):
            math_node.replace_with('$'+math_node.get_text()+'$')
        value=soup.get_text(' ',strip=True)
    else:value=html.unescape(value)
    for index,math in enumerate(preserved):value=value.replace(f'SPARKMATHPLACEHOLDER{index}END',math)
    return value


def otsl_data(raw):
    tokens=list(re.finditer(r'<(fcel|ecel|lcel|ucel|xcel|nl)>',raw))
    if not tokens:return None
    grid=[];row=[];cells=[]
    for index,token in enumerate(tokens):
        kind=token[1]
        text=raw[token.end():tokens[index+1].start() if index+1<len(tokens) else len(raw)].strip()
        text=text.removesuffix('</otsl>').strip()
        if kind=='nl':
            if text:raise ValueError('text outside OTSL cell')
            if row:grid.append(row);row=[]
            continue
        r,c=len(grid),len(row)
        if r>=1024 or c>=256:raise ValueError('OTSL table exceeds limits')
        if kind in ('fcel','ecel'):
            if kind=='ecel' and text:raise ValueError('text in empty OTSL cell')
            anchor=len(cells);cells.append({'start_row_offset_idx':r,'start_col_offset_idx':c,'row_span':1,'col_span':1,'text':html_text(text),'column_header':False})
        else:
            if text:raise ValueError('text in OTSL continuation cell')
            if kind=='lcel':
                if not row:raise ValueError('orphan left OTSL span')
                anchor=row[-1]
            else:
                if not grid or c>=len(grid[-1]):raise ValueError('orphan upper OTSL span')
                anchor=grid[-1][c]
                if kind=='xcel' and (not row or row[-1]!=anchor):raise ValueError('invalid cross OTSL span')
            cells[anchor]['row_span']=max(cells[anchor]['row_span'],r-cells[anchor]['start_row_offset_idx']+1)
            cells[anchor]['col_span']=max(cells[anchor]['col_span'],c-cells[anchor]['start_col_offset_idx']+1)
        row.append(anchor)
    if row:grid.append(row)
    if not grid or len({len(r) for r in grid})!=1:raise ValueError('inconsistent OTSL row widths')
    for anchor,cell in enumerate(cells):
        for r in range(cell['start_row_offset_idx'],cell['start_row_offset_idx']+cell['row_span']):
            for c in range(cell['start_col_offset_idx'],cell['start_col_offset_idx']+cell['col_span']):
                if grid[r][c]!=anchor:raise ValueError('nonrectangular OTSL span')
    return {'num_rows':len(grid),'num_cols':len(grid[0]),'table_cells':cells}


def table_data(raw):
    from bs4 import BeautifulSoup
    if '<fcel>' in raw or '<ecel>' in raw:return otsl_data(raw)
    soup=BeautifulSoup(raw,'html.parser');table=soup.find('table')
    if table is None:return None
    cells=[];occupied=set();maxcols=0;rows=table.find_all('tr')
    if len(rows)>1024:raise ValueError('table row limit exceeded')
    for r,tr in enumerate(rows):
        col=0
        for td in tr.find_all(['td','th'],recursive=False):
            while (r,col) in occupied:col+=1
            rs=int(td.get('rowspan',1));cs=int(td.get('colspan',1))
            if rs<1 or cs<1 or r+rs>len(rows) or col+cs>256:raise ValueError('invalid table span')
            for rr in range(r,r+rs):
                for cc in range(col,col+cs):
                    if (rr,cc) in occupied:raise ValueError('overlapping table cells')
                    occupied.add((rr,cc))
            cells.append({'start_row_offset_idx':r,'start_col_offset_idx':col,'row_span':rs,'col_span':cs,
                          'text':html_text(td.decode_contents()),'column_header':td.name=='th'})
            col+=cs;maxcols=max(maxcols,col)
    return {'num_rows':len(rows),'num_cols':maxcols,'table_cells':cells} if cells else None


class GPUEngine:
    def __init__(self,language='auto',model=None,pipeline=None):
        from .llama_inference import SPEC
        name=model or os.environ.get('DIGITIZER_GPU_MODEL')
        if not name:raise ValueError('DIGITIZER_GPU_MODEL must specify a qualified pinned model')
        self.pipeline=pipeline or os.environ.get('DIGITIZER_GPU_PIPELINE','structured')
        if self.pipeline not in ('structured','layout'):raise ValueError('unsupported GPU extraction pipeline')
        if name==SPEC['repo']:
            from .llama_inference import LlamaRecognizer
            if self.pipeline!='structured':raise ValueError('Unlimited uses its native page structure')
            self.recognizer=LlamaRecognizer()
            spec=SPEC;precision='Q8_0 + F16 projector';attention='DASH dense masked';dependencies=('pillow','pypdfium2','beautifulsoup4')
        else:
            manifest=json.loads(Path(__file__).with_name('gpu_models.json').read_text())
            spec=next((s for s in manifest if s['repo']==name),None)
            if not spec:raise ValueError('GPU model is not in the pinned manifest')
            self.recognizer=GPURecognizer(spec)
            precision='bfloat16';attention='sdpa';dependencies=('torch','transformers','pillow','pypdfium2')
        self.settings={'engine':'cuda_ocr','adapter_version':2,'repo':name,'revision':spec['revision'],
            'adapter_sha256':self.recognizer.metadata['adapter_sha256'],'engine_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'language':language,'precision':precision,'attention':attention,'pipeline':self.pipeline,
            'render_dpi':144,'render_max_edge':4096,'max_page_edge':2048,'max_new_tokens':8192,'timeout_seconds':300,
            'layout':LAYOUT_SPEC if self.pipeline=='layout' or self.recognizer.family in ('glm','paddle') else None,
            'dependencies':{n:importlib.metadata.version(n) for n in dependencies},
            'prompt_sha256':hashlib.sha256(self.recognizer.prompt('text',True).encode()).hexdigest()}

    def page_count(self,source):
        import pypdfium2
        with pypdfium2.PdfDocument(source) as pdf:return len(pdf)

    def extract(self,source,number,store):
        import pypdfium2
        from PIL import Image
        from bs4 import BeautifulSoup
        with pypdfium2.PdfDocument(source) as pdf:
            page=pdf[number-1];width,height=page.get_size()
            bitmap=page.render(scale=min(2,4096/max(width,height)));image=bitmap.to_pil().convert('RGB').copy();bitmap.close();page.close()
        original=store.save_image(image);assets={original['path']:original}
        submitted=image.copy();submitted.thumbnail((2048,2048),Image.Resampling.LANCZOS)
        if self.pipeline=='layout':result=self.recognizer.infer_page_regions(submitted,max_new_tokens=8192,timeout=300)
        else:result=self.recognizer.infer(submitted,kind='page',structured=True,max_new_tokens=8192,timeout=300)
        if result.truncated or result.timed_out:raise ValueError('OCR generation incomplete; page is not committed')
        warnings=['GPU OCR text and reading order require review against the original page.']
        if result.raw.strip() in ('[]', '```json\n[]\n```'):
            # An empty parse is not proof of a blank page. Keep the entire page
            # in rendered/translated output so an OCR omission remains visible.
            regions=[{'bbox':[0,0,*submitted.size],'category':'unrecognized','text':''}]
            warnings.append('No regions recognized. Entire original page retained as an image; this page requires review.')
        else:regions=structured_regions(result,self.recognizer.family,submitted.size)
        blocks=[]
        for region in regions:
            if region['category'].lower() not in ('formula','display_formula','inline_formula','equation','equation-block'):continue
            left,top,right,bottom=region['bbox']
            candidates=[]
            for label_region in regions:
                label_kind=label_region['category'].lower()
                if label_kind not in ('formula_number','text','number'):continue
                if label_kind!='formula_number' and not re.fullmatch(r'\s*\(\s*[A-Za-z]?\d+(?:\.\d+)*[A-Za-z]?\s*\)\s*',label_region.get('text','')):continue
                x0,y0,x1,y1=label_region['bbox'];center=(y0+y1)/2
                match=re.fullmatch(r'[\s$()]*([A-Za-z]?\d+(?:\.\d+)*[A-Za-z]?)[\s$()]*',label_region.get('text',''))
                if match and top-12<=center<=bottom+12 and x0>=right-12:
                    candidates.append((abs(center-(top+bottom)/2),match[1],label_region))
            if candidates:
                _,label,label_region=min(candidates,key=lambda v:v[0]);region['equation_label']=label
                label_region['attached_to_formula']=True
        for index,region in enumerate(regions):
            if region.get('attached_to_formula'):continue
            box=pixel_box(region['bbox'],submitted.size)
            box=pixel_box([box[0]*image.width/submitted.width,box[1]*image.height/submitted.height,
                           box[2]*image.width/submitted.width,box[3]*image.height/submitted.height],image.size)
            label=region['category'].lower();raw=region.get('text','')
            kind='picture' if label in ('image','picture','figure','chart','header_image','footer_image','diagram','unrecognized') else 'table' if label=='table' else 'formula' if ('formula' in label or 'equation' in label) and label!='formula_number' else 'caption' if label in ('caption','figure_title','image_caption','table_caption') else 'text'
            if kind=='formula' and label=='inline_formula':
                crop_box=[max(0,box[0]-12),max(0,box[1]-12),min(image.width,box[2]+12),min(image.height,box[3]+12)]
            elif kind=='formula':
                # Preserve the full equation band, including margin labels, while
                # retaining the model's exact detected coordinates separately.
                crop_box=[0,max(0,box[1]-12),image.width,min(image.height,box[3]+12)]
            else:crop_box=box
            crop=store.save_image(image.crop(crop_box));assets[crop['path']]=crop
            text=html_text(raw)
            if kind=='text' and not text.strip():
                kind='picture'
                warnings.append(f'p{number:06d}-{index+1:06d}: empty recognized region retained as original image.')
            block={'stable_id':f'p{number:06d}-{index+1:06d}','kind':kind,'text':text,'original_text':raw,
                   'page_provenance':number,'bounding_box':{'l':box[0]/image.width*width,'t':box[1]/image.height*height,'r':box[2]/image.width*width,'b':box[3]/image.height*height,'coord_origin':'TOPLEFT'},
                   'original_crop':crop['path'],'ocr_category':label}
            if label in ('title','section_header','heading'):
                block['kind']='heading';block['heading_level']=max(1,min(6,region.get('heading_level',1)))
            if kind=='picture':block['text']='';block['generated_description']=text
            if kind=='formula':
                block['text']=''
                latex=BeautifulSoup(raw,'html.parser').get_text(' ',strip=True) if '<math' in raw else raw.strip()
                for left,right in [('$$','$$'),('\\[','\\]'),('\\(','\\)'),('$','$')]:
                    if latex.startswith(left) and latex.endswith(right):latex=latex[len(left):-len(right)].strip();break
                block['latex']=latex
                match=re.search(r'(?:\(|\\tag\s*\{)\s*([A-Za-z]?\d+(?:\.\d+)*[A-Za-z]?)\s*(?:\)|\})',raw)
                block['equation_label']=region.get('equation_label') or (match[1] if match else '')
                if not block['equation_label']:warnings.append(f"{block['stable_id']}: equation label requires review; full original band preserved.")
            if kind=='table':
                data=table_data(raw)
                if data:block['table_cells']=data
                else:raise ValueError(f"{block['stable_id']}: table structure is invalid; refusing a successful checkpoint")
            blocks.append(block)
        return {'number':number,'size':{'width':width,'height':height},'original_page':original['path'],
            'ordered_blocks':blocks,'assets':list(assets.values()),'quality':'needs_review','warnings':warnings,
            'ocr_runtime':self.recognizer.metadata,'ocr_seconds':result.seconds,'ocr_raw':result.raw}

    def close(self):self.recognizer.close()
