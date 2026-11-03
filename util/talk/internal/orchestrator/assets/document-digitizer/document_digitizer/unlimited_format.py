"""Parse Unlimited-OCR page/block markers as data, never with eval()."""
import json
import math
import re

BLOCK = re.compile(r'<BLOCK>\s*([^\[<>]+?)\s*(?:<LEVEL[1-9][0-9]*>)?\s*(\[[^\]]+\])\s*<FORK>')
LEGACY = re.compile(r'<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>|<\|det\|>\s*([A-Za-z_][\w -]*)\s*(\[[^\]]+\])\s*<\|/det\|>', re.S)


def parse_pages(raw, sizes):
    raw=raw.rstrip().removesuffix('<｜end▁of▁sentence｜>')
    parts=raw.split('<PAGE>')
    if len(parts)-1!=len(sizes) or parts[0].strip():
        raise ValueError(f'page marker mismatch: expected {len(sizes)}, got {len(parts)-1}')
    pages=[]
    for text,size in zip(parts[1:],sizes):
        markers=list(BLOCK.finditer(text));legacy=False
        if not markers:markers=list(LEGACY.finditer(text));legacy=True
        if not markers:
            if text.strip():raise ValueError('page has content without block coordinates')
            pages.append([]);continue
        if text[:markers[0].start()].strip():raise ValueError('text precedes first OCR block')
        regions=[];width,height=size
        if not legacy and text.count('<BLOCK>')!=len(markers):raise ValueError('unparsed OCR block marker')
        for i,m in enumerate(markers):
            category=(m[1] or m[3]).strip() if legacy else m[1].strip()
            raw_box=(m[2] or m[4]) if legacy else m[2]
            coords=json.loads(raw_box)
            boxes=coords if coords and isinstance(coords[0],list) else [coords]
            for box in boxes:
                if len(box)!=4 or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 or v>1000 for v in box):
                    raise ValueError('invalid Unlimited-OCR coordinates')
                if box[0]>=box[2] or box[1]>=box[3]:raise ValueError('empty/reversed Unlimited-OCR box')
            box=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
            content=text[m.end():markers[i+1].start() if i+1<len(markers) else len(text)].strip()
            regions.append({'bbox':[math.floor(box[0]*width/1000),math.floor(box[1]*height/1000),math.ceil(box[2]*width/1000),math.ceil(box[3]*height/1000)],
                            'category':category,'text':content,'coordinate_space':'input_pixels','source_normalized_boxes':boxes})
            level=re.search(r'<LEVEL([1-9][0-9]*)>',m[0])
            if level:regions[-1]['heading_level']=min(6,int(level[1]))
        pages.append(regions)
    return pages


def recognized_text(raw):
    """Remove only known structural prefixes for text scoring; retain table/math content."""
    raw=raw.rstrip().removesuffix('<｜end▁of▁sentence｜>')
    raw=BLOCK.sub('',raw)
    raw=LEGACY.sub('',raw)
    return raw.replace('<PAGE>','\n')
