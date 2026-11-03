"""Reference-only scoring. Candidate outputs never enter the reference corpus."""
import html
import json
import re
import unicodedata
from bs4 import BeautifulSoup
from rapidfuzz.distance import Levenshtein
from rapidfuzz.fuzz import partial_ratio_alignment


def unfence(text):
    return re.sub(r'^```[^\n]*\n|\n```\s*$', '', text.strip())


def plain(text):
    text=unfence(text)
    if '<BLOCK>' in text or '<PAGE>' in text:
        from document_digitizer.unlimited_format import recognized_text
        text=recognized_text(text)
    grounding=list(re.finditer(r'!\[([^\]]+)\]\((\d+),(\d+),(\d+),(\d+)\)',text))
    if grounding:
        pieces=[]
        for i,marker in enumerate(grounding):
            if marker[1].rstrip('+') in ('image','chart','header_image','footer_image'):continue
            pieces.append(text[marker.end():grounding[i+1].start() if i+1<len(grounding) else len(text)])
        text='\n\n'.join(pieces)
    try:
        parsed=json.loads(text)
        if isinstance(parsed,dict):parsed=parsed.get('blocks',parsed.get('layout',parsed))
        if isinstance(parsed,list):text='\n\n'.join(str(b.get('text',b.get('content',''))) for b in parsed if isinstance(b,dict))
    except (ValueError,TypeError):pass
    # Drop generated picture descriptions, never mix them with OCR text.
    soup=BeautifulSoup(text,'html.parser')
    for element in soup.select('img,script,style,svg,[data-label="Image"],[data-label="Figure"],[data-label="Diagram"]'):element.decompose()
    text=soup.get_text(' ')
    text=re.sub(r'!\[[^\]]*\]\([^)]*\)','',text)
    text=re.sub(r'(?m)^\s*#{1,6}\s+', '', text)
    text=re.sub(r'(?m)^\s*\|?[\s:|-]+\|\s*$', '', text)
    text=text.replace('**','').replace('__','').replace('|',' ')
    return html.unescape(text)


def normalized(text):return ''.join(unicodedata.normalize('NFKC',text).split())
def strict(text):return ' '.join(unicodedata.normalize('NFC',text).split())


def cer(reference,output,normalizer):
    a,b=normalizer(reference),normalizer(output)
    if not a:return None
    counts={'insert':0,'delete':0,'replace':0}
    for op in Levenshtein.editops(a,b):counts[op.tag]+=1
    return {'cer':sum(counts.values())/len(a),'reference_chars':len(a),'output_chars':len(b),
            'missing_chars':counts['delete'],'extra_chars':counts['insert'],'substituted_chars':counts['replace']}


def table_cells(text):
    soup=BeautifulSoup(text,'html.parser');rows=[]
    for tr in soup.find_all('tr'):
        cells=tr.find_all(['td','th'],recursive=False)
        if cells:rows.append([normalized(c.get_text(' ')) for c in cells])
    if rows:return rows
    for line in text.splitlines():
        if '|' in line and not re.fullmatch(r'[\s|:-]+',line):
            rows.append([normalized(v) for v in line.strip().strip('|').split('|')])
    return rows


def formula(text):
    text=plain(text)
    text=re.sub(r'\\(?:tag|label)\{[^}]*\}','',text)
    text=re.sub(r'\\(?:left|right|displaystyle|,|;|!)','',text)
    text=text.replace('\\dfrac','\\frac').replace('\\tfrac','\\frac')
    text=text.replace('\\[','').replace('\\]','').replace('\\(','').replace('\\)','').replace('$','')
    text=re.sub(r'\\(?:text|mathrm)\{([^}]*)\}',r'\1',text)
    text=re.sub(r'\^\{([^{}])\}',r'^\1',text)
    text=re.sub(r'\s*\([0-9]+(?:\.[0-9]+)*\)\s*$', '', text)
    return normalized(text)


def prose(text):
    text=re.sub(r'<(?:table|math)\b.*?</(?:table|math)>',' ',text,flags=re.S|re.I)
    text=re.sub(r'\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|\$[^$\n]+\$',' ',text,flags=re.S)
    return normalized(plain(text))


def prose_blocks(case,raw):
    # Compare publisher-supplied prose blocks independently from table/LaTeX
    # serialization and reading order. Keep whole-page CER alongside this;
    # block matching alone cannot detect duplicated paragraphs.
    references=[b for b in case.get('reference_blocks',[]) if b['category'] not in ('table','equation_isolated','equation_inline','isolate_formula','formula','figure')]
    target=prose(raw);result=[]
    for block in references:
        reference=prose(block['text'])
        if len(reference)<16:continue
        alignment=partial_ratio_alignment(reference,target)
        matched=target[alignment.dest_start:alignment.dest_end] if alignment else ''
        error=Levenshtein.distance(reference,matched)/len(reference)
        result.append({'category':block['category'],'reference_chars':len(reference),'cer':error,
                       'matched_start':alignment.dest_start if alignment else -1,'matched_end':alignment.dest_end if alignment else -1})
    return result


def score(case,row):
    if case.get('scoring')=='audit':return {'scoring':'visual_audit_only'}
    raw=row.get('prediction',{}).get('raw','');output=plain(raw)
    reference=plain(case['reference'])
    normalizer=formula if case['kind']=='formula' else normalized
    result={'scoring':case.get('scoring','reference'),'strict':cer(reference,output,strict),
            'normalized':cer(reference,output,normalizer),'failed':row['status']!='ok'}
    # Failed generations count as failures even if partial text happens to match.
    result['quality_pass']=row['status']=='ok' and result['normalized'] is not None and result['normalized']['cer']<=.05
    if case['kind']=='formula':
        result['formula_exact']=row['status']=='ok' and formula(case['reference'])==formula(raw)
        if case.get('equation_label'):
            label=re.escape(case['equation_label'])
            result['equation_label_present']=bool(re.search(r'(?:\(|\\tag\{)\s*'+label+r'\s*(?:\)|\})',raw))
    if case.get('table_cells'):
        expected=[[normalized(v) for v in r] for r in case['table_cells']];got=table_cells(raw)
        if case.get('merged') and got and len(got[0])==1:got=got[1:]
        correct=sum(i<len(got) and j<len(got[i]) and value==got[i][j] for i,r in enumerate(expected) for j,value in enumerate(r))
        result['table_cell_accuracy']=correct/sum(map(len,expected));result['table_dimensions_match']=[len(r) for r in expected]==[len(r) for r in got]
    blocks=case.get('reference_blocks',[])
    if blocks:
        matched=prose_blocks(case,raw)
        result['prose_blocks']=matched
        result['prose_block_cer_macro']=sum(b['cer'] for b in matched)/len(matched) if matched else None
        result['prose_blocks_over_20pct']=sum(b['cer']>.2 for b in matched)
    anchors=[normalized(plain(b['text'])) for b in blocks if len(normalized(plain(b['text'])))>=16]
    if anchors:
        target=normalized(output);positions=[target.find(a[:24]) for a in anchors]
        present=[p for p in positions if p>=0]
        result['order_anchor_coverage']=len(present)/len(positions)
        pairs=[(a,b) for i,a in enumerate(present) for b in present[i+1:]]
        result['order_pair_accuracy']=sum(a<b for a,b in pairs)/len(pairs) if pairs else None
    return result


def real_table_metrics(references,row):
    from document_digitizer.gpu_engine import table_data
    prediction=row.get('prediction',{})
    if prediction.get('regions') is not None:
        raws=[b.get('text','') for b in prediction['regions'] if b['category'].lower()=='table']
    else:
        raw=prediction.get('raw','')
        try:
            values=json.loads(unfence(raw))
            if isinstance(values,list):raw='\n'.join(b.get('text',b.get('content','')) for b in values if isinstance(b,dict))
        except (ValueError,TypeError):pass
        raws=[str(t) for t in BeautifulSoup(raw,'html.parser').find_all('table')]
    def grid(table):
        result={};spans=[]
        for c in table['table_cells']:
            r,c0=c['start_row_offset_idx'],c['start_col_offset_idx'];rs,cs=c['row_span'],c['col_span']
            spans.append([r,c0,rs,cs])
            for rr in range(r,r+rs):
                for cc in range(c0,c0+cs):result[rr,cc]=normalized(c['text'])
        return result,spans
    tables=[]
    for i,reference in enumerate(references):
        expected=table_data(reference['html']);eg,es=grid(expected)
        try:actual=table_data(raws[i]) if i<len(raws) else None
        except (ValueError,TypeError):actual=None
        ag,ass=grid(actual) if actual else ({},[])
        tables.append({'reference_cells':len(eg),'cell_accuracy':sum(ag.get(k)==v for k,v in eg.items())/len(eg),
                       'spans_exact':es==ass,'dimensions_exact':bool(actual and (expected['num_rows'],expected['num_cols'])==(actual['num_rows'],actual['num_cols']))})
    return {'expected_tables':len(references),'detected_tables':len(raws),'tables':tables}
