"""Supplement frozen text cases with publisher HTML tables, never model output."""
import hashlib
import json
from pathlib import Path
from urllib.parse import unquote,urlparse

root=Path('.cache/dgx-ocr-comparison')
manifest=json.loads((root/'corpus/manifest.json').read_text())
source=root/'research/MDPBench_public.json'
rows={r['page_info']['image_path']:r for r in json.loads(source.read_text())}
cases={}
for case in manifest['cases']:
    if case['group']!='real_document':continue
    row=rows[unquote(Path(urlparse(case['source']).path).name)]
    tables=[b for b in row['layout_dets'] if b['category_type']=='table' and not b.get('ignore') and b.get('html')]
    tables.sort(key=lambda b:b.get('order',999999))
    if tables:cases[case['id']]=[{'html':b['html'],'poly':b['poly'],'annotation_id':b.get('anno_id')} for b in tables]
payload={'corpus_fingerprint':manifest['fingerprint'],'annotation_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'policy':'Independent supplementary table scores use publisher HTML. The frozen whole-page text references retain original publisher LaTeX serialization, which can contain dataframe index artifacts (visually confirmed on mdp-zh-1); whole-page CER is not a table-accuracy score.', 'cases':cases}
(root/'corpus/structure_references.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
print({k:len(v) for k,v in cases.items()})
