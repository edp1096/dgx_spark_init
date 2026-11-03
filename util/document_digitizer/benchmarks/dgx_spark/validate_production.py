"""Audit actual page checkpoints/assets after a full GPU acceptance run."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--acceptance',required=True);p.add_argument('--output',required=True);p.add_argument('--memory',required=True);a=p.parse_args()
    acceptance=json.loads(Path(a.acceptance).read_text());root=Path(acceptance['zip_path']).parent
    manifest=json.loads((root/'manifest.json').read_text());counts=Counter();assets={};texts=0;formula48=False;figure11=False;headings=0
    assert manifest['complete_source'] and manifest['source']['page_count']==195
    assert digest(root/'original.pdf')==manifest['source']['sha256']
    for number in manifest['selected_pages']:
        entry=manifest['pages'][str(number)];assert entry['status']=='completed'
        path=root/entry['path'];assert digest(path)==entry['sha256']
        page=json.loads(path.read_text());assert page['number']==number
        for asset in page['assets']:
            name=asset['path']
            if name not in assets:
                assert digest(root/name)==asset['sha256'];assets[name]=(root/name).stat().st_size
        for block in page['ordered_blocks']:
            assert block['original_crop'] in assets
            counts[block['kind']]+=1;texts+=len(block.get('text',''))
            if block['kind']=='heading':assert 1<=block['heading_level']<=6;headings+=1
            if number==20 and 'Figure 1.1' in block.get('text',''):figure11=True
            if number==100 and block.get('equation_label')=='4.8':
                crop=struct.unpack('>II',(root/block['original_crop']).read_bytes()[16:24])
                original=struct.unpack('>II',(root/page['original_page']).read_bytes()[16:24])
                assert crop[0]==original[0];assert '\\frac' in block['latex'];formula48=True
    assert formula48 and figure11 and headings
    memory=[json.loads(line) for line in Path(a.memory).read_text().splitlines()]
    result={'status':'passed','pages':195,'complete_source':True,'quality':'needs_review','recognized_text_characters':texts,'block_counts':dict(counts),
            'unique_assets':len(assets),'unique_asset_bytes':sum(assets.values()),'all_asset_hashes_verified':True,
            'formula_4_8_full_width_original_and_latex':formula48,'figure_1_1_caption':figure11,
            'sampled_gpu_peak_mib':max(float(s.rsplit(',',1)[1]) for r in memory for s in r['gpu_rows']),
            'sampled_cgroup_peak_bytes':max(r['cgroup_bytes'] for r in memory),
            'minimum_host_available_bytes':min(r['host_available_bytes'] for r in memory),
            'memory_note':'Unified memory measurements overlap; do not add GPU and cgroup figures. Samples are not guaranteed universal peak bounds.',
            'acceptance':acceptance,'scope':'Extraction completeness and structure/asset preservation, not manual proofreading or actual full-book LLM translation quality.'}
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='acceptance'},ensure_ascii=False))


if __name__=='__main__':main()
