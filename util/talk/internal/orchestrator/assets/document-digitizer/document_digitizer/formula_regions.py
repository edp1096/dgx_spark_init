"""Preserve complete equation lines independently of OCR text bounding boxes."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from .export import export_document
from .store import Store, atomic_json, digest_file

REGION_VERSION = 1
LANGUAGES = {"en": "eng", "ko": "kor", "ja": "jpn", "zh": "chi_sim", "de": "deu", "fr": "fra", "es": "spa"}
LABEL = re.compile(r"\(([A-Za-z]?\d+(?:[.\-]\d+)*[A-Za-z]?)\)")


def preserve_formula_region(block, page_image, size, store, command="tesseract", language="en"):
    box = block["bounding_box"]
    height, width = float(size["height"]), float(size["width"])
    if box["coord_origin"] == "BOTTOMLEFT":
        top, bottom = height - box["t"], height - box["b"]
    else:
        top, bottom = box["t"], box["b"]
    padding = max(12.0, (bottom - top) * .75)
    top, bottom = max(0.0, top-padding), min(height, bottom+padding)
    # OCR may only bound the baseline, omitting a numerator and a right-margin
    # equation number. Preserve a full-width band rather than that clipped box.
    scale = page_image.height / height
    image = page_image.crop((0, max(0, int(top*scale)), page_image.width, min(page_image.height, int(bottom*scale)+1)))
    asset = store.save_image(image)
    block["original_crop"] = asset["path"]
    block["original_crop_bbox"] = {"l": 0, "t": top, "r": width, "b": bottom, "coord_origin": "TOPLEFT"}
    block["formula_region_version"] = REGION_VERSION
    languages = '+'.join(LANGUAGES.get(part, part) for part in language.split('+'))
    payload = io.BytesIO()
    image.save(payload, format="PNG")
    try:
        result = subprocess.run([command, "stdin", "stdout", "--psm", "6", "-l", languages, "tsv"],
                                input=payload.getvalue(), capture_output=True, timeout=30, check=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        block["region_warning"] = "Equation label OCR failed; inspect the preserved original band."
        return asset
    words, candidates = [], []
    for word in csv.DictReader(io.StringIO(result.stdout.decode('utf-8')), delimiter='\t'):
        text = word.get('text', '') or ''
        if text:
            words.append(text)
        match = LABEL.fullmatch(text)
        if match and float(word.get('conf', '-1')) >= 50 and int(word.get('left', '0')) > image.width*.65:
            candidates.append(match.group(1))
    block['region_ocr'] = ' '.join(words)
    if len(candidates) == 1:
        block['equation_label'] = candidates[0]
    elif not block.get('equation_label'):
        block['equation_label'] = ''
    return asset


def repair_bundle(source, destination, command="tesseract"):
    """Derive a new bundle; never mutate an already published extraction."""
    from PIL import Image
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise ValueError("repair destination already exists")
    if not source.is_dir():
        raise ValueError("source extraction directory does not exist")
    original = Store(source)
    with original.locked():
        manifest = json.loads((source/'manifest.json').read_text())
        if manifest['status'] != 'extracted':
            raise ValueError("repair requires a fully extracted selection")
        if digest_file(source/'original.pdf') != manifest['source']['sha256']:
            raise ValueError("original PDF is corrupt")
        # Reuse immutable page images and recognized body text, not an OCR rerun.
        shutil.copytree(source, destination, ignore=shutil.ignore_patterns('.lock','document.*'))
        target = Store(destination)
        with target.locked():
            manifest['parent_manifest_sha256'] = digest_file(source/'manifest.json')
            manifest['settings']['formula_regions_version'] = REGION_VERSION
            manifest['status'] = 'repairing'
            atomic_json(destination/'manifest.json', manifest)
            for number in manifest['selected_pages']:
                page = original.verify_page(manifest['pages'][str(number)])
                assets = {asset['path']:asset for asset in page['assets']}
                with Image.open(source/page['original_page']) as page_image:
                    for block in page['ordered_blocks']:
                        if block['kind'] != 'formula':
                            continue
                        asset = preserve_formula_region(block, page_image, page['size'], target, command, manifest['settings']['language'])
                        assets[asset['path']] = asset
                        warning = f"{block['stable_id']}: equation label is not recognized; consult original crop."
                        if block.get('equation_label'):
                            page['warnings'] = [text for text in page['warnings'] if text != warning]
                page['assets'] = list(assets.values())
                manifest['pages'][str(number)] = target.checkpoint(number, page)
                atomic_json(destination/'manifest.json', manifest)
            manifest['status'] = 'extracted'
            atomic_json(destination/'manifest.json', manifest)
            export_document(target, manifest)
            return manifest


def main():
    parser=argparse.ArgumentParser(description='Create a new extraction revision with complete formula image bands')
    parser.add_argument('source')
    parser.add_argument('destination')
    args=parser.parse_args()
    repair_bundle(args.source,args.destination,os.environ.get('TESSERACT_CMD','tesseract'))
    print(json.dumps({'event':'repaired','destination':args.destination}),flush=True)


if __name__=='__main__':
    main()
