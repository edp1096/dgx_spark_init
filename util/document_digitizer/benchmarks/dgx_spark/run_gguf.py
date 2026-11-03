"""Evaluate patched llama.cpp against the frozen independent OCR references."""
import argparse
import base64
import json
from pathlib import Path
import struct
import time
import urllib.request

REPO = 'AtomicChat/Unlimited-OCR-2-GGUF'
REVISION = 'b2cda9bb25ad9dd5585194a528d66a8f2d068c54'


def request_pages(url, paths, limit, timeout):
    content = []
    for path in paths:
        content += [{'type': 'text', 'text': '<PAGE>'}, {'type': 'image_url', 'image_url': {
            'url': 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()}}]
    content.append({'type': 'text', 'text': 'Multi page parsing.'})
    body = {'messages': [{'role': 'user', 'content': content}], 'temperature': 0,
            'seed': 0, 'max_tokens': limit, 'cache_prompt': False}
    req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--corpus', required=True); p.add_argument('--output', required=True)
    p.add_argument('--url', default='http://127.0.0.1:18943'); p.add_argument('--ids', default='')
    a = p.parse_args(); source = Path(a.corpus); manifest = json.loads(source.read_text())
    output = Path(a.output)
    if output.exists(): raise ValueError('preserve existing measurements: output already exists')
    with urllib.request.urlopen(a.url + '/props', timeout=10) as response:
        props = json.load(response)
    runtime = {'backend': 'llama.cpp', 'precision': 'Q8_0 + F16 projector', 'load_seconds': None,
               'llama_commit': '7aca0d2ea8d92b56911233b822db01f9fbb1ae50',
               'patch_revision': 'c2c2db75c9759a4caa32ea156d2be85111174191',
               'server_props': props, 'attention': 'dense attention with DASH routing mask',
               'mode': 'single_gundam', 'context': 32768, 'special_tokens_preserved': True}
    for case in manifest['cases']:
        if a.ids and case['id'] not in a.ids.split(','): continue
        row = {k: case[k] for k in ('id', 'split', 'group', 'language', 'kind')}
        row.update(repo=REPO, revision=REVISION, corpus_fingerprint=manifest['fingerprint'], runtime=runtime)
        started = time.monotonic()
        try:
            path = source.parent / case['image']
            response = request_pages(a.url, [path], case['max_new_tokens'], case['timeout_seconds'])
            elapsed = time.monotonic() - started
            choice = response['choices'][0]; raw = choice['message']['content']
            truncated = choice['finish_reason'] != 'stop' or raw.count('<PAGE>') != 1 or bool(raw.split('<PAGE>')[0].strip())
            timed_out = elapsed > case['timeout_seconds']
            row.update(status='timeout' if timed_out else 'truncated' if truncated else 'ok',
                       prediction={'raw': raw, 'seconds': elapsed, 'truncated': truncated, 'timed_out': timed_out,
                                   'tokens': response.get('usage', {}).get('completion_tokens'),
                                   'input_tokens': response.get('usage', {}).get('prompt_tokens'),
                                   'image_size': list(struct.unpack('>II', path.read_bytes()[16:24]))},
                       response=response)
        except Exception as exc:
            row.update(status='error', error=repr(exc))
        row['wall_seconds'] = time.monotonic() - started
        with output.open('a') as f: f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps({k: row[k] for k in ('id', 'status', 'wall_seconds')}), flush=True)
        # A timed-out client may leave the single GPU slot busy; never queue further cases blindly.
        if row['status'] == 'error': raise RuntimeError(row['error'])


if __name__ == '__main__': main()
