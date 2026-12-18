"""Serve the EXL3 checkpoint with cached vision and a YaRN context view through TensorFold's own HTTP API."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import json
import hashlib
import os

MODEL = 'qwen38fn_exl3'
MTP_DEPTH = 5
MTP_CONFIDENCE = 0.4
EXPERT_PROFILE = 'compact-parallel-v1'
PAIRED_PROFILE = 'paired-prefill-v2'


def install_prefill(variant, tiles, compact):
    """Only the tested 2.68/NG6 pack on GB10 enables the wider prompt kernels."""
    baseline = {'profile': EXPERT_PROFILE, 'tile_rows': 16}
    if tiles == 16:
        compact.install(tile_rows=16)
        return lambda: baseline
    if tiles != 32 or variant != 'sc268':
        raise ValueError('32-row prefill requires the sc268 profile')
    import torch
    if torch.cuda.get_device_capability() != (12, 1):
        compact.install(tile_rows=16)
        return lambda: {**baseline, 'fallback': 'device'}
    # Compilation happens before the engine is loaded. A missing toolchain
    # must not strand an otherwise usable model. Never retry a kernel fault.
    try:
        compact.install(tile_rows=32)
    except (OSError, ImportError, RuntimeError) as error:
        print(f'[sparktalk] paired EXL3 build unavailable, using 16 rows: {error}', flush=True)
        compact.install(tile_rows=16)
        return lambda: {**baseline, 'fallback': 'build'}
    import hc_f16
    hc_f16.install()
    return lambda: {'profile': PAIRED_PROFILE, **compact.prefill_profile(), 'hc_tile': list(hc_f16.TILE)}


def prepare_runtime(source, cache, limit=1048576, *, ng6=None):
    if limit not in (262144, 524288, 1048576):
        raise ValueError('Unsupported context window')
    shards = 6 if ng6 is not None else 7
    required = [f'model-{i:05d}-of-{shards:05d}.safetensors' for i in range(1, shards + 1)] + ['tokenizer.json']
    table = (ng6 if ng6 is not None else source) / 'ngram_embedding.safetensors'
    if not table.is_file() or any(not (source / name).is_file() for name in required):
        raise RuntimeError('Qwen EXL3 checkpoint or NG6 table is incomplete; run model preparation')
    view = cache / ('model-268-ng6-yarn4' if ng6 is not None else 'model-yarn4')
    view.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / 'config.json').read_text())
    text = config['text_config']
    if limit != 262144:
        text['rope_parameters'].update(rope_type='yarn', factor=limit / 262144,
                                      original_max_position_embeddings=262144)
    text['max_position_embeddings'] = config['max_position_embeddings'] = limit
    paths = [p for p in source.iterdir() if p.is_file() and p.name not in ('config.json', table.name)]
    for path in [*paths, table]:
        target = view / path.name
        if target.is_symlink():
            if target.readlink() == path:
                continue
            target.unlink()
        elif target.exists():
            raise RuntimeError(f'Unexpected file in runtime model view: {target.name}')
        target.symlink_to(path)
    temp = view / 'config.json.tmp'
    temp.write_text(json.dumps(config, indent=2))
    temp.replace(view / 'config.json')
    return view


def acquire_runtime(cache):
    """Own this recipe's cache before recovering interrupted extension builds."""
    import fcntl
    cache.mkdir(parents=True, exist_ok=True)
    handle = (cache / 'server.lock').open('a+')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError('Another EXL3 TensorFold server owns this runtime cache') from None
    # The lifetime lock is released by the OS on exit, including SIGKILL.
    # This dedicated cache is not shared with other recipes or build workers.
    extensions = Path(os.environ.get('TORCH_EXTENSIONS_DIR', cache / 'torch-extensions'))
    if extensions.resolve() == (cache / 'torch-extensions').resolve():
        for lock in extensions.glob('*/lock'):
            lock.unlink(missing_ok=True)
    return handle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18024)
    parser.add_argument('--name', default=MODEL)
    parser.add_argument('--kept-prefixes', type=int, choices=(1, 2, 8), default=1)
    parser.add_argument('--cache', type=Path, default=Path('/cache'))
    parser.add_argument('--ng6-from', type=Path, help='Huihui snapshot supplying NG6 for the 2.68bpw trunk')
    parser.add_argument('--mtp4', action='store_true', help='Use the 4-bit MTP tensors from the NG6 donor')
    parser.add_argument('--projection', type=Path, help='Pinned Huihui direction, trunk outputs only')
    args = parser.parse_args()
    runtime_lock = acquire_runtime(args.cache)
    receipt = args.cache / 'runtime-profile.json'
    receipt.unlink(missing_ok=True)
    source = args.model
    if (args.mtp4 or args.projection) and not args.ng6_from:
        parser.error('Projection or MTP substitution requires the 2.68bpw profile')
    swap = nullcontext()
    profile = {'variant': 'abliterated', 'ngram_bits': 6, 'mtp_bits': 4}
    projection = None
    if args.ng6_from:
        from qwen268 import MTP_SHARD, VECTOR_SHA256, direction, use_mtp4, verify_loaded, verify_source
        overlay = verify_source(source, args.ng6_from, args.mtp4)
        profile = {'variant': 'sc268' if args.projection else 'sc268-base'}
        if args.projection:
            from projection import Projection
            projection = Projection(direction(args.projection))
            profile['direction_sha256'] = VECTOR_SHA256
        if args.mtp4:
            profile['variant'] += '-mtp4'
    args.model = prepare_runtime(source, args.cache, ng6=args.ng6_from)
    if args.mtp4:
        swap = use_mtp4(args.model, args.ng6_from / MTP_SHARD, overlay)
    from tokenizers import Tokenizer
    from prepare_vision import prepare
    from tensorfold.cuda.server import App, serve
    from tensorfold.families.qwen4_exp.cuda import engine as engine_module
    from tensorfold.families.qwen4_exp.cuda.graphs import Graphs
    from tensorfold.families.qwen4_exp.cuda.engine import FlashNextEngine
    import time
    engine_module.KEEP = args.kept_prefixes
    capture_metrics = {'captures': 0, 'seconds': 0.0}
    capture = Graphs._capture
    def measured_capture(graphs, fn):
        started = time.perf_counter()
        result = capture(graphs, fn)
        capture_metrics['captures'] += 1
        capture_metrics['seconds'] += time.perf_counter() - started
        return result
    Graphs._capture = measured_capture
    from tensorfold.families.qwen4_exp.cuda.weight_types import draft_token_ids
    vision_cache = args.cache / 'vision-268' if args.ng6_from else args.cache
    os.environ['TENSORFOLD_VISION_WEIGHTS'] = str(prepare(source, vision_cache))
    tok = Tokenizer.from_file(str(args.model / 'tokenizer.json'))
    ids = set(draft_token_ids('default').tolist())
    for token in range(tok.get_vocab_size()):
        if any('\uac00' <= c <= '\ud7a3' for c in tok.decode([token], skip_special_tokens=False)):
            ids.add(token)
    args.cache.mkdir(parents=True, exist_ok=True)
    vocab = args.cache / 'qwen38-exl3-ko-draft-vocab.txt'
    vocab.write_text(''.join(f'{token}\n' for token in sorted(ids)))
    import compact_experts
    from parallel_group import install as install_grouping
    from tensorfold.families.qwen4_exp.cuda import exl3_pack, exl3_mm
    prefill = install_prefill(profile['variant'], int(os.environ.get('SPARKTALK_EXL3_TILE_ROWS', '16')),
                              compact_experts)
    exl3_pack.MOE_WINDOW = exl3_mm.MOE_WINDOW = 2048
    install_grouping()
    # Ordinary tensors can be used from HTTP worker threads as well as the
    # initialization thread. Do not allocate the engine inside inference_mode.
    if projection:
        projection.install()
    with swap:
        engine = FlashNextEngine(args.model, depth=MTP_DEPTH, confidence=MTP_CONFIDENCE, draft_vocab=str(vocab),
                                 max_len=1048576, context_explicit=True, kv_dtype='int8',
                                 streams=2, graphs=True, vision=True, prefetch=False)
    if args.ng6_from:
        profile.update(verify_loaded(engine.w, args.mtp4))
    if projection:
        profile['projection'] = projection.verify(engine.w)
    kernels = prefill()
    sources = ['compact_experts.py', 'parallel_group.py', 'qwen268.py', 'projection.py']
    if kernels['profile'] == PAIRED_PROFILE:
        if kernels['paired_calls'] < 48:
            raise RuntimeError('EXL3 warmup did not exercise the paired prefill kernel')
        sources.extend(['paired_experts.py', 'paired_experts.cu', 'hc_f16.py', 'ngram_gather.py'])
    print('[sparktalk] EXL3 ' + json.dumps(profile), flush=True)
    # Warm the OS file cache without mlocking the 36 GiB n-gram table.
    # Pages can be reclaimed for a large KV cache or an auxiliary model.
    tables = {id(layer.ple.table): layer.ple.table for layer in engine.w.layers if layer.ple is not None}
    for table in tables.values():
        table.prefetch()
    print('[sparktalk] n-gram file cache warmed; pages remain reclaimable', flush=True)
    # Attach only after sequential warmup. Random-access advice belongs to
    # this model's mapping and does not affect other processes or the SSD.
    gather = None
    if kernels['profile'] == PAIRED_PROFILE and len(tables) == 1:
        from ngram_gather import attach
        gather = attach(next(iter(tables.values())))
        kernels['ngram'] = {'workers': gather.workers if gather.enabled else 0, 'min_ids': gather.min_ids,
                            'random_access': gather.advised}
    print('[sparktalk] prefill ' + json.dumps(kernels), flush=True)
    app = App(engine, args.model, args.name, default_thinking=False,
              sampling={'temperature': 0}, max_tokens=4096, context_window=1048576,
              vision_max_images=50, vision_image_tokens=16384)
    from tensorfold.cuda import health
    counters = health.of(app)
    snapshot = counters.snapshot
    def with_graph_metrics(app):
        return {**snapshot(app), 'cuda_graphs': dict(capture_metrics), 'kept_prefixes': args.kept_prefixes,
                'exl3_profile': profile, 'exl3_prefill': {**kernels, **prefill()}}
    counters.snapshot = with_graph_metrics
    receipt.write_text(json.dumps({'model': args.name, 'context': engine.context_window, 'exl3_profile': profile,
                                   'kv': engine.kv_dtype, 'depth': engine.depth,
                                   'vision': engine.vision is not None,
                                   'confidence': engine.confidence,
                                   'draft_vocabulary': len(ids),
                                   'expert_tiles': kernels['profile'], 'exl3_prefill': kernels,
                                   'moe_window': engine.w.x3.moe.rows,
                                   'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                                     for name in sources}}, indent=2))
    print('SPARKTALK_QWEN_TENSORFOLD_READY context=1048576 kv=int8 mtp=5 confidence=0.4 '
          f"expert_tiles={kernels['profile']} vision=1", flush=True)
    app.auth = None
    try:
        serve(app, args.host, args.port)
    finally:
        try:
            engine.close()
        finally:
            if gather is not None:
                gather.close()


if __name__ == '__main__':
    main()
