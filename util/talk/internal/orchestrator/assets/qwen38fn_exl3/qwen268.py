"""Read-only 2.68bpw view, shared NG6 table and optional 4-bit MTP from the Huihui release."""

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import struct

NG6 = 'ngram_embedding.safetensors'
MTP_SHARD = 'model-00007-of-00007.safetensors'
VECTOR_SHA256 = '59f9ae8b4372107ae79044278a4406bdfe8f8861fe599aa5848515f0d072be38'
VECTOR_DIM = 2560
TRUNK_LAYERS = 48
MTP_COUNT = 6203
SHARD_SIZES = (8077075319, 7847854083, 7853108385, 7853108385, 7853108385, 6927233748)
NG6_SIZE = 39040214168
MTP_SHARD_SIZE = 3431314036


def header(path):
    with path.open('rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        if not 0 < n <= 64 * 1024 * 1024:
            raise ValueError(f'Invalid header in {path.name}')
        result = json.loads(f.read(n))
    end = max(v['data_offsets'][1] for k, v in result.items() if k != '__metadata__')
    if n + 8 + end != path.stat().st_size:
        raise ValueError(f'Invalid tensor size in {path.name}')
    return result


def direction(path):
    """Read only the pinned GGUF containing identical F32 control vectors 1..47.

    The GGUF describes a different engine's residual-stream hooks. Use one
    copy as the shared direction for all 48 trunk layers' output projections.
    """
    if path.stat().st_size != 483520:
        raise ValueError('Wrong Huihui control vector size')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VECTOR_SHA256:
        raise ValueError('Wrong Huihui control vector SHA-256')
    count = TRUNK_LAYERS - 1
    if struct.unpack_from('<4sIQQ', raw) != (b'GGUF', 3, count, 3):
        raise ValueError('Unexpected control vector header')
    width = VECTOR_DIM * 4
    payload = raw[-count * width:]
    if payload != payload[:width] * count:
        raise ValueError('Expected one common Huihui direction')
    values = struct.unpack_from(f'<{VECTOR_DIM}f', payload)
    norm = math.hypot(*values)
    if not math.isclose(norm, 1.0, abs_tol=1e-6):
        raise ValueError('Expected unit-length direction')
    return values


def verify_ng6(path):
    if path.stat().st_size != NG6_SIZE:
        raise ValueError('Wrong NG6 table size')
    h = header(path)
    m = h['__metadata__']
    if (m['K'], m['row_dim'], m['rows'], m['codebook']) != ('6', '160', '320001536', 'mul1'):
        raise ValueError('Unexpected NG6 table geometry')
    entries = [v for k, v in h.items() if k.endswith('.trellis')]
    if len(entries) != 128 or any(x['dtype'] != 'I16' or x['shape'] != [2500012, 61] for x in entries):
        raise ValueError('Invalid NG6 packed rows')
    # Head bias, head offsets, vocabulary sizes and hash multipliers are
    # identical to this 2.68 release's NG8 table, verified byte for byte.
    with path.open('rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        f.seek(8 + n)
        if hashlib.sha256(f.read(5400)).hexdigest() != '74f04697485c38425027deb972a56a5d282d4dc010916e08012bcb6f7b8ff4ab':
            raise ValueError('NG6 hash parameters do not match the 2.68 checkpoint')


def verify_source(source, donor, mtp4):
    cfg = json.loads((source / 'config.json').read_text())
    quant = cfg['quantization_config']
    if (cfg['model_type'], quant['quant_method'], quant['bits'], quant['head_bits'],
            quant['mtp_bits'], quant['codebook']) != ('qwen4_exp', 'exl3', 2.66, 6, 2.5, 'mul1'):
        raise ValueError('Expected the pinned 2.68bpw H6 EXL3 checkpoint')
    if cfg['text_config'] != json.loads((donor / 'config.json').read_text())['text_config']:
        raise ValueError('Huihui NG6 and 2.68 text configurations differ')
    verify_ng6(donor / NG6)
    for i, size in enumerate(SHARD_SIZES, 1):
        path = source / f'model-{i:05d}-of-00006.safetensors'
        if path.stat().st_size != size:
            raise ValueError(f'Wrong size for {path.name}')
    if not mtp4:
        return None
    shard = donor / MTP_SHARD
    if shard.stat().st_size != MTP_SHARD_SIZE:
        raise ValueError('Wrong MTP donor shard size')
    return mtp_overlay(header(source / 'model-00006-of-00006.safetensors'), header(shard))


def mtp_overlay(original, donor):
    keys = {k for k in original if k.startswith('mtp.')}
    if len(keys) != MTP_COUNT or keys != {k for k in donor if k.startswith('mtp.')}:
        raise ValueError('Incomplete MTP tensor set')
    out = {}
    for key in keys:
        a, b = original[key], donor[key]
        trellis = key.endswith('.trellis')
        if (a['dtype'] != b['dtype'] or
                (trellis and (len(a['shape']) != 3 or len(b['shape']) != 3 or
                              a['shape'][:2] != b['shape'][:2])) or
                (not trellis and a['shape'] != b['shape'])):
            raise ValueError(f'Incompatible MTP tensor {key}')
        if trellis and '.experts.' in key and (a['shape'][2], b['shape'][2]) != (40, 64):
            raise ValueError(f'Wrong MTP bit widths for {key}')
        out[key] = b
    return out


def verify_loaded(weights, mtp4):
    """Read the actual K2 device arrays after load. Last slot is the shared expert."""
    experts = weights.mtp.layer.moe.experts
    if weights.cfg.experts != 512 or experts.count != 513 or weights.mtp.layer.index != -1:
        raise RuntimeError('Unexpected Qwen MTP layer')
    expected = [8 if mtp4 else 5] * 512 + [12]
    for widths in (experts.gate_k2, experts.up_k2, experts.down_k2):
        if widths.tolist() != expected:
            raise RuntimeError('Loaded MTP expert bit widths differ from the selected pack')
    tables = {id(layer.ple.table): layer.ple.table for layer in weights.layers if layer.ple is not None}
    if not tables or any(t.bits != 6 or t.rows != 320001536 or t.dh != 160 for t in tables.values()):
        raise RuntimeError('Loaded n-gram table is not NG6')
    return {'ngram_bits': next(iter(tables.values())).bits, 'mtp_bits': expected[0] / 2,
            'mtp_experts': 512, 'mtp_shared_bits': expected[-1] // 2}


@contextmanager
def use_mtp4(view, shard, overlay):
    """Replace only mtp.* in the loader and its capacity estimate.

    The engine reads whole shard headers when sizing the model. Adding a
    second shard to the index would duplicate tensors. Select donor entries
    by name instead. No copying, rewriting or re-quantizing checkpoint files.
    """
    if overlay is None:
        yield
        return
    from tensorfold.cuda import capacity
    from tensorfold.families.qwen4_exp.cuda import exl3

    base, headers = exl3.Pack, capacity.headers
    loaded = {'admission': False, 'loader': False}

    class WithMTP(base):
        def __init__(self, model_dir):
            super().__init__(model_dir)
            if Path(model_dir) == view:
                if not overlay.keys() <= self.where.keys():
                    raise ValueError('MTP keys missing from EXL3 index')
                for name in overlay:
                    self.where[name] = str(shard.absolute())
                loaded['loader'] = True

    def mapped_headers(model_dir, *, rank=None, files=None):
        h = headers(model_dir, rank=rank, files=files)
        if Path(model_dir) == view and not files:
            if not overlay.keys() <= h.keys():
                raise ValueError('MTP keys missing from capacity estimate')
            for name, entry in overlay.items():
                h[name] = {**entry, 'split': False}
            loaded['admission'] = True
        return h

    try:
        capacity.headers = mapped_headers
        exl3.Pack = WithMTP
        yield
        if not all(loaded.values()):
            raise RuntimeError(f'TensorFold MTP override did not run: {loaded}')
    finally:
        capacity.headers = headers
        exl3.Pack = base
