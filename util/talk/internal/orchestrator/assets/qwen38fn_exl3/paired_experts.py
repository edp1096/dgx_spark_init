"""Paired EXL3 prefill tiles for Qwen3.8 Flash Next on a single Spark.

TensorFold db281878 retains its own routing, input transform and slot
combination. The extension fuses the two expert projections with their
respective output transforms, using the same split and reduction order.
"""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

MIN_PAIRED_ROWS = 512


@lru_cache(maxsize=1)
def extension():
    from tensorfold.cuda.exl3 import experts
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_suffix('.cu')
    upstream = Path(experts.__file__).parent
    digest = sha256(source.read_bytes() + (upstream / 'experts_grouped.cuh').read_bytes())
    return load(
        name='sparktalk_q38_paired_exl3_' + digest.hexdigest()[:12],
        sources=[str(source)],
        extra_include_paths=[str(upstream)],
        extra_cuda_cflags=['-O3', '-lineinfo'],
        verbose=False,
    )


def supports(ex, s, rows):
    """Inspect host-side metadata only. Each layer may contain multiple bit widths."""
    return (MIN_PAIRED_ROWS <= rows <= min(s.rows, 2048)
            and ex.cb == 2 and ex.dims == 2560 and ex.width == 640
            and ex.count == s.count_experts == 513 and s.slots == 11
            and s.cfg_gu == (8, 4, 4, 1) and s.cfg_d == (8, 4, 1, 1)
            and 5 <= ex.k2_gu[0] <= ex.k2_gu[1] <= 12
            and 5 <= ex.k2_d[0] <= ex.k2_d[1] <= 12)


def routed(ext, x, pick, ex, s, rows, limit, act_mode):
    """Return per-slot fp32 outputs for a compact 32-member worklist."""
    paired = extension()
    slots = s.slots
    p = rows * slots
    ids, members = s.window(rows)
    ext.rot_in(x, x.stride(0), pick, ex.suh_g, ex.suh_u, s.xg, s.xu, rows, ex.dims, slots, ex.count)
    paired.gateup(s.xg, s.xu, ex.gate_ptr, ex.up_ptr, ex.gate_k2, ex.up_k2, ids, s.count, members,
                  ex.svh_g, ex.svh_u, ex.suh_d, s.xd, p, slots, float(limit), act_mode)
    paired.down(s.xd, ex.down_ptr, ex.down_k2, ids, s.count, members, ex.svh_d, s.y, p, slots)
    return s.y[:p]
