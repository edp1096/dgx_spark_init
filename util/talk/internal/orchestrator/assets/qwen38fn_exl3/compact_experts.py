"""Compact empty EXL3 expert tiles without changing TensorFold's arithmetic.

Source: TensorFold db281878ddb836fd0df510d8771ecb7e0fe47d26 (Apache-2.0).
The 16-row default retains TensorFold's grouped kernel. The opt-in 32-row path
reuses the same decoded weights across two consecutive sets of 16 rows.
"""
import os

import torch
import triton
import triton.language as tl

OPTIMIZATION = 'expert-tile-compaction-v1'
MIN_ROWS = 128
_paired = None
_paired_calls = 0


def prefill_profile():
    """Host dispatch count includes CUDA graph captures and excludes replays."""
    return {
        'tile_rows': 32 if _paired is not None else 16,
        'min_paired_rows': _paired.MIN_PAIRED_ROWS if _paired is not None else None,
        'paired_calls': _paired_calls,
    }


def set_tile_rows(rows):
    """Select the implementation before graph capture. Already captured graphs remain unchanged."""
    global _paired, _paired_calls
    if rows == 32:
        import paired_experts
        paired_experts.extension()
        _paired = paired_experts
    elif rows == 16:
        _paired = None
    else:
        raise ValueError('SPARKTALK_EXL3_TILE_ROWS must be 16 or 32')
    _paired_calls = 0


@triton.jit
def _compact(IDS, COUNT, MEM, OUT_IDS, OUT_COUNT, OUT_MEM,
             R: tl.constexpr, TILES: tl.constexpr, WIDTH: tl.constexpr):
    u = tl.program_id(0)
    if u < tl.load(COUNT):
        tile = tl.arange(0, TILES)
        first = tl.load(MEM + u * R + tile * WIDTH, tile * WIDTH < R, other=-1)
        live = first >= 0
        count = tl.sum(live.to(tl.int32), 0)
        base = tl.atomic_add(OUT_COUNT, count)
        rank = tl.cumsum(live.to(tl.int32), 0) - 1
        expert = tl.load(IDS + u)
        tl.store(OUT_IDS + base + rank, expert, live)
        lane = tl.arange(0, WIDTH)
        source = tile[:, None] * WIDTH + lane[None, :]
        value = tl.load(MEM + u * R + source,
                        (source < R) & live[:, None], other=-1)
        tl.store(OUT_MEM + (base + rank[:, None]) * WIDTH + lane[None, :],
                 value, live[:, None])


class _ScratchView:
    def __init__(self, scratch, ids, count, members):
        self.__dict__.update(scratch.__dict__)
        self.compact_ids = ids
        self.count = count
        self.compact_members = members

    def window(self, rows):
        return self.compact_ids, self.compact_members


def install(tile_rows=None):
    """Install before engine initialization. Only the 32-row opt-in compiles extra CUDA code."""
    from tensorfold.cuda.exl3 import experts as expert_module
    original = expert_module.routed
    if getattr(original, '_sparktalk_compact', False):
        return original._sparktalk_original

    if tile_rows is None:
        tile_rows = int(os.environ.get('SPARKTALK_EXL3_TILE_ROWS', '16'))
    set_tile_rows(tile_rows)

    def routed(x, pick, wts, ex, s, out, R, limit=float('inf'),
               act_mode=expert_module.ACT_F32, group=True):
        global _paired_calls
        if R < MIN_ROWS or R > s.rows or not group:
            return original(x, pick, wts, ex, s, out, R, limit, act_mode, group)
        ids, members = s.window(R)
        expert_module._ext().group(pick, ids, s.count, members, R, s.slots, ex.count)
        paired = _paired
        use_pair = (paired is not None and wts is None and paired.supports(ex, s, R))
        width = 32 if use_pair else 16
        # Sum ceil(n_expert/width) <= ceil(total_members/width) + expert_count.
        # One allocation per width at the maximum window keeps addresses
        # stable for all previously captured CUDA graphs.
        bound = min(ids.numel() * triton.cdiv(R, width),
                    triton.cdiv(R * s.slots, width) + ids.numel())
        if not hasattr(s, '_tile_buffers'):
            s._tile_buffers = {}
        buffers = s._tile_buffers.get(width)
        if buffers is None:
            capacity = triton.cdiv(s.rows * s.slots, width) + s.count_experts
            buffers = (torch.empty(capacity, device=x.device, dtype=torch.int32),
                       torch.empty(1, device=x.device, dtype=torch.int32),
                       torch.empty((capacity, width), device=x.device, dtype=torch.int32))
            s._tile_buffers[width] = buffers
        compact_ids, compact_count, compact_members = buffers
        compact_ids, compact_members = compact_ids[:bound], compact_members[:bound]
        compact_count.zero_()
        _compact[(ids.numel(),)](
            ids, s.count, members, compact_ids, compact_count, compact_members,
            R, triton.next_power_of_2(triton.cdiv(R, width)), width, num_warps=4)
        view = _ScratchView(s, compact_ids, compact_count, compact_members)
        if use_pair:
            result = paired.routed(expert_module._ext(), x, pick, ex, view, R, limit, act_mode)
            _paired_calls += 1
            return result
        # Worklist order can vary; all tiles write disjoint output addresses.
        return original(x, pick, wts, ex, view, out, R, limit, act_mode, False)

    routed._sparktalk_compact = True
    routed._sparktalk_original = original
    expert_module.routed = routed
    return original
