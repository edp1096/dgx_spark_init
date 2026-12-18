"""Wider prefill tiles for TensorFold db281878 Qwen Flash-Next FP16 hyper-connections.

Use TensorFold's kernels, K steps and exact split counts. Decode, graph capture
and unsupported shapes retain the unmodified paths, including F16.partials.
"""

import torch
import triton

from tensorfold.families.qwen4_exp.cuda import exl3_mm as mm

# Rows, columns, warps and stages. Each dot still consumes 64 K elements.
TILE = (128, 64, 8, 3)
SHAPES = {(10240, 324): 16, (10240, 320): 32, (320, 10240): 1}
MIN_ROWS = 512
MAX_ROWS = 2048


def eligible(q, x, out):
    if (
        x.ndim != 2
        or not MIN_ROWS <= x.shape[0] <= MAX_ROWS
        or SHAPES.get((q.k, q.n)) != q.sk
        or x.shape[1] != q.k
        or out.shape != (x.shape[0], q.n)
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16)
        or q.w.dtype != torch.float16
        or q.w.shape != (q.n, q.k)
        or not q.w.is_contiguous()
        or out.dtype not in (torch.bfloat16, torch.float16)
        or x.device != q.w.device
        or x.device != out.device
        or x.stride(1) != 1
        or out.stride(1) != 1
        or x.stride(0) < q.k
        or out.stride(0) < q.n
    ):
        return False
    if q.sk > 1:
        # The model-wide EXL3 scratch serves one operation at a time on one
        # stream. MoE z only holds transient pre-epilogue sums. The next
        # hyper-connection reads the routed outputs from a separate tensor.
        z = getattr(getattr(q.sc, 'moe', None), 'z', None)
        if (
            z is None
            or z.dtype != torch.float32
            or z.device != x.device
            or z.ndim != 1
            or not z.is_contiguous()
            or z.numel() < x.shape[0] * q.n * q.sk
        ):
            return False
    return not torch.cuda.is_current_stream_capturing()


def compute(q, x, out, tile=TILE):
    """Apply one full-window projection and, for split K, sum slices in order."""
    rows = x.shape[0]
    bm, bn, warps, stages = tile
    split = q.sk > 1
    part = q.sc.moe.z[: q.sk * rows * q.n].view(q.sk, rows, q.n) if split else out
    grid = triton.cdiv(rows, bm), triton.cdiv(q.n, bn), q.sk
    mm._f16_mm[grid](
        x,
        q.w,
        part,
        rows,
        q.n,
        x.stride(0),
        q.n if split else out.stride(0),
        K=q.k,
        KS=q.k // q.sk,
        BM=bm,
        BN=bn,
        BK=64,
        F32=split,
        num_warps=warps,
        num_stages=stages,
    )
    if split:
        mm._reduce[(rows, triton.cdiv(q.n, 256))](
            part, out, rows, q.n, out.stride(0), SK=q.sk, BLOCK=256, num_warps=2
        )
    return out


def install():
    """Install once at startup, before TensorFold captures decode graphs."""
    original = mm.F16.__call__
    if getattr(original, '_sparktalk_hc', False):
        return
    if original is not mm.F16.prefill or any(mm.f16_split(n, k) != sk for (k, n), sk in SHAPES.items()):
        raise RuntimeError('Unexpected TensorFold F16 implementation')

    def project(self, x, out):
        if not eligible(self, x, out):
            return original(self, x, out)
        return compute(self, x, out)

    project._sparktalk_hc = True
    # _down_act calls F16 directly even for prompts. _mm uses F16.prefill.
    mm.F16.__call__ = project
    mm.F16.prefill = project
