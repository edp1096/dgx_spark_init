"""Huihui strength 1.0 on the 48 EXL3 trunk layers of TensorFold db281878.

Apply the same linear projection to each residual-writing output *before*
injection. The input embeddings, PLE, hyper-connection state, draft layer,
vision and head stay untouched. Each row is independent and graph-safe.
"""
from functools import wraps

import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, V, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * WIDTH + i
    valid = i < WIDTH
    x = tl.load(X + offset, mask=valid, other=0).to(tl.float32)
    r = tl.load(V + i, mask=valid, other=0)
    dot = tl.sum(x * r, axis=0)
    tl.store(X + offset, x - dot * r, mask=valid)


def project(x, vector):
    width = vector.numel()
    if (x.shape[-1] != width or not x.is_contiguous() or not x.is_cuda
            or vector.device != x.device or vector.dtype != torch.float32
            or not vector.is_contiguous() or x.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError('Unexpected TensorFold projection layout')
    _project[(x.numel() // width,)](x, vector, WIDTH=width, BLOCK=triton.next_power_of_2(width),
                                   num_warps=4)


class Projection:
    """Attach before the first warm-up/capture in the single-model server."""

    def __init__(self, values):
        self.values = values
        self.vector = None
        self.paths = set()
        self.checked = False

    def _apply(self, layer, w, b, rows, result, moe):
        if layer.index == -1:
            return result  # TensorFold assigns the MTP layer index -1
        if not 0 <= layer.index < 48 or w.x3 is None or w.comm is not None:
            raise RuntimeError('Unexpected Qwen EXL3 layer or execution mode')
        mode, x = result[:2]
        expected = (rows, 11, 2560) if moe else (rows, 2560)
        if mode != (2 if moe else 1) or tuple(x.shape) != expected:
            raise RuntimeError(f'Unexpected EXL3 branch {mode}, shape {tuple(x.shape)}')
        if self.vector is None:
            # Delay GPU allocation until the engine finishes admission and loading.
            self.vector = torch.tensor(self.values, device=x.device, dtype=torch.float32)
        project(x, self.vector)
        if not self.checked:
            self.paths.add((layer.index, moe, bool(b.prefill)))
        return result

    def install(self):
        from tensorfold.families.qwen4_exp.cuda import forward

        def wrap(block, moe):
            if getattr(block, '_sparktalk_projection', False):
                raise RuntimeError('Huihui projection already installed')

            @wraps(block)
            def projected(layer, w, *args, **kwargs):
                # Attention/GDN receive (segs, buffers, rows, ...), MoE gets
                # (buffers, rows). The pinned loader keeps the same addresses
                # for prefill, multi-stream steps and captured solo graphs.
                b, rows = args[:2] if moe else args[1:3]
                result = block(layer, w, *args, **kwargs)
                return self._apply(layer, w, b, rows, result, moe)

            projected._sparktalk_projection = True
            return projected

        forward.gdn_block = wrap(forward.gdn_block, False)
        forward.attn_block = wrap(forward.attn_block, False)
        forward.moe_block = wrap(forward.moe_block, True)

    def verify(self, weights):
        expected = {(i, moe, prefill) for i in range(48) for moe in (False, True) for prefill in (False, True)}
        if (self.paths != expected or len(weights.layers) != 48 or weights.mtp.layer.index != -1):
            raise RuntimeError(f'Incomplete Qwen EXL3 projection coverage ({len(self.paths)}/192)')
        self.checked = True
        return {'strength': 1.0, 'layers': 48, 'writers': 144, 'hidden': 2560,
                'prefill': True, 'decode': True, 'mtp_projected': False}
