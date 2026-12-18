"""Offline numerical and CUDA graph checks for the Qwen 2.68 adapter."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from projection import Projection, project
from qwen268 import direction


def check(path):
    values = direction(path)
    assert math.isclose(math.hypot(*values), 1.0, abs_tol=1e-6)
    torch.manual_seed(2216)
    vector = torch.tensor(values, device='cuda', dtype=torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    for shape in [(1, 2560), (6, 2560), (12, 11, 2560), (129, 11, 2560), (2048, 2560)]:
        for dtype in [torch.bfloat16, torch.float32]:
            x = torch.randn(*shape, dtype=dtype, device='cuda')
            ref = x.clone().float()
            reference = ref - (ref @ vector).unsqueeze(-1) * vector
            project(x, vector)
            delta = (x.float() - reference).norm() / reference.norm()
            residual = (x.float() @ vector).norm() / (ref @ vector).norm()
            print(dtype, tuple(shape), 'relative error', float(delta), 'residual', float(residual))
            assert torch.isfinite(x).all()
            assert delta < (0.004 if dtype == torch.bfloat16 else 1e-6)
            assert residual < (0.015 if dtype == torch.bfloat16 else 2e-5)

    # Same command graph replays for different inputs. The draft branch
    # is a separate layer with index -1 even when no mtp flag is passed.
    projection = Projection(values)
    w = SimpleNamespace(x3=True, comm=None)
    layer = SimpleNamespace(index=0)
    buf = SimpleNamespace(prefill=False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        y = torch.randn(6, 11, 2560, device='cuda')
        wt = torch.randn(6, 11, device='cuda')
        saved = wt.clone()
        draft = y.clone()
        projection._apply(SimpleNamespace(index=-1), w, buf, 6, (2, y, wt), True)
        assert torch.equal(y, draft)
        projection._apply(layer, w, buf, 6, (2, y, wt), True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            projection._apply(layer, w, buf, 6, (2, y, wt), True)
        for i in range(5):
            ref = torch.randn_like(y)
            y.copy_(ref)
            graph.replay()
            expected = ref - (ref @ vector).unsqueeze(-1) * vector
            torch.testing.assert_close(y, expected, atol=1e-5, rtol=1e-5)
            assert torch.equal(wt, saved)
    torch.cuda.current_stream().wait_stream(stream)
    w.layers = list(range(48))
    w.mtp = SimpleNamespace(layer=SimpleNamespace(index=-1))
    # Verify every branch in both modes. Missing even one should fail closed.
    for i in range(48):
        layer.index = i
        for buf.prefill in (True, False):
            for moe in (True, False):
                if i == 47 and not buf.prefill and not moe:
                    try:
                        projection.verify(w)
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("Accepted incomplete coverage")
                result = (2, y, wt) if moe else (1, draft[:, 0].contiguous())
                projection._apply(layer, w, buf, 6, result, moe)
    assert projection.verify(w)['writers'] == 144 and len(projection.paths) == 192
    print('PASS, 5 graph replays, draft and routing weights unchanged, 192 paths')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('vector', type=Path)
    check(parser.parse_args().vector)
