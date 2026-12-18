#!/usr/bin/env python3
"""Edge-case verification of compact Qwen EXL3 against SparkTalk's pinned stock image.

Run in the TensorFold image with a private writable Torch extension cache.
No model checkpoint or network required.
"""

import argparse
import importlib.util
from pathlib import Path
import random
import sys

DIM, INNER, EXPERTS, SLOTS = 2560, 640, 513, 11


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def matrices(k, n, seed):
    # Rotate widths per projection to exercise independently selected K2.
    pieces = []
    for q in range(5, 13):
        t = torch.empty((k // 16, n // 16, 8 * q), device="cuda", dtype=torch.int16).random_(-32768, 32768)
        suh = torch.empty(k, device="cuda", dtype=torch.float16).random_(0, 2).mul_(2).sub_(1).mul_(0.013)
        svh = torch.empty(n, device="cuda", dtype=torch.float16).random_(0, 2).mul_(2).sub_(1)
        pieces.append((t, suh, svh))
    return [pieces[(i + seed) % len(pieces)] for i in range(EXPERTS)]


def route(n):
    # Expert i = 1..31 occupies exactly i positions. Expert 0 is empty.
    # Two lanes skip the output path. Use a distinct nonzero sentinel.
    rng = random.Random(n)
    tail = [i for i in range(1, 32) for _ in range(i)]
    out = []
    for i in range(n):
        out.append([tail[i] if i < len(tail) else 32, *rng.sample(range(33, 512), 7), -1, 513, 512])
    assert all(len(row) == SLOTS for row in out)
    for e in range(32):
        assert sum(e in row for row in out) == e
    return out


def compare(name, base, actual):
    dtype = torch.int16 if base.dtype == torch.float16 else torch.int32
    if not torch.equal(base.view(dtype), actual.view(dtype)):
        dif = (base.view(dtype) != actual.view(dtype)).sum().item()
        raise RuntimeError(f"{name} bit mismatches {dif}/{base.numel()}")


def main():
    global torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-so", type=Path, help="Optional prebuilt tensorfold_exl3_experts_v1.so")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--rows", nargs="+", type=int, default=[512, 513, 1023, 2047, 2048])
    a = p.parse_args()
    assert 512 <= min(a.rows) <= max(a.rows) <= 2048
    import torch
    from tensorfold.cuda.exl3 import experts as ex

    if a.baseline_so:
        ext = load("tensorfold_exl3_experts_v1", a.baseline_so)
        ex._ext = lambda: ext
    stock = Path("/opt/sparktalk-qwen-exl3")
    import os

    os.environ["SPARKTALK_EXL3_TILE_ROWS"] = "16"
    orig = ex.routed
    load("stock_compact_experts", stock / "compact_experts.py").install()
    load("stock_parallel_group", stock / "parallel_group.py").install()
    stock_route = ex.routed
    ex.routed = orig
    sys.path.insert(0, str(a.candidate))
    candidate = load("compact_experts", a.candidate / "compact_experts.py")
    candidate.install(tile_rows=32)
    torch.cuda.manual_seed(1214)
    bank = ex.prepare(
        matrices(DIM, INNER, 0), matrices(DIM, INNER, 1), matrices(INNER, DIM, 2), codebook="mul1"
    )
    scratch = ex.Scratch(bank, max(a.rows), SLOTS)
    print("Loaded", candidate.prefill_profile())
    for n in a.rows:
        x = torch.randn((n, DIM), device="cuda", dtype=torch.bfloat16)
        pick = torch.tensor(route(n), device="cuda", dtype=torch.int32)
        for act_mode, limit in [(1, float("inf")), (1, 0.17), (0, 0.17), (0, float("inf"))]:

            def invoke(fn):
                scratch.y.fill_(-128.0)
                scratch.xd.fill_(-128.0)
                scratch.z.fill_(float("nan"))
                value = fn(x, pick, None, bank, scratch, None, n, limit, act_mode)
                return scratch.xd[: n * SLOTS], value

            ref_xd, ref_y = (t.clone() for t in invoke(stock_route))
            assert torch.isfinite(ref_xd).all().item() and torch.isfinite(ref_y).all().item()
            assert torch.all(ref_y.view(n, SLOTS, DIM)[:, 8:10] == -128).item()
            count = candidate.prefill_profile()["paired_calls"]
            xd, y = invoke(ex.routed)
            assert candidate.prefill_profile()["paired_calls"] == count + 1
            compare("gate-up xd", ref_xd, xd)
            compare("down y", ref_y, y)
            print(f"PASS rows={n} act={act_mode} limit={limit} K2=5..12 xd={xd.numel()} y={y.numel()}")
            del ref_xd, ref_y, xd, y
    print("Final", candidate.prefill_profile())


if __name__ == "__main__":
    main()
