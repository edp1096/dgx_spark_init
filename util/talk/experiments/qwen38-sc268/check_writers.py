"""Numerically compare a rank-one weight edit and output projection on real EXL3 matrices."""

import argparse
import json
from pathlib import Path

import numpy as np
from qwen268 import direction, header
from tensorfold.cuda.exl3 import format as fmt


def read_weight(model, mapping, key):
    path = model / mapping[key + ".trellis"]
    h = header(path)
    with path.open("rb") as reader:
        offset = int.from_bytes(reader.read(8), "little") + 8

        def data(part):
            name = key + "." + part
            assert mapping[name] == path.name
            info = h[name]
            dtype = {"I16": "<i2", "F16": "<f2", "I32": "<i4"}[info["dtype"]]
            lo, hi = info["data_offsets"]
            reader.seek(offset + lo)
            return np.frombuffer(reader.read(hi - lo), dtype=dtype).reshape(info["shape"])

        def scale(part):
            if key + "." + part + "h" in h:
                return data(part + "h")
            return fmt.unpack_signs(data(part))

        t = data("trellis")
        assert key + ".mul1" in h
        bits = fmt.bits_of(t.shape)
        return bits, fmt.dequantize(t, scale("su"), scale("sv"), bits, "mul1")


def compare(model, direction_path, layers):
    mapping = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    r = np.asarray(direction(direction_path), np.float64)
    rng = np.random.default_rng(737)
    for i in layers:
        base = f"model.language_model.layers.{i}."
        attn = "self_attn.o_proj" if base + "self_attn.o_proj.trellis" in mapping else "linear_attn.out_proj"
        for component in (attn, "mlp.shared_expert.down_proj", "mlp.experts.1.down_proj"):
            bits, w = read_weight(model, mapping, base + component)
            # EXL3 references use [in, out], so edit the second axis.
            x = rng.normal(size=(8, w.shape[0]))
            y = x @ w
            projected = y - (y @ r)[:, None] * r
            before = float(np.linalg.norm(y @ r))
            coeff = w @ r
            for j in range(0, len(w), 256):
                w[j:j+256] -= coeff[j:j+256, None] * r
            reference = x @ w
            rel = float(np.linalg.norm(reference - projected) / np.linalg.norm(reference))
            residual = float(np.linalg.norm(projected @ r) / before)
            assert rel < 1e-10 and residual < 1e-6
            print(json.dumps(dict(layer=i, branch=component, bits=bits, relative_error=rel,
                                  residual_fraction=residual)), flush=True)
            del w


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("vector", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[19, 21, 47])
    opts = parser.parse_args()
    compare(opts.model, opts.vector, opts.layers)
