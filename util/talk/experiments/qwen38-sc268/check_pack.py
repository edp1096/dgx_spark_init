"""Run in the pinned TensorFold image with /hf mounted read-only. No GPU needed."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from tensorfold.cuda import capacity
from tensorfold.families.qwen4_exp.cuda import exl3
from tensorfold.families.qwen4_exp.cuda.weight_types import Config
from launch import prepare_runtime
from qwen268 import MTP_SHARD, NG6, direction, header, mtp_overlay, use_mtp4, verify_ng6, verify_source

LAST = "model-00006-of-00006.safetensors"


def check(source, donor, vector, work, last_only):
    assert len(direction(vector)) == 2560
    original = header(source / LAST)
    overlay = mtp_overlay(original, header(donor / MTP_SHARD))
    verify_ng6(donor / NG6)
    if last_only:
        # Exercise the actual Pack reader while the other shards are in transit.
        # Limit only the scratch index to the available shard.
        view = work
        (view / LAST).symlink_to(source / LAST)
        (view / NG6).symlink_to(donor / NG6)
        index = {"weight_map": {k: LAST for k in original if k != "__metadata__"}}
        (view / "model.safetensors.index.json").write_text(json.dumps(index))
    else:
        assert overlay == verify_source(source, donor, True)
        view = prepare_runtime(source, work, ng6=donor)
        assert (view / NG6).samefile(donor / NG6)
        assert json.loads((view / "config.json").read_text())["max_position_embeddings"] == 1048576
    stock, original_headers = exl3.Pack, capacity.headers
    pack = stock(view)
    before = pack.where.copy()
    cfg = Config.read(source)
    assert cfg.ple_layers == [1]
    table = exl3.NgramTable(pack, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.",
                            cfg.ngram_shards, "cpu")
    cfg.ngram(0).check(table.multipliers, table.head_offsets, table.head_sizes)
    assert (table.bits, table.rows, table.dh) == (6, 320001536, 160)
    # First and last rows in every NG6 segment, including both sides of every boundary.
    loc = np.r_[table.starts[:-1], table.starts[1:] - 1]
    expected = np.vstack([words[j] for j in [0, -1] for words in table.words])
    assert np.array_equal(table.gather(loc), expected)
    old_bytes = new_bytes = 0
    for key, dst in overlay.items():
        f, a, b, _, _ = pack.entry(key)
        assert f == LAST
        old_bytes += b - a
        lo, hi = dst["data_offsets"]
        new_bytes += hi - lo
    # Confirm every direct-read byte range, not just metadata labels.
    sample = "mtp.layers.0.mlp.experts.10.down_proj.trellis"
    assert pack.get(sample).shape[-1] == 40
    pack.release()
    del pack
    with use_mtp4(view, donor / MTP_SHARD, overlay):
        hdr = capacity.headers(view, rank=0)
        extra = capacity.headers(view, files=[view / NG6])
        pack = exl3.Pack(view)
        assert before.keys() == pack.where.keys()
        assert {k for k in before if before[k] != pack.where[k]} == overlay.keys()
        assert not hdr.keys() & extra.keys()
        assert pack.where.keys() == hdr.keys() | extra.keys()
        for key in pack.where:
            f, a, b, dtype, shape = pack.entry(key)
            info = hdr.get(key) or extra[key]
            assert (dtype, shape) == (info["dtype"], info["shape"])
            if key in overlay:
                assert f == str(donor / MTP_SHARD) and info == {**overlay[key], "split": False}
                first = pack.header(f)[0]
                assert [a - first, b - first] == overlay[key]["data_offsets"]
        f, a, b, _, _ = pack.entry(sample)
        tensor = pack.get(sample)
        assert tensor.shape[-1] == 64 and pack.codebook(sample.rsplit(".", 1)[0]) == "mul1"
        with Path(f).open("rb") as reader:
            reader.seek(a)
            assert reader.read(b - a) == tensor.numpy().tobytes()
        pack.release()
    assert exl3.Pack is stock and capacity.headers is original_headers
    print(json.dumps(dict(last_shard_only=last_only, keys=len(pack.where), overlay_keys=len(overlay),
                          original_bytes=old_bytes, donor_bytes=new_bytes, delta=new_bytes - old_bytes,
                          sample_read_verified=True, ng6_rows_checked=len(loc), restored=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "donor", "vector"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--last-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        check(args.source, args.donor, args.vector, Path(d), args.last_only)
