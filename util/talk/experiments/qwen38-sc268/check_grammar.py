"""Exercise TensorFold's structured reply path with the Qwen tokenizer, without model weights."""

import argparse
import gc
import json
import weakref
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch
from tensorfold.engine import grammar
from tokenizers import Tokenizer


def closed(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def request(ids):
    # Mirror documentEntityTermSchema and the required entries/terms translation protocol.
    name = dict(type="string", minLength=1, maxLength=96)
    term = closed({
        "evidence": closed({"id": dict(type="string", enum=ids),
                            "quote": dict(type="string", minLength=1, maxLength=192)}),
        "kind": dict(type="string", enum=["person", "animal", "place", "organization", "work", "term", "unknown"]),
        "source": name, "target": name,
    })
    schema = closed({"entries": closed({key: {"type": "string"} for key in ids}),
                     "terms": dict(type="array", maxItems=16, items=term)})
    # Go's encoding/json sorts map keys, including nested schema properties.
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "document_translation", "strict": True, "schema": json.loads(json.dumps(schema, sort_keys=True))}}}


def check(model, rounds):
    assert version("xgrammar") == "0.2.8"
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    stops = json.loads((model / "generation_config.json").read_text())["eos_token_id"]
    owner = SimpleNamespace(model_dir=model, stop_ids=stops)

    def encode(entries, terms):
        text = json.dumps({"entries": entries, "terms": terms}, ensure_ascii=False, separators=(",", ":"))
        return tokenizer.encode(text, add_special_tokens=False).ids

    # Exercise the original failing size, the split sizes and changing request-local IDs.
    sizes = (262, 128, 128, 6, 1, 4, 216, 255, 256)
    for i in range(rounds):
        size = sizes[i] if i < len(sizes) else 1 + (17 * i + i // 13) % 128
        ids = [f"p{j + 1:06d}" for j in range(size)]
        body = request(ids)
        why = grammar.refusal(body, owner)
        assert why is None, why
        entries = dict.fromkeys(ids, "서울의 아침입니다.")
        terms = [{"evidence": {"id": ids[-1], "quote": "Seoul"}, "kind": "place",
                  "source": "Seoul", "target": "서울"}] if i % 2 == 0 else []
        tokens = encode(entries, terms)
        c = grammar.request_constraint(owner, body, None)
        # An evicted grammar must not stay live via the recursive window visitor.
        matcher = weakref.ref(c.m)
        enabled = gc.isenabled()
        gc.disable()
        try:
            w = c.window([0, *tokens[:5]], [-1, 0, 1, 2, 3, 4])
            assert w.tokens[1:] == tokens[:5]
            logits = c.mask(torch.zeros((6, c.vocab)), w)
            for row, token in enumerate(tokens[:6]):
                assert logits[row, token] == 0 and logits[row, stops[0]].isneginf()
            c.advance([*tokens, stops[0]])
            assert c.finished
            del c
            assert matcher() is None, "discarded window retained the grammar matcher"
        finally:
            if enabled:
                gc.enable()
        missing = entries.copy()
        del missing[ids[-1]]
        for invalid in (missing, dict(entries, unexpected="추가")):
            try:
                grammar.request_constraint(owner, body, None).advance([*encode(invalid, terms), stops[0]])
            except grammar.GrammarError:
                continue
            raise AssertionError("accepted the wrong set of translation IDs")
    peak = int(Path("/sys/fs/cgroup/memory.peak").read_text())
    print(json.dumps(dict(accepted=rounds, rejected=2 * rounds, peak_mib=round(peak / 2**20, 1),
                          cache_mib=round(owner.grammars.compiler.get_cache_size_bytes() / 2**20, 1))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--rounds", type=int, default=256)
    args = parser.parse_args()
    if args.rounds < 9:
        parser.error("at least nine rounds are required to cover the boundary cases")
    check(args.model, args.rounds)
