"""Verify the exact inputs, request counts, stream timings and completion metadata for both engines."""

import argparse
import json
from pathlib import Path
from statistics import median

from timing import cases, fingerprint, payload_for

SUITES = ("plain", "talk", "summaries", "news")
FIELDS = ("prefill_s", "first_event_s", "first_visible_s", "elapsed_s", "pp", "stream_tg", "output")


def verify(data, fixture):
    for suite in SUITES:
        items = cases(suite, fixture)
        for (label, body, cap, _), result in zip(items, data[suite], strict=True):
            if result["case"] != label or result["input_sha256"] != fingerprint(
                payload_for(label, body, cap)
            ):
                raise ValueError(f"{label} input mismatch")
            if not 0 <= result["cached"] < result["prompt"] or result["prefill_s"] <= 0:
                raise ValueError(f"{label} invalid input counts or timing")
            if not 0 < result["first_event_s"] <= result["elapsed_s"]:
                raise ValueError(f"{label} invalid first event")
            visible = result["first_visible_s"]
            if visible is not None and not result["first_event_s"] <= visible <= result["elapsed_s"]:
                raise ValueError(f"{label} invalid first text")
            if not 0 < result["output"] <= cap:
                raise ValueError(f"{label} invalid output count")
            if label.startswith(("korean-", "code-", "translate-", "long-ko-")) and result["output"] != cap:
                raise ValueError(f"{label} did not reach the matched length of {cap} tokens")
            if result["ok"] is False:
                print(f"Failed answer check in {label}")


def summarize(data):
    groups = {}
    for suite in SUITES:
        for row in data[suite]:
            key = row["case"]
            if key == "warm":
                continue
            name = key if key.startswith("article-") else key.rsplit("-", 1)[0]
            groups.setdefault(name, []).append(row)
    output = {}
    for name, group in groups.items():
        values = {"n": len(group)}
        for field in FIELDS:
            v = [item[field] for item in group if item[field] is not None]
            values[field] = round(median(v), 5) if len(v) == len(group) else None
        output[name] = values
    return output


def load(root, model):
    return {
        suite: [json.loads(s) for s in (root / f"{model}.{suite}").read_text().splitlines()]
        for suite in SUITES
    }


def verify_chains(chains, fixture):
    from tool_timing import prepare

    for name in ("fp", "ex"):
        chain = chains[name]
        for i, trial in zip(range(3), chain, strict=True):
            first, stories = prepare(i, fixture)
            steps = trial["steps"]
            payload = payload_for(f"chain-{i}-0", first, 2048)
            if steps[0]["input_sha256"] != fingerprint(payload):
                raise ValueError("Different start of tool chain")
            if trial["trial"] != i or len(steps) > 8 or trial["articles"] > len(stories):
                raise ValueError("Invalid trial metadata")
            if abs(trial["prefill_s"] - sum(r["prefill_s"] for r in steps)) > 1e-4:
                raise ValueError("Inconsistent total prefill")
            if trial["new_tokens"] != sum(r["prompt"] - r["cached"] for r in steps):
                raise ValueError("Inconsistent tool prompt accounting")
            if trial["output"] != sum(r["output"] for r in steps):
                raise ValueError("Inconsistent output token count")
            if not trial["complete"] or not trial["ok"]:
                print(name, i, "incomplete or missing expected items")
            elif not 0 < trial["final_first_s"] <= trial["elapsed_s"]:
                raise ValueError("Invalid final response timing")
        for metric in ("elapsed_s", "final_first_s", "output", "prefill_s", "new_tokens"):
            values = [trial[metric] for trial in chain if trial.get(metric) is not None]
            if values:
                print(name, "tool chain", metric, median(values))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "results", type=Path, help="Directory of fp.* and ex.* JSONL files, or the combined comparison JSON"
    )
    p.add_argument("--fixture", type=Path, default=Path("cases"))
    args = p.parse_args()
    if args.results.is_file():
        combined = json.loads(args.results.read_bytes())
        data = combined["runs"]
        if "tool_chains" in combined:
            verify_chains(combined["tool_chains"], args.fixture)
    else:
        data = {name: load(args.results, name) for name in ("fp", "ex")}
        if any((args.results / f"{name}.chain").exists() for name in ("fp", "ex")):
            chains = {
                name: list(map(json.loads, (args.results / f"{name}.chain").read_text().splitlines()))
                for name in ("fp", "ex")
            }
            verify_chains(chains, args.fixture)
    for name in ("fp", "ex"):
        verify(data[name], args.fixture)
        for group, metrics in summarize(data[name]).items():
            print(name, group, json.dumps(metrics))


if __name__ == "__main__":
    main()
