"""Summarize replay JSONL from stdin, including prompt-cache observations.

Dependency free. Missing cached token counts are reported as unknown.
Rows with errors are counted as failures and excluded from timing/cache stats.
"""
import collections
import json
import statistics
import sys


def stats(values):
    if not values:
        return None
    return {
        "n": len(values),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
    }


def summarize(rows):
    failed = [r for r in rows if r.get("error")]
    valid = [r for r in rows if not r.get("error")]
    durations = {
        name: stats([r[name] for r in valid if isinstance(r.get(name), (int, float))])
        for name in ("first", "visible", "total")
    }

    cache = collections.Counter()
    ratios = []
    prompt_total = cached_total = 0
    for r in valid:
        cached = r.get("cached")
        if cached is None:
            cache["unknown"] += 1
            continue
        if not isinstance(cached, (int, float)):
            cache["unknown"] += 1
            continue
        cache["cold" if cached == 0 else "hit"] += 1
        prompt = r.get("prompt")
        if isinstance(prompt, (int, float)) and prompt > 0:
            ratios.append(cached / prompt)
            prompt_total += prompt
            cached_total += cached

    return {
        "n": len(rows),
        "valid": len(valid),
        "failures": len(failed),
        "outcomes": dict(sorted(collections.Counter(
            str(r.get("error") or r.get("finish") or "unknown") for r in rows).items())),
        "first": durations["first"],
        "visible": durations["visible"],
        "total": durations["total"],
        "cache": {
            "cold": cache["cold"],
            "hit": cache["hit"],
            "unknown": cache["unknown"],
            "ratio": stats(ratios),
            "weighted_ratio": round(cached_total / prompt_total, 4) if prompt_total else None,
        },
    }


def main():
    groups = collections.defaultdict(list)
    total = []
    for line_no, line in enumerate(sys.stdin, 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"invalid JSON on line {line_no}: {exc}")
        if not isinstance(row, dict):
            raise SystemExit(f"line {line_no}: expected JSON object")
        groups[(row.get("case", "unknown"), row.get("mode", "unknown"))].append(row)
        total.append(row)

    for (case, mode), rows in sorted(groups.items()):
        print(json.dumps({"case": case, "mode": mode, **summarize(rows)},
                         ensure_ascii=False, sort_keys=True))
    if len(groups) > 1:
        print(json.dumps({"group": "all", **summarize(total)},
                         ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
