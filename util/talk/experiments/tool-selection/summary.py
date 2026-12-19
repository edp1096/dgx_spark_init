"""Read replay JSONL from stdin. Durations in seconds. Exclude i=0 from repeats."""
import collections
import json
import math
import statistics
import sys


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(values)-1)*0.95
    lo, hi = math.floor(pos), math.ceil(pos)
    p95 = ordered[lo]+(ordered[hi]-ordered[lo])*(pos-lo)
    return {k: round(v, 4) for k, v in
            zip(("n", "min", "max", "mean", "median", "p95"),
                (len(values), min(values), max(values), statistics.mean(values),
                 statistics.median(values), p95))}


groups = collections.defaultdict(list)
for line in sys.stdin:
    row = json.loads(line)
    groups[row["case"], row["mode"], "prefix" if row["i"] == 0 else "repeat"].append(row)
for key, rows in sorted(groups.items()):
    valid = [r for r in rows if not r.get("error")]
    metrics = {name: stats([r[name] for r in valid if r.get(name) is not None])
               for name in ("first", "visible", "total", "prompt", "generated", "cached")}
    outcomes = collections.Counter(str(r.get("error") or r["finish"]) for r in rows)
    print(json.dumps(dict(group=key, outcomes=outcomes, **metrics)))
