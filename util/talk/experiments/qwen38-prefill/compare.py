"""Compare two 36-request runs, including TensorFold's generated-token hash."""

import argparse
import json
from pathlib import Path
import re
from statistics import median

SUITES = {"jsonl": 14, "success": 5, "holdout": 17}
MATCH = (
    "case",
    "input_sha256",
    "answer_sha256",
    "prompt",
    "cached",
    "new",
    "output",
    "finish",
    "accepted",
    "drafted",
    "token_hash",
)


def load(prefix):
    rows = []
    for suffix, expected in SUITES.items():
        data = Path(f"{prefix}.{suffix}").read_text().splitlines()
        if len(data) != expected:
            raise ValueError(f"{prefix}.{suffix} has {len(data)} rows, expected {expected}")
        rows.extend(dict(json.loads(line), suite=suffix) for line in data)
    events = [line for line in Path(f"{prefix}.stats").read_text().splitlines() if "done req-" in line]
    if len(events) != len(rows):
        raise ValueError(f"{prefix} has {len(events)} completion logs, expected {len(rows)}")
    for row, line in zip(rows, events, strict=True):
        fields = dict(re.findall(r" (\w+)=([^ ]+)", line))
        for field, key in (
            ("prompt", "prompt"),
            ("cached", "cached"),
            ("output", "tokens"),
            ("finish", "finish"),
        ):
            if str(row[field]) != fields[key]:
                raise ValueError(f"{prefix} {row['case']} log mismatch in {key}")
        if not re.fullmatch("[0-9a-f]{12}", fields["sha"]):
            raise ValueError("Missing generated token hash")
        row["token_hash"] = fields["sha"]
    return rows


def compare(left, right):
    for a, b in zip(left, right, strict=True):
        diff = [key for key in MATCH if a[key] != b[key]]
        if diff:
            raise ValueError(f"{a['suite']}/{a['case']} mismatch in {diff}")
    print(f"Matched {len(left)} requests")
    for label in ("lookup-256-", "lookup-1024-", "boundary-4096"):
        for name, rows in (("baseline", left), ("candidate", right)):
            group = [v for v in rows if v["case"].startswith(label)]
            print(
                name,
                label,
                "median tok/s",
                median(v["pp"] for v in group),
                "median seconds",
                median(v["prefill_s"] for v in group),
            )
    for name, rows in (("baseline", left), ("candidate", right)):
        for row in rows:
            if row["suite"] == "success":
                print(name, row["case"], "prefill seconds", row["prefill_s"], "cached", row["cached"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline")
    p.add_argument("candidate")
    args = p.parse_args()
    compare(load(args.baseline), load(args.candidate))
