"""Capture synthetic tool turns with the current Talk server in an isolated Go test."""

import argparse
import json
import os
import re
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def freeze_date(request):
    """Keep session_title metadata stable across days and host time zones."""
    message = request["messages"][0]
    if message["role"] != "system":
        raise ValueError("Missing synthetic system message")
    pattern = (
        r'\{"manual":false,"server_date":"[^"]+","title":"test","utc_offset":"[^"]+","yymmdd":"[0-9]{6}"\}'
    )
    frozen = (
        '{"manual":false,"server_date":"2026-12-16","title":"test","utc_offset":"+09:00","yymmdd":"261216"}'
    )
    message["content"], count = re.subn(pattern, frozen, message["content"])
    if count != 1:
        raise ValueError("Expected one synthetic session_title metadata object")


def capture(output):
    base = Path(__file__).resolve().parent
    root = base.parents[1]
    output = output.resolve()
    output.mkdir(mode=0o700)
    with TemporaryDirectory() as tmp:
        overlay = Path(tmp) / "overlay.json"
        target = root / "internal/server/pp_isolated_test.go"
        overlay.write_text(json.dumps({"Replace": {str(target): str(base / "fixture.go.txt")}}))
        subprocess.run(
            [
                "go",
                "test",
                "-vet=off",
                "-overlay=" + str(overlay),
                "-count=1",
                "./internal/server",
                "-run",
                "^TestIsolatedPP$",
            ],
            cwd=root,
            check=True,
            env=dict(os.environ, PP_FIXTURE=str(output)),
        )

    for mode in ("error", "success"):
        folder = output / mode
        first, second = (json.loads((folder / f"after-{i}.json").read_bytes()) for i in (1, 2))
        for i, body in enumerate((first, second), 1):
            freeze_date(body)
            (folder / f"after-{i}.json").write_text(json.dumps(body, ensure_ascii=False))
        assert first["tools"] == second["tools"]
        # Reconstruct the former second round. Keep the messages byte-for-byte identical.
        tools = second["tools"]
        second["tools"] = [t for t in tools if t["function"]["name"] != "workflow_start"]
        assert len(second["tools"]) + 1 == len(tools)
        for i, body in enumerate((first, second), 1):
            (folder / f"before-{i}.json").write_text(json.dumps(body, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for two synthetic fixture sets")
    capture(parser.parse_args().output)
