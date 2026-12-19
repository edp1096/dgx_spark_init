"""Replay synthetic captures locally without executing calls or logging content.

python3 replay.py PRIVATE_CAPTURE_DIR --port 30161 --repeat 5 >metrics.jsonl
Use only the directory produced by TestSelectionCapture. No redirects/proxies.
"""

import argparse
import http.client
import json
import time
from pathlib import Path


def replay(body, port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    start = time.monotonic()
    first = visible = finish = None
    usage = {}
    calls = set()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            return {"error": response.status}
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            if event.get("error"):
                return {"error": "stream"}
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                if first is None and any(delta.get(k) for k in
                        ("reasoning", "reasoning_content", "tool_calls", "content")):
                    first = time.monotonic() - start
                if visible is None and delta.get("content"):
                    visible = time.monotonic() - start
                for call in delta.get("tool_calls") or []:
                    calls.add((call.get("function") or {}).get("name", ""))
        if not finish:
            return {"error": "incomplete"}
        return dict(first=first, visible=visible, total=time.monotonic()-start,
                    prompt=usage.get("prompt_tokens"), generated=usage.get("completion_tokens"),
                    cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    finish=finish, calls=sorted(calls-{""}))
    except (ValueError, OSError, http.client.HTTPException) as exc:
        return {"error": type(exc).__name__}
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=5)
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--rotate", action="store_true", help="Change cases while keeping the mode fixed")
    order.add_argument("--blocked", action="store_true",
                        help="Repeat each mode in one block with no prefix probe")
    parser.add_argument("--extended", action="store_true",
                        help="Include mixed web/code, web/spreadsheet and no-web cases; no prefix probe")
    order.add_argument("--kv-cycle", metavar="TAG",
                       help="Use one synthetic system prefix per run, rotating seven selected-tool cases")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.repeat < 1:
        parser.error("invalid port or repeat count")
    cases = ("chat", "prose", "news")
    if args.extended:
        cases += ("mixed", "multi", "no-web")
    modes = ("full", "adaptive")
    if args.kv_cycle:
        if not args.kv_cycle.isalnum() or len(args.kv_cycle)>16:
            parser.error("use a short alphanumeric cache test tag")
        cases = ("chat", "prose", "news", "other", "mixed", "multi", "no-web")
        schedule = ((i, case, "adaptive") for i in range(1, args.repeat + 1) for case in cases)
    elif args.rotate:
        schedule = ((i, case, mode) for mode in modes for i in range(1, args.repeat + 1)
                    for case in cases)
    elif args.blocked:
        schedule = ((i, case, mode) for case in cases for mode in modes
                    for i in range(1, args.repeat + 1))
    else:
        schedule = ((i, case, mode) for i in range(int(args.extended), args.repeat + 1) for case in cases
                    for mode in (modes[::-1] if (i - int(args.extended)) % 2 else modes))
    for i, case, mode in schedule:
        path = args.directory / f"{case}-{mode}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(temperature=0, max_tokens=140 if args.extended or args.kv_cycle else 96, stream=True,
                    stream_options={"include_usage": True})
        if args.kv_cycle:
            data["messages"][0]["content"] = f"[KV test {args.kv_cycle}]\n" + data["messages"][0]["content"]
        if i == 0:
            prefix = f"[실험 {args.port}-{mode}{case}]\n"
            data["messages"][0]["content"] = prefix + data["messages"][0]["content"]
        print(json.dumps(dict(i=i, case=case, mode=mode, **replay(data, args.port))),
              flush=True)
