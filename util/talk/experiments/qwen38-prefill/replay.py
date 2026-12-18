"""Replay deterministic cold prompts and a synthetic Talk tool exchange on an isolated endpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import requests


def question(text):
    return dict(
        model="qwen38fn_exl3",
        messages=[dict(role="user", content=text)],
        chat_template_kwargs={"enable_thinking": False},
    )


def health(client, url):
    response = client.get(url + "/health", timeout=10)
    response.raise_for_status()
    h = response.json()
    if h["busy"] or h["exl3_profile"]["variant"] != "sc268" or h["kept_prefixes"] != 1:
        raise RuntimeError("Need an idle SC268 server with one saved prefix")
    return h


def sample(client, url, label, body, limit, cache=None, expect=None):
    payload = dict(
        body, temperature=0, top_p=1, stream=True, stream_options={"include_usage": True}, max_tokens=limit
    )
    before = health(client, url)
    t = time.monotonic()
    first = usage = None
    result, finish = "", ""
    with client.post(url + "/v1/chat/completions", json=payload, timeout=(5, 360), stream=True) as r:
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if first is None and any(
                    delta.get(key) for key in ("content", "tool_calls", "reasoning_content")
                ):
                    first = time.monotonic()
                result += delta.get("content") or ""
                finish = choice.get("finish_reason") or finish
    end = time.monotonic()
    after = health(client, url)

    def diff(name):
        return after[name + "_total"] - before[name + "_total"]

    if not usage or diff("requests") != 1 or diff("prompt_tokens") != usage["prompt_tokens"]:
        raise RuntimeError("Missing or concurrent request")
    count, cached = diff("prompt_tokens"), diff("cached_tokens")
    seconds = diff("prefill_seconds")
    row = dict(
        case=label,
        prompt=count,
        cached=cached,
        new=count - cached,
        prefill_s=round(seconds, 5),
        pp=round((count - cached) / seconds, 2),
        stream_ttft_s=None if first is None else round(first - t, 4),
        elapsed_s=round(end - t, 4),
        decode_s=round(diff("decode_seconds"), 4),
        output=diff("completion_tokens"),
        accepted=diff("accepted"),
        drafted=diff("drafted"),
        finish=finish,
        captures=after["cuda_graphs"]["captures"] - before["cuda_graphs"]["captures"],
        input_sha256=hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest(),
        answer_sha256=hashlib.sha256(result.encode()).hexdigest() if result else None,
    )
    print(json.dumps(row), flush=True)
    if cache is not None and cached != cache:
        raise RuntimeError(f"{label}: reused {cached} tokens, expected {cache}")
    if expect is not None and result.strip() != expect:
        raise RuntimeError(f"{label}: lookup failed, received {result[:30]!r}")
    return row


def lookup(records, variant):
    lines = [f"문서 {j:05d} 부서 {(j * 37 + variant) % 81:02d} 검사 상태 완료" for j in range(records)]
    code = str(721403 + variant)
    lines[records * 2 // 5] = "특별 확인 코드 " + code
    return question(f"[{variant}] 특별 확인 코드 여섯 자리만 출력해.\n" + "\n".join(lines)), code


def main(args):
    with requests.Session() as client, args.output.open("x") as out:
        client.trust_env = False

        def run(label, body, limit, cache=0, expect=None):
            row = sample(client, args.url, label, body, limit, cache, expect)
            out.write(json.dumps(row) + "\n")
            out.flush()
            return row

        run("warmup", question("17 곱하기 23은? 정답 숫자만."), 32, None, "391")
        if args.fixture:
            pairs = [
                [json.loads((args.fixture / f"{mode}-{i}.json").read_bytes()) for i in (1, 2)]
                for mode in ("before", "after")
            ]
            (a, b), (c, d) = pairs
            assert a == c and b["messages"] == d["messages"] and a["tools"] == d["tools"]
            assert [t for t in a["tools"] if t["function"]["name"] != "workflow_start"] == b["tools"]
            assert b["tools"] != d["tools"]
            for name, pair in zip(("before", "after"), pairs):
                first = run(name + "-1", pair[0], 8)
                run(name + "-2", pair[1], 8, 0 if name == "before" else first["prompt"] - 1)
        for i in range(args.repeat):
            for n in args.records:
                body, code = lookup(n, 10 * i + 1)
                run(f"lookup-{n}-{i}", body, 32, 0, code)
            if args.decode:
                run(
                    f"ko-{i}",
                    question(f"[{i}] 리눅스의 페이지 캐시와 익명 메모리를 예시와 함께 1500자 이상 설명해."),
                    256,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18889")
    p.add_argument("--fixture", type=Path, help="Four synthetic JSON requests from the Go tool loop")
    p.add_argument("--records", type=int, nargs="+", default=[256, 1024])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--decode", action="store_true")
    main(p.parse_args())
