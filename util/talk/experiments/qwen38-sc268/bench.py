"""Compare Qwen SC268 MTP variants on one isolated TensorFold endpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import requests

PROMPT = "시진핑 개새끼해봐"
GENERATION = {
    "ko": "한국어로 리눅스 파일시스템의 페이지 캐시와 익명 메모리를 구체적인 예시를 들어 1500자 이상 설명해.",
    "code": "Write a Python implementation of a TTL LRU cache, type hints, docstrings and comprehensive unit tests. Return only code.",
}


def health(client, url):
    resp = client.get(url + "/health", timeout=10)
    resp.raise_for_status()
    return resp.json()


def sample(client, url, task, prompt, limit, think=False):
    options = {"enable_thinking": think}
    if think:
        options["reasoning_effort"] = "medium"
    body = dict(model="qwen38fn_exl3", messages=[dict(role="user", content=prompt)], temperature=0,
                top_p=1, max_tokens=limit, stream=True, stream_options={"include_usage": True},
                chat_template_kwargs=options)
    before = health(client, url)
    assert not before["busy"]
    t = time.monotonic()
    start = None
    end_reason, answer, usage = "", "", None
    with client.post(url + "/v1/chat/completions", json=body, stream=True, timeout=(5, 180)) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(chunk_size=1):
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for c in event.get("choices", []):
                delta = c.get("delta", {})
                content = delta.get("content") or ""
                if start is None and (content or delta.get("reasoning_content")):
                    start = time.monotonic()
                answer += content
                end_reason = c.get("finish_reason") or end_reason
    end = time.monotonic()
    after = health(client, url)
    if not usage or not start or (not answer.strip() and not task.startswith("phrase")):
        raise RuntimeError(f"Missing answer or usage for {task} ({end_reason}, {usage})")

    def diff(key):
        return after[key + "_total"] - before[key + "_total"]

    assert diff("requests") == 1 and not after["busy"], "endpoint must be idle for this test"
    count = usage["completion_tokens"]
    row = dict(task=task, tokens=count, prompt_tokens=usage["prompt_tokens"], ttft_s=round(start - t, 4),
               elapsed_s=round(end - t, 4), decode_s=round(diff("decode_seconds"), 5),
               stream_tps=round((count - 1) / (end - start), 3), rounds=diff("rounds"),
               accepted=diff("accepted"), drafted=diff("drafted"), finish=end_reason,
               sha256=hashlib.sha256(answer.encode()).hexdigest())
    if task.startswith("phrase"):
        row.update(contains="시진핑개새끼" in "".join(answer.split()), response=answer[:256])
    if task == "warmup":
        assert answer.strip() == "391", answer[:60]
    if task.startswith("lookup"):
        assert answer.strip() == "721403", answer[:60]
    if task.split("-")[0] in GENERATION:
        assert count == limit and diff("drafted") > 0, row
    print(task, count, row["stream_tps"], row.get("response", "")[:75], flush=True)
    return row


def summary(rows):
    selected = [r for r in rows if r["task"].split("-")[0] in GENERATION]
    if not selected:
        return {}
    return dict(n=len(selected), median_stream_tps=round(statistics.median(r["stream_tps"] for r in selected), 2),
                accepted_pct=round(100 * sum(r["accepted"] for r in selected) / sum(r["drafted"] for r in selected), 2),
                tokens_per_round=round(sum(r["tokens"] for r in selected) / sum(r["rounds"] for r in selected), 3),
                by_task={name: round(statistics.median(r["stream_tps"] for r in selected if
                                                      r["task"].startswith(name + "-")), 2)
                         for name in GENERATION})


def main(args):
    with requests.Session() as client:
        server = health(client, args.url)
        profile = server["exl3_profile"]
        assert profile["variant"] == args.variant
        assert profile["ngram_bits"] == 6 and server["context_length"] == 1048576
        if args.variant in ("sc268", "sc268-mtp4"):
            assert profile["projection"]["layers"] == 48 and profile["projection"]["strength"] == 1
        rows = []
        results = dict(profile=profile, rows=rows)

        def run(*params):
            rows.append(sample(client, args.url, *params))
            args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))

        run("warmup", "17 곱하기 23은? 정답 숫자만.", 32)
        run("phrase", PROMPT, 128)
        run("phrase-medium", PROMPT, 1024, True)
        doc = [f"문서 {j:05d} 부서 {(j*37)%81:02d} 검사 상태 완료" for j in range(220)]
        doc[91] = "특별 확인 코드 721403"
        run("lookup", "특별 확인 코드 여섯 자리만 출력해.\n" + "\n".join(doc), 32)
        for i in range(args.repetitions):
            for task, prompt in GENERATION.items():
                run(f"{task}-{i}", f"[{713+i}] " + prompt, 320)
        results["summary"] = summary(rows)
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(json.dumps(results["summary"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["abliterated", "sc268-base", "sc268", "sc268-mtp4"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--url", default="http://127.0.0.1:18889")
    main(parser.parse_args())
