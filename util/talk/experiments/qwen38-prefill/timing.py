"""Measure two isolated TensorFold chat endpoints with identical synthetic requests."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import requests

MODEL = "q38-test"
KO = "한국어로 리눅스 파일시스템의 페이지 캐시와 익명 메모리를 구체적인 예시를 들어 1500자 이상 설명해."
CODE = "Write a Python implementation of a TTL LRU cache, type hints, docstrings and comprehensive unit tests. Return only code."


def question(text, thinking=False):
    kw = dict(enable_thinking=thinking)
    if thinking:
        kw["reasoning_effort"] = "medium"
    return dict(model=MODEL, messages=[dict(role="user", content=text)], chat_template_kwargs=kw)


def cases(group, fixture):
    if group == "plain":
        yield "warm", question("17 곱하기 23은? 정답 숫자만."), 32, "391"
        for i in range(3):
            for title, prompt in [("korean", KO), ("code", CODE)]:
                yield f"{title}-{i}", question(f"[{713 + i}] " + prompt), 320, None
        for i in range(3):
            for count in (256, 1024):
                lines = [
                    f"문서 {j:05d} 부서 {(j * 37 + 10 * i + 1) % 81:02d} 검사 상태 완료" for j in range(count)
                ]
                key = str(721404 + 10 * i)
                lines[count * 2 // 5] = "특별 확인 코드 " + key
                yield (
                    f"lookup-{count}-{i}",
                    question(f"[{10 * i + 1}] 특별 확인 코드 여섯 자리만 출력해.\n" + "\n".join(lines)),
                    32,
                    key,
                )
        lines = [f"문서 {j:05d} 부서 {(j * 37) % 81:02d} 검사 상태 완료" for j in range(3600)]
        for i in range(2):
            yield (
                f"long-ko-{i}",
                question(
                    f"[{3600 - i - 92}] 다음은 검사 이력이다.\n"
                    + "\n".join(lines)
                    + "\n이 기록을 보관할 서버에 대한 질문이다. "
                    + KO
                ),
                320,
                None,
            )

    elif group == "talk":
        # Both requests are static captures. The second does not depend on the first output.
        for i in (1, 2):
            body = json.loads((fixture / f"after-{i}.json").read_bytes())
            yield f"article-{i}", body, 8, None
        for i in range(3):
            prompt = (
                "Translate the following text into natural Korean, preserving every name and quantity.\n"
                + "\n".join(
                    f"Trial {j}: Mia kept {(j * 7 + i) % 25} boxes while Jun carried {j + 11 + i} books back to the library."
                    for j in range(102)
                )
            )
            yield f"translate-{i}", question(prompt), 320, None
        for i in range(2):
            prompt = f"[{42 + i}] 1부터 {1000 + i * 100}까지 3과 5의 공배수는 몇 개야? 답은 숫자만 써."
            yield f"medium-{i}", question(prompt, True), 2048, str((1000 + i * 100) // 15)
        for i in range(2):
            p = question(
                f"[{i}] 아래 자료를 확인한 뒤 get_count 도구를 호출해 서울의 인원 수를 조회해.\n"
                + "서울의 자료에는 인원 수가 누락되어 있다. " * 140
            )
            p["tools"] = [
                dict(
                    type="function",
                    function=dict(
                        name="get_count",
                        description="Get city population",
                        parameters=dict(
                            type="object", properties=dict(city=dict(type="string")), required=["city"]
                        ),
                    ),
                )
            ]
            p["tool_choice"] = "auto"
            yield f"tool-{i}", p, 96, None
            p["messages"] += [
                dict(
                    role="assistant",
                    content="",
                    tool_calls=[
                        dict(
                            id="a",
                            type="function",
                            function=dict(name="get_count", arguments=json.dumps(dict(city="서울"))),
                        )
                    ],
                ),
                dict(role="tool", name="get_count", tool_call_id="a", content='{"count":721403}'),
            ]
            yield f"resume-{i}", p, 96, None
    elif group == "summaries":
        for i in range(2):
            index = 701 + i
            prefix = f"[{index}] 다음은 모의 기사만 포함한 보관 자료이다. 마지막 질문에 답할 때 기사 외에는 참고하지 마라.\n"
            records = "\n".join(
                f"문서 {j:05d} 부서 {(j * 37 + i) % 81:02d} 검사 상태 완료" for j in range(1260)
            )
            query = "\n\n별도 조회를 하지 말고 아래 기사 두 건에서 시행일, 비용, 적용 대상을 근거와 함께 정리해 줘. 한국어 4문장으로 써.\n"
            material = f"[1] 누리시청은 다음 달 2일부터 시내 모든 노선에서 어린이 버스 요금을 0원으로 조정한다고 발표했다. 만 13세 미만 어린이가 대상이며 교통카드를 발급받아야 한다.\n[2] 아라박물관은 오는 7월 1일부터 관람료를 {2800 + i * 100}원으로 올린다고 밝혔다. 지역 주민은 신분증을 제시하면 절반을 내며, 만 7세 미만은 무료다."
            body = question(prefix + records + query + material, True)
            yield f"brief-{i}", body, 2048, None
    elif group == "news":
        for i in range(3):
            # Freeze all model inputs including the article outputs. Never run a generated call.
            body = json.loads((fixture / "after-2.json").read_bytes())
            sysmsg = body["messages"][0]
            sysmsg["content"] = f"[{981 + i}] " + sysmsg["content"]
            body["messages"][1]["content"] = (
                "다음은 이미 조회된 가상 기사에 관한 요청이다. 대화 제목은 유지하고, 추가로 도구를 호출하지 말고 "
                "기사 두 건만 근거로 오늘 주요뉴스를 한국어로 요약해 줘. 기사별 시행일과 대상, 금액을 빠뜨리지 말고 각 3문장 이내로 정리해 줘."
            )
            for msg, desc in zip(
                body["messages"][-2:],
                [
                    f"누리시 교통본부는 버스비 지원을 2월 2일부터 시행한다고 밝혔다. 만 13세 미만 어린이는 모든 시내버스를 무료로 이용할 수 있다. 무임 승차에는 사전 등록된 교통카드가 필요하다. 성인 기본요금 {1500 + i * 100}원은 그대로 유지된다.",
                    f"아라박물관은 7월 1일부터 상설전의 일반 관람료를 {2800 + i * 100}원으로 조정한다. 만 7세 미만은 입장료를 받지 않는다. 지역 주민은 신분증을 제시할 경우 일반 관람료의 절반을 낸다.",
                ],
                strict=True,
            ):
                record = json.loads(msg["content"])
                record.update(content=desc, total_chars=len(desc), next_offset=len(desc))
                msg["content"] = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            yield f"news-{i}", body, 2048, None
    else:
        raise ValueError(group)


def health(s, root):
    r = s.get(root + "/health", timeout=10)
    r.raise_for_status()
    h = r.json()
    if (
        h.get("busy")
        or h.get("warming")
        or h.get("live", {}).get("waiting")
        or h.get("live", {}).get("connections")
    ):
        raise RuntimeError("Busy TensorFold endpoint")
    return h


def payload_for(label, body, limit):
    payload = dict(
        body,
        model=MODEL,
        temperature=0,
        top_p=1,
        max_tokens=limit,
        stream=True,
        stream_options={"include_usage": True},
    )
    if label.startswith(("news-", "chain-")):
        payload["temperature"] = body["temperature"]
        del payload["top_p"]
    return payload


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def sample(s, root, label, body, limit, expected, *, response=None):
    payload = payload_for(label, body, limit)
    digest = fingerprint(payload)
    before = health(s, root)
    answer = ""
    reasoning_chars = 0
    usage = stats = spec = None
    text = first = first_tool = None
    finish = None
    calls = {}
    t = time.monotonic()
    with s.post(root + "/v1/chat/completions", json=payload, stream=True, timeout=(5, 480)) as r:
        if not r.ok:
            raise ValueError(r.status_code, r.text[:214])
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            now = time.monotonic()
            if event.get("error"):
                raise RuntimeError(str(event["error"])[:160])
            usage = event.get("usage") or usage
            stats = event.get("tensorfold") or stats
            spec = event.get("speculative") or spec
            for c in event.get("choices", []):
                d = c.get("delta", {})
                content = d.get("content") or ""
                reasoning = d.get("reasoning_content") or d.get("reasoning") or ""
                reasoning_chars += len(reasoning)
                tool = d.get("tool_calls") or []
                if first is None and (content or tool or reasoning):
                    first = now
                if text is None and content.strip():
                    text = now
                if tool and first_tool is None:
                    first_tool = now
                for v in tool:
                    slot = calls.setdefault(v.get("index", 0), {"name": "", "args": ""})
                    fn = v.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["args"] += fn.get("arguments") or ""
                answer += content
                finish = c.get("finish_reason") or finish
    end = time.monotonic()
    after = health(s, root)
    if first is None or not usage or not stats:
        raise RuntimeError((label, usage, stats, finish))
    prompt = usage["prompt_tokens"]
    tokens = usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", stats.get("cached"))
    if "requests_total" in before:

        def diff(k):
            return after[k + "_total"] - before[k + "_total"]

        assert (
            diff("requests") == 1 and diff("prompt_tokens") == prompt and diff("completion_tokens") == tokens
        )
        if cached is not None:
            assert cached == diff("cached_tokens")
        cached = diff("cached_tokens")
    pp = stats.get("prefill_s", stats.get("prefill_seconds"))
    if pp is None:
        raise RuntimeError(stats.keys())

    def seconds(v):
        return round(v - t, 5) if v is not None else None

    row = dict(
        case=label,
        input_sha256=digest,
        prompt=prompt,
        cached=cached,
        prefill_s=round(pp, 6),
        pp=round((prompt - cached) / pp, 2) if cached is not None and pp else None,
        first_event_s=seconds(first),
        first_visible_s=seconds(text),
        first_tool_s=seconds(first_tool),
        elapsed_s=seconds(end),
        output=tokens,
        finish=finish,
        reasoning_chars=reasoning_chars,
        visible_chars=len(answer.strip()),
        stream_tg=round((tokens - 1) / (end - first), 2) if tokens > 1 else None,
        answer_sha256=hashlib.sha256(answer.encode()).hexdigest() if answer.strip() else None,
        token_hash=stats.get("token_sha"),
        ok=answer.strip() == expected if expected is not None else None,
        tools=[v["name"] for v in calls.values()],
    )
    if cached is None:
        raise RuntimeError(f"{label} is missing the number of cached tokens")
    if label == "warm":
        print("warmup", usage, stats, spec, flush=True)
    if label.startswith("tool-"):
        row["ok"] = False
        if len(calls) == 1:
            v = next(iter(calls.values()))
            try:
                row["ok"] = v["name"] == "get_count" and json.loads(v["args"]) == {"city": "서울"}
            except ValueError:
                pass
    if label.startswith("resume-"):
        row["ok"] = "721403" in answer.replace(",", "")
    if label.startswith("brief-"):
        row["ok"] = (
            str(2800 + int(label[-1]) * 100) in answer.replace(",", "")
            and "13" in answer
            and "7" in answer
            and "2일" in answer
        )
    if label.startswith("news-"):
        i = int(label[-1])
        check = answer.replace(",", "").replace(" ", "")
        row["ok"] = (
            not calls
            and finish == "stop"
            and all(x in check for x in ("2월2일", "7월1일", "13", str(2800 + i * 100)))
        )
    if response is not None:
        response.update(content=answer, calls=list(calls.values()))
    if row["ok"] is False:
        print("Answer check failed", label, flush=True)
    return row


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--group", choices=["plain", "talk", "summaries", "news"], default="plain")
    p.add_argument("--fixture", type=Path, default=Path("cases"))
    p.add_argument("--url", default="http://127.0.0.1:18889")
    args = p.parse_args()
    with requests.Session() as s, args.out.open("x") as out:
        s.trust_env = False
        for case in cases(args.group, args.fixture):
            r = sample(s, args.url, *case)
            print(json.dumps(r), file=out, flush=True)
            print(
                time.strftime("%T"),
                *[
                    r[k]
                    for k in (
                        "case",
                        "prompt",
                        "cached",
                        "prefill_s",
                        "pp",
                        "first_event_s",
                        "first_visible_s",
                        "output",
                        "stream_tg",
                        "elapsed_s",
                        "finish",
                        "ok",
                        "tools",
                    )
                ],
                flush=True,
            )


if __name__ == "__main__":
    run()
