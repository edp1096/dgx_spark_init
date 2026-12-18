"""Run a closed, simulated search and fetch chain. Never contact model-selected URLs."""

import argparse
import json
from pathlib import Path
import time

import requests

from timing import cases, sample


def prepare(i, fixture):
    seed = list(cases("news", fixture))[i][1]
    messages = seed["messages"]
    stories = {}
    for n, msg in enumerate(messages[-2:]):
        article = json.loads(msg["content"])
        article["url"] = f"https://offline.example/story/{n + 1}"
        stories[article["url"]] = article
    seed["messages"] = messages[:2]
    seed["messages"][0]["content"] = f"[{617 + i}] " + messages[0]["content"]
    seed["messages"][1]["content"] = (
        "모의 뉴스 검색을 이용해 오늘 누리시 버스와 아라박물관의 변경 사항을 정리해 줘. "
        "먼저 web_search로 두 소식을 함께 검색한 뒤, 검색 결과의 원문 두 건을 web_fetch로 열어 확인해. "
        "제목은 유지하고 각 기사의 시행일, 대상, 금액을 포함해 한국어로 각 3문장 이내로 요약해 줘."
    )
    return seed, stories


def reply(call, stories):
    try:
        args = json.loads(call["args"])
    except (TypeError, ValueError):
        return {"error": "Invalid JSON"}
    if not isinstance(args, dict):
        return {"error": "Arguments must be an object"}
    name = call["name"]
    if name == "web_search" and args.get("query"):
        return dict(
            query=args["query"],
            results=[
                dict(
                    title=title,
                    url=url,
                    snippet=title + "에 대한 공지입니다. 세부 시행일과 비용은 기사 본문을 확인하세요.",
                )
                for title, url in zip(
                    ("누리시 어린이 버스 요금 개편", "아라박물관 요금 조정"), stories, strict=True
                )
            ],
        )
    if name == "web_fetch":
        for url, story in stories.items():
            if args.get("url") == url or args.get("source_id") == story["source_id"]:
                return story
    return {"error": "Use only web_search or a web_fetch URL from the two search results."}


def run_case(s, root, fixture, i):
    body, stories = prepare(i, fixture)
    seen = set()
    steps = []
    searches = 0
    start = time.monotonic()
    for step in range(8):
        response = {}
        before = time.monotonic() - start
        row = sample(s, root, f"chain-{i}-{step}", body, 2048, None, response=response)
        row["offset_s"] = round(before, 5)
        steps.append(row)
        calls = response["calls"]
        if not calls:
            break
        tool_calls = []
        tool_replies = []
        for n, call in enumerate(calls):
            result = reply(call, stories)
            if "results" in result:
                searches += 1
            if "source_id" in result:
                seen.add(result["source_id"])
            ref = f"c{step}_{n}"
            tool_calls.append(
                dict(id=ref, type="function", function=dict(name=call["name"], arguments=call["args"]))
            )
            tool_replies.append(
                dict(
                    role="tool",
                    tool_call_id=ref,
                    content=json.dumps(result, ensure_ascii=False, separators=(",", ":")),
                )
            )
        # Qwen Talk strips reasoning_content from the next request.
        body["messages"].append(dict(role="assistant", content=response["content"], tool_calls=tool_calls))
        body["messages"].extend(tool_replies)
    answer = response["content"].replace(",", "").replace(" ", "")
    complete = not calls and row["finish"] == "stop" and bool(answer.strip())
    first_text = (
        (row["offset_s"] + row["first_visible_s"])
        if complete and row["first_visible_s"] is not None
        else None
    )
    return dict(
        trial=i,
        elapsed_s=round(time.monotonic() - start, 5),
        final_first_s=round(first_text, 5) if first_text is not None else None,
        complete=complete,
        searches=searches,
        articles=len(seen),
        ok=complete
        and searches > 0
        and len(seen) == 2
        and all(digit in answer for digit in ("2월2일", "7월1일", "13", str(2800 + 100 * i))),
        prefill_s=round(sum(t["prefill_s"] for t in steps), 6),
        output=sum(t["output"] for t in steps),
        new_tokens=sum(t["prompt"] - t["cached"] for t in steps),
        steps=steps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fixture", type=Path, default=Path("cases"))
    parser.add_argument("--url", default="http://127.0.0.1:18889")
    args = parser.parse_args()
    with requests.Session() as s, args.out.open("x") as stream:
        s.trust_env = False
        for i in range(3):
            measured = run_case(s, args.url, args.fixture, i)
            print(json.dumps(measured), file=stream, flush=True)
            print(
                {k: v for k, v in measured.items() if k != "steps"},
                [v["tools"] for v in measured["steps"]],
                flush=True,
            )
