"""Additional cold, cache-reuse, boundary, generation and tool-call checks using the replay client."""

import argparse
import json
import requests
from replay import lookup, question, sample


def run(url, output):
    with requests.Session() as client, open(output, "x") as f:
        client.trust_env = False

        def test(name, body, cap, cached=0, answer=None):
            row = sample(client, url, name, body, cap, cached, answer)
            f.write(json.dumps(row) + "\n")
            f.flush()
            return row

        for n in (11, 19, 29, 31, 32, 49, 63, 127, 128, 129, 229, 4096):
            prompt, code = lookup(n, 32 + n)
            test(f"boundary-{n}", prompt, 32, answer=code)
        for name, prompt in [
            (
                "translation",
                "Translate the following text into natural Korean, preserving every name and quantity.\n"
                + "\n".join(
                    f"Trial {i}: Mia kept {(i * 7) % 25} boxes while Jun carried {i + 11} books back to the library."
                    for i in range(102)
                ),
            ),
            (
                "code",
                "The following interface needs a working Python implementation. "
                + "Maintain all previous behavior. " * 700
                + "\nImplement a TTL cache with a maximum capacity, monotonically measured expiry, LRU eviction, "
                "and unit tests covering every edge case. Output only code.",
            ),
            (
                "korean",
                "아래 글에 대한 기술적인 검토를 작성해 줘. 한글로 1200자 이상.\n"
                + "메모리에 상주하는 파일의 페이지는 애플리케이션이 읽을 때마다 다시 저장 장치로부터 읽어야 한다. "
                * 95,
            ),
        ]:
            row = test(name, question(prompt), 320)
            assert row["answer_sha256"] and row["output"] == 320
        body = question(
            "아래 자료를 확인한 뒤 get_count 도구를 호출해 서울의 인원 수를 조회해.\n"
            + "서울의 자료에는 인원 수가 누락되어 있다. " * 140
        )
        body["tools"] = [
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
        body["tool_choice"] = "auto"
        first = test("tool-first", body, 96)
        assert first["finish"] == "tool_calls"
        body["messages"] += [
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
        assert test("tool-resume", body, 96, first["prompt"] - 1)["answer_sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--url", default="http://127.0.0.1:18889")
    args = parser.parse_args()
    run(args.url, args.output)
