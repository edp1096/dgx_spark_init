"""Smoke test the archived standalone Gemma server."""

import concurrent.futures
import json
import sys
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18031").rstrip("/")


def translate(line):
    payload = {
        "model": "gemma-4-31b-it-exl3",
        "messages": [
            {
                "role": "user",
                "content": "다음 일본어 대사를 한국어로 번역해. 번역문만 출력해.\n"
                + line,
            }
        ],
        "max_tokens": 64,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.load(resp)
    text = data["choices"][0]["message"]["content"]
    assert data["model"] == "gemma-4-31b-it-exl3" and any(
        "가" <= ch <= "힣" for ch in text
    ), data
    return text, data["usage"]["completion_tokens_details"][
        "accepted_prediction_tokens"
    ]


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        outputs = list(
            pool.map(
                translate,
                [
                    "おはよう。",
                    "駅まで送るよ。",
                    "明日、学校で会おう。",
                    "もう帰るの？",
                ],
            )
        )
    assert sum(count for _, count in outputs) > 0
    print(outputs)
