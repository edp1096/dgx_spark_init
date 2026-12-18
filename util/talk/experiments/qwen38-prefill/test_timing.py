"""Exercise the comparison client against a fake SSE stream without a GPU or network."""

import json
from unittest import TestCase, main
from unittest.mock import patch

from timing import sample, question, payload_for
from fixtures import freeze_date
from tool_timing import reply


class Stream:
    ok = True

    def __init__(self, events):
        self.events = events

    def raise_for_status(self):
        pass

    def json(self):
        return self.events

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def iter_lines(self, chunk_size):
        for event in self.events:
            yield b"data: " + json.dumps(event).encode()
        yield b"data: [DONE]"


class FakeEndpoint:
    def __init__(self, deltas, engine="fp", cached=5):
        self.deltas, self.engine, self.cached = deltas, engine, cached
        self.calls = 0

    def get(self, *args, **kwargs):
        if self.engine == "ex":
            return Stream(
                {
                    "busy": False,
                    "requests_total": self.calls,
                    "cached_tokens_total": self.calls * 5,
                    "prompt_tokens_total": self.calls * 20,
                    "completion_tokens_total": self.calls * 6,
                }
            )
        return Stream({"live": {"waiting": 0, "connections": 0}})

    def post(self, *args, **kwargs):
        self.calls += 1
        usage = {"prompt_tokens": 20, "completion_tokens": 6}
        if self.cached is not None:
            usage["prompt_tokens_details"] = {"cached_tokens": self.cached}
        stats = {"prefill_s" if self.engine == "ex" else "prefill_seconds": 0.5}
        events = [{"choices": [{"delta": d}]} for d in self.deltas]
        events.append(
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage, "tensorfold": stats}
        )
        return Stream(events)


class TimingTest(TestCase):
    def test_skip_whitespace_and_reasoning(self):
        for engine in ("fp", "ex"):
            fake = FakeEndpoint(
                [{"reasoning_content": "test"}, {"content": "\n "}, {"content": "42"}], engine
            )
            with patch("timing.time.monotonic", side_effect=range(6)):
                r = sample(fake, "", "check", question("test"), 8, "42")
            self.assertEqual((r["first_event_s"], r["first_visible_s"], r["elapsed_s"]), (1, 3, 5))
            self.assertTrue(r["ok"])
            self.assertEqual(r["pp"], 30)
            self.assertEqual(r["stream_tg"], 1.25)

    def test_tool_only(self):
        d = {"tool_calls": [{"index": 0, "function": {"name": "get_count", "arguments": '{"city":"서울"}'}}]}
        r = sample(FakeEndpoint([d]), "", "tool-0", question("test"), 8, None)
        self.assertIsNone(r["first_visible_s"])
        self.assertEqual(r["first_tool_s"], r["first_event_s"])
        self.assertTrue(r["ok"])

    def test_missing_cache_and_mismatched_counts(self):
        with self.assertRaises(RuntimeError):
            sample(FakeEndpoint([{"content": "test"}], cached=None), "", "check", question("test"), 8, None)
        with self.assertRaises(AssertionError):
            sample(
                FakeEndpoint([{"content": "test"}], "ex", cached=10), "", "check", question("test"), 8, None
            )

    def test_mock_tools_only_return_fixture_articles(self):
        stories = {
            "https://offline.example/1": {"source_id": "a"},
            "https://offline.example/2": {"source_id": "b"},
        }
        search = reply({"name": "web_search", "args": '{"query":"fixture"}'}, stories)
        self.assertEqual([item["url"] for item in search["results"]], list(stories))
        call = {"name": "web_fetch", "args": json.dumps({"url": search["results"][0]["url"]})}
        self.assertEqual(reply(call, stories), {"source_id": "a"})
        for args in ("{}", "not JSON", "[]", '{"url":"https://unknown.invalid/"}'):
            self.assertIn("error", reply({"name": "web_fetch", "args": args}, stories))
        self.assertIn("error", reply({"name": "session_title", "args": "{}"}, stories))

    def test_date_and_sampler(self):
        meta = {
            "manual": False,
            "server_date": "2030-01-01",
            "title": "test",
            "utc_offset": "+01:00",
            "yymmdd": "300101",
        }
        body = {
            "temperature": 0.7,
            "messages": [{"role": "system", "content": json.dumps(meta, separators=(",", ":"))}],
        }
        freeze_date(body)
        self.assertEqual(json.loads(body["messages"][0]["content"])["server_date"], "2026-12-16")
        self.assertEqual(payload_for("news-0", body, 8)["temperature"], 0.7)
        self.assertNotIn("top_p", payload_for("news-0", body, 8))
        self.assertEqual(payload_for("article-1", body, 8)["temperature"], 0)


if __name__ == "__main__":
    main()
