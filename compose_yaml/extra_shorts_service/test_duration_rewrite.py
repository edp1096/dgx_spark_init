"""Exercise duration rewrites in pipeline.make_speech using the narration fixtures."""

import unittest

import pipeline
from store import Project
import test_narration_fit as fixtures
from test_narration_fit import REFERENCE, recording


class DurationRewriteTests(unittest.TestCase):
    setUp = fixtures.NarrationFitTests.setUp
    prepare = fixtures.NarrationFitTests.prepare

    def speech_bridge(self, rewrites, rewrites_seen):
        pending = list(rewrites)

        def bridge(operation, payload):
            if operation == "author":
                self.assertEqual(payload["phase"], "rewrite")
                self.assertEqual(payload["data"]["measured"]["status"], "too_short")
                rewrites_seen.append(payload["data"]["measured"])
                self.assertTrue(pending, "unexpected extra rewrite request")
                return {"narrations": pending.pop(0)}
            self.assertEqual(operation, "speech")
            self.requests.append(payload["texts"])
            return {
                "reference_sha256": REFERENCE["reference_sha256"],
                "model": "drama-rs-q4",
                "voice_preset": "sohee",
                "items": [dict(self.clips[text]) for text in payload["texts"]],
            }

        return bridge

    def test_shortened_rewrite_then_valid_expanded_rewrite_only_synthesizes_changes(self):
        job = self.root / "shortened-then-expanded"
        first, second = "도입입니다.", "짧은 끝."
        shortened, expanded = "짧음.", "충분히 긴 마지막 문장입니다."
        plan = self.prepare(job, [(first, 6), (second, 3)])
        self.clips[shortened] = recording(shortened, 1.5)
        self.clips[expanded] = recording(expanded, 6)
        rewrites_seen = []
        bridge = self.speech_bridge([[first, shortened], [first, expanded]], rewrites_seen)
        project = Project(session_id="fixture", title="시험", duration_seconds=15)
        result = pipeline.make_speech(project, plan, job, None, {}, bridge, lambda *_: None)
        self.assertEqual(self.requests, [[first, second], [expanded]])
        self.assertEqual([fit["status"] for fit in rewrites_seen], ["too_short", "too_short"])
        self.assertTrue(result["pace_fitted"])
        self.assertLess(result["voice"]["speed"], 1)
        self.assertEqual(pipeline.read(job / "storyboard.json")["scenes"][1]["narration"], expanded)

    def test_echo_three_times_only_one_synthesis(self):
        folder = self.root / "unchanged"
        texts = ["짧은 도입.", "짧은 끝."]
        plan = self.prepare(folder, [(texts[0], 4), (texts[1], 3)])
        project = Project(session_id="fixture", title="시험", duration_seconds=15)
        seen = []
        bridge = self.speech_bridge([texts] * 3, seen)
        with self.assertRaises(ValueError):
            pipeline.make_speech(project, plan, folder, None, {}, bridge, lambda *_: None)
        self.assertEqual(self.requests, [texts])
        self.assertEqual(len(seen), 3)

    def test_quote_only_budget_is_locked_and_excess_redistributed(self):
        import quote_script
        from types import SimpleNamespace
        q = "이 말은 바뀌지 않습니다."
        project = SimpleNamespace(verified_quotes=[SimpleNamespace(text=q)])
        scenes = [{"narration": text} for text in [q, q + " 해설", "맺음말", ""]]
        self.assertEqual(quote_script.commentary_targets(project, scenes, len(q)+294),
                         [len(q), 148, 146, 0])

class AuthorRetryTests(unittest.TestCase):
    def test_invalid_json_retries_only_failed_phase(self):
        from unittest.mock import Mock
        project = Project(session_id="fixture", title="시험", duration_seconds=60)
        for phase in ("design", "review"):
            error = RuntimeError(f"{phase} 단계 JSON 생성 실패\n")
            mock = Mock(side_effect=[error, {"ok": True}])
            self.assertTrue(pipeline.call_author(mock, project, phase, {"brief": "시험"}, ["frame"])["ok"])
            retry = mock.call_args.args[1]
            self.assertEqual(retry["phase"], phase)
            self.assertEqual(retry["images"], ["frame"])
            self.assertIn("json_repair", retry["data"])
            mock = Mock(side_effect=error)
            with self.assertRaises(RuntimeError):
                pipeline.call_author(mock, project, phase, {})
            self.assertEqual(mock.call_count, 3)
        mock = Mock(side_effect=RuntimeError("backend unavailable"))
        with self.assertRaises(RuntimeError):
            pipeline.call_author(mock, project, "design", {})
        self.assertEqual(mock.call_count, 1)
