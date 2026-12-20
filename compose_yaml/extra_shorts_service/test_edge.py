"""Edge coverage: a boundary gap made of two neighboring clips' quiet edges."""

import base64
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audio_mix
import pipeline
from spec import Plan
from store import Project
from test_narration_fit import REFERENCE, recording


class QuietEdgePairRetryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        reference = patch.object(pipeline.voice_catalog, "get_voice", return_value=REFERENCE)
        reference.start()
        self.addCleanup(reference.stop)

    def test_quiet_tail_and_leading_silence_retry_only_the_adjacent_pair(self):
        job = self.root / "quiet-edge-pair"
        job.mkdir()
        texts = [
            "첫 장면은 그대로 둡니다.",
            "둘째 장면은 조용히 끝납니다.",
            "셋째 장면은 조용히 시작합니다.",
            "넷째 장면은 그대로 둡니다.",
        ]
        # Each clip fits 60 s at speed 1: 4 * 14.25 s is 95% coverage and the
        # nominal gap total is 3 s, under four 1.5 s allowances. Only the quiet
        # .9 s tail of scene 1 and .9 s lead of scene 2 combine with their shared
        # timeline padding to exceed the measured 1.75 s limit across the cut.
        initial = {
            texts[0]: recording(texts[0], 14.25),
            texts[1]: recording(texts[1], 14.25, 0, .9),
            texts[2]: recording(texts[2], 14.25, .9, 0),
            texts[3]: recording(texts[3], 14.25),
        }
        fixed = {
            texts[1]: recording(texts[1], 14.25),
            texts[2]: recording(texts[2], 14.25),
        }
        scenes = [
            {"title": f"장면 {index}", "narration": text, "visual": "typography"}
            for index, text in enumerate(texts)
        ]
        plan = Plan(
            title="경계 빈 구간 시험", design_brief="고정 자막", scenes=scenes,
            voice={"preset": "sohee", "reference_revision": 1, "speed": 1.0},
            captions={"max_chars_per_line": 11, "max_lines": 1},
            verbatim_narration=False,
        ).model_dump()
        pipeline.save(job / "storyboard.json", plan)
        limit = audio_mix.gap_limit(plan["voice"])

        # Confirm the nominal duration check alone would accept the first take.
        nominal = audio_mix.narration_fit(
            plan["scenes"], [{"duration": initial[text]["duration"]} for text in texts],
            60, plan["voice"])
        self.assertEqual(nominal["status"], "fit")

        speech_calls = []

        def bridge(operation, payload):
            if operation in ("author", "rewrite"):
                self.fail(f"quiet-edge gap_too_long must not call the author: {operation}")
            if operation == "transcribe":
                return {"passed": True}
            self.assertEqual(operation, "speech")
            speech_calls.append({
                "seed": payload["speech_seed"],
                "texts": list(payload["texts"]),
            })
            items = []
            for text in payload["texts"]:
                clip = (fixed[text] if text in fixed and payload["speech_seed"] != 42
                        else initial[text])
                items.append(dict(clip))
            return {
                "reference_sha256": REFERENCE["reference_sha256"],
                "model": "drama-rs-q4", "voice_preset": "sohee",
                "items": items,
            }

        project = Project(session_id="fixture", title="시험", duration_seconds=60)
        with patch.object(pipeline.narrators, "verify",
                          return_value={"passed": True, "rejected": []}):
            result = pipeline.checked_narration(
                project, plan, job, None, {}, bridge, lambda *_: None)

        plan_after, speech_after, _, duration, fit, narration, _, _ = result
        self.assertEqual(duration, 60)
        self.assertEqual(fit["status"], "fit")
        self.assertLessEqual(narration["longest_internal_silence"], limit)

        # One seeded retry, limited strictly to the two scenes sharing the gap.
        self.assertEqual([call["seed"] for call in speech_calls], [42, 300042])
        self.assertEqual(speech_calls[0]["texts"], texts)
        self.assertEqual(speech_calls[1]["texts"], [texts[1], texts[2]])

        # No script or caption change, including the persisted storyboard.
        self.assertEqual([scene["narration"] for scene in plan_after["scenes"]], texts)
        saved = pipeline.read(job / "storyboard.json")
        self.assertEqual([scene["narration"] for scene in saved["scenes"]], texts)
        self.assertEqual(saved["captions"], plan["captions"])

        # Untouched neighbors keep their raw takes; only the pair is replaced.
        for index in (0, 3):
            self.assertEqual((job / f"voice-{index}-raw.wav").read_bytes(),
                             base64.b64decode(initial[texts[index]]["audio"]))
        for index in (1, 2):
            raw = (job / f"voice-{index}-raw.wav").read_bytes()
            self.assertEqual(raw, base64.b64decode(fixed[texts[index]]["audio"]))
            self.assertNotEqual(raw, base64.b64decode(initial[texts[index]]["audio"]))
            self.assertEqual(speech_after["items"][index]["fingerprint"],
                             pipeline.speech_key(texts[index], plan_after["voice"], "fixture"))

        # The failure and recovery come from the actual measured_fit records.
        attempts = pipeline.read(job / "duration-fit.json")
        self.assertEqual(attempts[0]["status"], "gap_too_long")
        self.assertEqual(attempts[0]["gap_scenes"], [1, 2])
        self.assertGreater(attempts[0]["longest_internal_silence"], limit)
        self.assertEqual(attempts[-1]["status"], "fit")
        self.assertLessEqual(attempts[-1]["longest_internal_silence"], limit)
        remeasured = audio_mix.measured_fit(
            job, plan_after["scenes"], speech_after["items"], 60, plan_after["voice"])
        self.assertEqual(remeasured["status"], "fit")
        self.assertLessEqual(remeasured["longest_internal_silence"], limit)
        self.assertAlmostEqual(
            remeasured["narration_seconds"],
            sum(item["duration"] for item in speech_after["items"]), places=5)


if __name__ == "__main__":
    unittest.main()
