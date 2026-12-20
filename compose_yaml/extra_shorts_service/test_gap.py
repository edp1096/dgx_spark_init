"""Internal-silence regressions: retry only the faulty clip, never rewrite words."""

import base64
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import audio_mix
import pipeline
import speech
from spec import Plan
from store import Project
from test_narration_fit import RATE, REFERENCE, recording


def gapped_recording(text, seconds, gap):
    """Reuse the tone fixture, inserting silence between voiced portions."""
    base = recording(text, seconds - gap)
    with wave.open(io.BytesIO(base64.b64decode(base["audio"]))) as audio:
        pcm = audio.readframes(audio.getnframes())
    split = (len(pcm) // 4) * 2
    pcm = pcm[:split] + b"\x00\x00" * round(gap * RATE) + pcm[split:]
    duration = len(pcm) / 2 / RATE
    return {
        **base,
        "duration": duration,
        "audio": base64.b64encode(speech.wav_bytes(pcm)).decode(),
        "segments": [{**segment, "end": duration} for segment in base["segments"]],
    }


class GapRetryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        reference = patch.object(pipeline.voice_catalog, "get_voice", return_value=REFERENCE)
        reference.start()
        self.addCleanup(reference.stop)

    def test_internal_gap_resynthesizes_only_faulty_clip_once_with_new_seed(self):
        job = self.root / "internal-gap"
        job.mkdir()
        clean_text = "첫 장면은 그대로 둡니다."
        faulty_text = "둘째 장면의 긴 빈 구간을 다시 합성합니다."
        # 57.17 s of narration fits 60 s, but the second clip hides a 1.94 s
        # internal gap. The 1.75 s limit comes from max_gap_seconds 1.5 + 0.25.
        clean_clip = recording(clean_text, 28.0)
        faulty_clip = gapped_recording(faulty_text, 29.17, 1.94)
        replacement_clip = gapped_recording(faulty_text, 29.17, 0)
        scenes = [
            {"title": "장면 0", "narration": clean_text, "visual": "typography"},
            {"title": "장면 1", "narration": faulty_text, "visual": "typography"},
        ]
        plan = Plan(
            title="내부 빈 구간 시험", design_brief="고정 자막", scenes=scenes,
            voice={"preset": "sohee", "reference_revision": 1, "speed": 1.0},
            captions={"max_chars_per_line": 11, "max_lines": 1},
            verbatim_narration=False,
        ).model_dump()
        pipeline.save(job / "storyboard.json", plan)

        speech_calls = []

        def bridge(operation, payload):
            if operation in ("author", "rewrite"):
                self.fail(f"gap_too_long must not call the author: {operation}")
            if operation == "transcribe":
                return {"passed": True}
            self.assertEqual(operation, "speech")
            speech_calls.append({
                "seed": payload["speech_seed"],
                "texts": list(payload["texts"]),
            })
            items = []
            for text in payload["texts"]:
                if text == clean_text:
                    items.append(dict(clean_clip))
                elif text == faulty_text:
                    # The first take has the internal gap; the seeded retry fixes it.
                    clip = faulty_clip if payload["speech_seed"] == 42 else replacement_clip
                    items.append(dict(clip))
                else:
                    self.fail(f"unexpected narration text: {text}")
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

        plan_after, speech_after, scenes_after, duration, fit, narration, _, _ = result
        self.assertEqual(duration, 60)
        self.assertEqual(fit["status"], "fit")
        self.assertLessEqual(narration["longest_internal_silence"],
                             audio_mix.gap_limit(plan_after["voice"]))

        # One targeted retry, seeded differently, and only for the faulty clip.
        self.assertEqual([call["seed"] for call in speech_calls], [42, 300042])
        self.assertEqual(speech_calls[0]["texts"], [clean_text, faulty_text])
        self.assertEqual(speech_calls[1]["texts"], [faulty_text])

        # No script change: both the returned and persisted storyboard keep words.
        self.assertEqual([s["narration"] for s in plan_after["scenes"]],
                         [clean_text, faulty_text])
        saved = pipeline.read(job / "storyboard.json")
        self.assertEqual([s["narration"] for s in saved["scenes"]],
                         [clean_text, faulty_text])
        self.assertEqual(saved["captions"], plan["captions"])

        # The clean take was untouched; the faulty raw take was replaced.
        self.assertEqual((job / "voice-0-raw.wav").read_bytes(),
                         base64.b64decode(clean_clip["audio"]))
        self.assertEqual((job / "voice-1-raw.wav").read_bytes(),
                         base64.b64decode(replacement_clip["audio"]))
        self.assertNotEqual((job / "voice-1-raw.wav").read_bytes(),
                            base64.b64decode(faulty_clip["audio"]))
        self.assertEqual(speech_after["items"][0]["fingerprint"],
                         pipeline.speech_key(clean_text, plan_after["voice"], "fixture"))
        self.assertEqual(speech_after["items"][1]["fingerprint"],
                         pipeline.speech_key(faulty_text, plan_after["voice"], "fixture"))


    def test_tempo_trial_exposes_gap_and_limits_retries(self):
        # At natural speed 12s is too short for 15s. At 0.85x the length fits,
        # but a pause within the first scene exceeds the allowed gap.
        texts = ["첫 장면에 쉼이 있습니다.", "두 번째 장면입니다."]
        for persistent in (False, True):
            folder = self.root / str(persistent)
            folder.mkdir()
            plan = Plan(title="속도 보정", design_brief="낭독 영상",
                        scenes=[dict(title=str(i), visual="typography", narration=t)
                                for i, t in enumerate(texts)],
                        voice={"preset":"sohee","reference_revision":1}).model_dump()
            pipeline.save(folder / "storyboard.json", plan)
            calls = []
            def bridge(op, data):
                self.assertEqual(op, "speech")
                calls.append((data["texts"], data["speech_seed"]))
                items = [gapped_recording(t, 6, 2.2) if t == texts[0] and (persistent or len(calls)==1)
                         else recording(t, 6) for t in data["texts"]]
                return {"model":"drama-rs-q4", "voice_preset":"sohee",
                        "reference_sha256":REFERENCE["reference_sha256"], "items":items}
            project = Project(session_id="fixture", title="시험", duration_seconds=15)
            def run():
                return pipeline.make_speech(project, plan, folder, None, {}, bridge, lambda *_:None)
            if persistent:
                with self.assertRaisesRegex(ValueError, "빈 구간"):
                    run()
            else:
                self.assertTrue(run()["pace_fitted"])
            self.assertEqual([c[0] for c in calls], [texts]+[[texts[0]]]*(2 if persistent else 1))
            self.assertEqual(len(set(c[1] for c in calls)), len(calls))


if __name__ == "__main__":
    unittest.main()
