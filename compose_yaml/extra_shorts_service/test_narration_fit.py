"""Exercise the real WAV, timing and retry paths without Fish, an author or a job database."""

import base64
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

import audio_mix
import pipeline
import speech
from spec import Plan
from store import Project


RATE = 44100
REFERENCE = {"revision": 1, "kind": "builtin", "reference_sha256": "a" * 64}


def recording(text, seconds, lead=0, tail=0):
    """Use a tone in the speech band so the real tempo filter and energy gate can run."""
    samples = np.arange(round(seconds * RATE))
    pcm = (5000 * np.sin(2 * np.pi * 330 * samples / RATE)).astype("<i2")
    pcm[:round(lead * RATE)] = 0
    pcm[len(pcm) - round(tail * RATE):] = 0
    return {
        "text": text,
        "duration": len(pcm) / RATE,
        "audio": base64.b64encode(speech.wav_bytes(pcm.tobytes())).decode(),
        "segments": [{"text": speech.spoken_text(text), "start": 0, "end": seconds}],
        "native_tags": speech.has_tags(text),
        "records": [],
    }


def snapshot(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}


class NarrationFitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        reference = patch.object(pipeline.voice_catalog, "get_voice", return_value=REFERENCE)
        reference.start()
        self.addCleanup(reference.stop)
        self.requests = []
        self.clips = {}

    def prepare(self, folder, clips, *, verbatim=False):
        folder.mkdir()
        scenes = []
        for i, (text, *timing) in enumerate(clips):
            scene = {"title": f"장면 {i}", "narration": text, "visual": "typography"}
            if text:
                self.clips[text] = recording(text, *timing)
            else:
                scene["duration_seconds"] = timing[0]
            scenes.append(scene)
        plan = Plan(
            title="음성 길이 시험", design_brief="고정 자막", scenes=scenes,
            voice={"preset": "sohee", "reference_revision": 1, "speed": 1.0},
            captions={"max_chars_per_line": 11, "max_lines": 1},
            verbatim_narration=verbatim,
        ).model_dump()
        pipeline.save(folder / "storyboard.json", plan)
        return plan

    def bridge(self, operation, payload):
        # Any rewrite or second synthesis fails the test at its call site.
        self.assertEqual(operation, "speech")
        self.assertFalse(self.requests, "cached narration was synthesized again")
        self.requests.append(payload["texts"])
        return {
            "reference_sha256": REFERENCE["reference_sha256"],
            "model": "drama-rs-q4", "voice_preset": "sohee",
            "items": [dict(self.clips[text]) for text in payload["texts"]],
        }

    def produce(self, folder, seconds=15, parent=None):
        project = Project(session_id="fixture", title="시험", duration_seconds=seconds)
        parent_plan = pipeline.read(parent / "storyboard.json") if parent else {}
        plan = pipeline.read(folder / "storyboard.json")
        result = pipeline.make_speech(project, plan, folder, parent, parent_plan, self.bridge, lambda *_: None)
        # The worker reloads the persisted storyboard between synthesis and mixing.
        saved = Plan.model_validate_json((folder / "storyboard.json").read_text()).model_dump()
        self.assertEqual(saved["voice"], result["voice"])
        self.assertEqual(pipeline.read(folder / "speech.json")["items"], result["items"])
        scenes, duration, fit = audio_mix.timeline(saved["scenes"], result["items"], seconds, saved["voice"])
        self.assertEqual(fit["status"], "fit")
        self.assertEqual(duration, seconds)
        self.assertEqual(sum(round(s["duration"] * 24) for s in scenes), seconds * 24)
        metrics = audio_mix.narration_track(folder, scenes, duration)
        self.assertLessEqual(metrics["longest_internal_silence"], saved["voice"]["max_gap_seconds"] + .25)
        with wave.open(str(folder / "narration.wav")) as track:
            self.assertEqual(track.getnframes(), seconds * RATE)
        for i, (scene, item) in enumerate(zip(scenes, result["items"])):
            if not scene["narration"]:
                continue
            with wave.open(str(folder / f"voice-{i}.wav")) as audio:
                self.assertAlmostEqual(item["duration"], audio.getnframes() / audio.getframerate())
            self.assertAlmostEqual(item["segments"][-1]["end"], item["duration"], places=5)
            self.assertEqual(item["segments"][0]["text"], speech.spoken_text(scene["narration"]))
            self.assertEqual(item["fingerprint"], pipeline.speech_key(scene["narration"], saved["voice"], "fixture"))
            self.assertLessEqual(scene["voice_start"] + item["duration"], scene["start"] + scene["duration"])
        return result, scenes

    def test_regular_overrun_retimes_before_rewrite_and_reuses_fitted_cache(self):
        job = self.root / "regular"
        plan = self.prepare(job, [("첫 대사입니다.", 8), ("다음 대사입니다.", 8)])
        result, _ = self.produce(job)
        self.assertEqual(self.requests, [["첫 대사입니다.", "다음 대사입니다."]])
        self.assertTrue(result["pace_fitted"])
        self.assertGreater(result["voice"]["speed"], 1)
        self.assertLessEqual(result["voice"]["speed"], 1.2)
        saved = pipeline.read(job / "storyboard.json")
        self.assertEqual(saved["scenes"], plan["scenes"])
        self.assertEqual(saved["captions"], plan["captions"])
        for i, text in enumerate(self.requests[0]):
            self.assertEqual((job / f"voice-{i}-raw.wav").read_bytes(), base64.b64decode(self.clips[text]["audio"]))
        before = {p.name: p.read_bytes() for p in job.glob("voice-*.wav")}
        retried, _ = self.produce(job)
        self.assertEqual(retried["items"], result["items"])
        self.assertEqual(retried["voice"], result["voice"])
        self.assertEqual({p.name: p.read_bytes() for p in job.glob("voice-*.wav")}, before)

    def test_measured_gap_includes_both_wav_edges_and_inter_scene_padding(self):
        job = self.root / "combined-gap"
        # 12.8 / 15 meets 85% coverage. 1.1 s per scene also passes the nominal
        # gap check, but the two quiet edges push the actual gap above 1.75 s.
        self.prepare(job, [("앞 문장.", 6.4, 0, .4), ("뒤 문장.", 6.4, .4, 0)])
        result, _ = self.produce(job)
        self.assertEqual(self.requests, [["앞 문장.", "뒤 문장."]])
        self.assertGreaterEqual(result["voice"]["speed"], .8)
        self.assertLess(result["voice"]["speed"], 1)

    def test_very_short_script_rewrites_once_and_retries_pace_on_new_recording(self):
        job = self.root / "rewrite"
        plan = self.prepare(job, [("도입입니다.", 6), ("짧은 끝.", 3)])
        project = Project(session_id="fixture", title="시험", duration_seconds=15)
        replacement = "충분히 긴 마지막 문장입니다."
        self.clips[replacement] = recording(replacement, 6)
        calls = []
        def bridge(op, data):
            if op == "author":
                self.assertEqual(data["phase"], "rewrite")
                self.assertEqual(data["data"]["measured"]["status"], "too_short")
                calls.append("rewrite")
                return {"narrations": ["도입입니다.", replacement]}
            self.assertEqual(op, "speech")
            calls.append(data["texts"])
            return {"reference_sha256":REFERENCE["reference_sha256"], "model":"drama-rs-q4","voice_preset":"sohee",
                    "items":[dict(self.clips[t]) for t in data["texts"]]}
        result = pipeline.make_speech(project, plan, job, None, {}, bridge, lambda *_: None)
        self.assertEqual(calls, [["도입입니다.", "짧은 끝."], "rewrite", [replacement]])
        self.assertTrue(result["pace_fitted"])
        self.assertLess(result["voice"]["speed"], 1)
        self.assertEqual(pipeline.read(job / "duration-fit.json")[-1]["status"], "fit")
        self.assertEqual(pipeline.read(job / "storyboard.json")["scenes"][-1]["narration"], replacement)
        self.assertEqual((job / "voice-1-raw.wav").read_bytes(), base64.b64decode(self.clips[replacement]["audio"]))

    def test_default_speed_cache_survives_numeric_json_roundtrip(self):
        job = self.root / "default-speed"
        plan = self.prepare(job, [("같은 음성.", 14.25)])
        plan["voice"]["speed"] = 1
        pipeline.save(job / "storyboard.json", plan)
        project = Project(session_id="fixture", title="시험", duration_seconds=15)
        pipeline.make_speech(project, plan, job, None, {}, self.bridge, lambda *_: None)
        reloaded = Plan.model_validate_json((job / "storyboard.json").read_text()).model_dump()
        self.assertIsInstance(reloaded["voice"]["speed"], float)
        pipeline.make_speech(project, reloaded, job, None, {}, self.bridge, lambda *_: None)
        self.assertEqual(self.requests, [["같은 음성."]])

    def test_already_fitting_narration_keeps_fixed_card_and_captions(self):
        job = self.root / "fixed"
        plan = self.prepare(job, [("앞 문장.", 6.75), ("", .5), ("뒤 문장.", 6.75)], verbatim=True)
        result, scenes = self.produce(job)
        self.assertEqual(self.requests, [["앞 문장.", "뒤 문장."]])
        self.assertEqual(pipeline.read(job / "storyboard.json"), plan)
        self.assertEqual(result["voice"], plan["voice"])
        self.assertFalse(result.get("pace_fitted"))
        self.assertEqual(scenes[1]["duration"], .5)
        self.assertEqual(scenes[1]["voice_duration"], 0)
        self.assertEqual(scenes[1]["segments"], [])
        self.assertFalse((job / "voice-1.wav").exists())
        with wave.open(str(job / "narration.wav")) as track:
            track.setpos(round(scenes[1]["start"] * RATE))
            self.assertFalse(any(track.readframes(RATE // 2)))

    def test_parent_audio_pair_is_copied_and_retimed_only_in_revision(self):
        parent = self.root / "parent"
        plan = self.prepare(parent, [("그대로 읽습니다.", 14.25)])
        self.produce(parent)
        original = snapshot(parent)
        child = self.root / "revision"
        child.mkdir()
        pipeline.save(child / "storyboard.json", plan)
        self.produce(child, parent=parent)
        for name in ("voice-0.wav", "voice-0-raw.wav"):
            self.assertEqual((child / name).read_bytes(), (parent / name).read_bytes())
        result, _ = self.produce(child, seconds=13, parent=parent)
        self.assertGreater(result["voice"]["speed"], 1)
        self.assertNotEqual((child / "voice-0.wav").read_bytes(), (parent / "voice-0.wav").read_bytes())
        self.assertEqual((child / "voice-0-raw.wav").read_bytes(), (parent / "voice-0-raw.wav").read_bytes())
        self.assertEqual(snapshot(parent), original)

    def test_unfit_fixed_or_tagged_text_is_never_rewritten(self):
        for name, text, fixed in (("fixed", "바꾸지 않습니다.", True), ("tagged", "[calm] 대사입니다.", False)):
            with self.subTest(name=name):
                self.requests.clear()
                job = self.root / name
                plan = self.prepare(job, [(text, 9)], verbatim=fixed)
                with self.assertRaises(ValueError):
                    self.produce(job, seconds=5)
                self.assertEqual(self.requests, [[text]])
                self.assertEqual(pipeline.read(job / "storyboard.json")["scenes"], plan["scenes"])

    def test_rejected_tempo_never_replaces_the_original_audio(self):
        job = self.root / "rejected"
        text = "[calm] 긴 쉼을 지킵니다."
        self.prepare(job, [(text, 6.6, 0, 2.3), ("[calm] 이어집니다.", 6.6)])
        with self.assertRaisesRegex(ValueError, "빈 구간"):
            self.produce(job)
        attempts = pipeline.read(job / "duration-fit.json")
        self.assertGreater(len(attempts), 1)
        self.assertTrue(all(trial["status"] == "gap_too_long" for trial in attempts))
        self.assertEqual((job / "voice-0.wav").read_bytes(), base64.b64decode(self.clips[text]["audio"]))
        self.assertEqual(pipeline.read(job / "storyboard.json")["voice"]["speed"], 1)
        self.assertFalse(list(job.glob("pace-*")))

    def test_frame_rounding_must_fit_before_the_timeline_is_accepted(self):
        scenes = [{"narration": "대사"}] * 3
        # 3 * 4.74 s + 3 * .24 s fits in 14.94 s on paper but needs 360 frames.
        fit = audio_mix.narration_fit(scenes, [{"duration": 4.74}] * 3, 14.94,
                                     {"max_gap_seconds": 1.5, "min_coverage": .85})
        self.assertEqual(fit["status"], "too_long")

    def test_only_passing_transcripts_for_the_actual_recording_are_reused(self):
        job = self.root / "transcription"
        text = "같은 문장입니다."
        plan = self.prepare(job, [(text, 14.25)])
        result, _ = self.produce(job)
        project = Project(session_id="fixture", title="시험", duration_seconds=15)
        transcribed = []
        def transcribe(operation, payload):
            self.assertEqual(operation, "transcribe")
            transcribed.append(base64.b64decode(payload["audio"]))
            return {"passed": len(transcribed) != 2}
        pipeline.verify_speech(project, plan, result, job, transcribe)
        pipeline.verify_speech(project, plan, result, job, transcribe)
        self.assertEqual(len(transcribed), 1)
        # Different PCM, identical duration, text, reference and speed.
        new_audio = base64.b64decode(recording(text, 14.25, .25)["audio"])
        (job / "voice-0.wav").write_bytes(new_audio)
        with self.assertRaisesRegex(ValueError, "전사"):
            pipeline.verify_speech(project, plan, result, job, transcribe)
        self.assertEqual(transcribed[-1], new_audio)
        result["items"][0]["fingerprint"] = pipeline.speech_key(text, plan["voice"], "fixture")
        pipeline.verify_speech(project, plan, result, job, transcribe)
        self.assertEqual(len(transcribed), 3)

    def test_retry_replaces_only_failed_audio_even_if_parent_matches(self):
        parent = self.root / "parent"
        plan = self.prepare(parent, [("바른 대사.", 7), ("누락된 대사.", 7)])
        self.produce(parent)
        child = self.root / "retry"
        child.mkdir()
        pipeline.save(child / "storyboard.json", plan)
        result, _ = self.produce(child, parent=parent)
        project = Project(session_id="fixture", title="시험", duration_seconds=15)
        with self.assertRaisesRegex(ValueError, "전사"):
            pipeline.verify_speech(project, plan, result, child,
                                   lambda op, data: {"passed": data["expected"] == "바른 대사."})
        self.requests.clear()
        self.produce(child, parent=parent)
        self.assertEqual(self.requests, [["누락된 대사."]])


if __name__ == "__main__":
    unittest.main()

class AutoDurationTests(unittest.TestCase):
    setUp = NarrationFitTests.setUp
    prepare = NarrationFitTests.prepare
    bridge = NarrationFitTests.bridge

    def test_auto_keeps_measured_audio_without_rewrite_or_retime(self):
        folder=self.root/"auto"
        plan=self.prepare(folder,[(f"대사 {i}입니다.",4.4) for i in range(9)])
        project=Project(session_id="fixture",title="길이",series_review=True)
        speech=pipeline.make_speech(project,plan,folder,None,{},self.bridge,lambda *_:None)
        timeline,duration,fit=audio_mix.timeline(plan["scenes"],speech["items"],0,plan["voice"])
        self.assertEqual(len(self.requests),1)
        self.assertFalse(speech.get("pace_fitted"))
        self.assertTrue(40 < duration < 45)
        self.assertEqual(fit["status"],"fit")
        self.assertLessEqual(timeline[-1]["voice_start"]+timeline[-1]["voice_duration"],duration)

    def test_range_includes_scene_gaps_and_silent_endings(self):
        voice={"min_coverage":.85,"max_gap_seconds":1.5}
        for speech,status,duration in [(10,"too_short",30),(25.5,"fit",30),(28,"fit",32.5),(51.5,"fit",55),(54,"too_long",55),(80.3,"too_long",55)]:
            scenes=[{"narration":"말"}]*10+[{"narration":"","duration_seconds":.5}]
            items=[{"duration":speech/10,"segments":[]}]*10+[{"duration":0,"segments":[]}]
            fit=audio_mix.narration_fit(scenes,items,0,voice)
            self.assertEqual((fit["status"],fit["duration_seconds"]),(status,duration))
        self.assertEqual(audio_mix.narration_fit(scenes,items,60,voice)["duration_seconds"],60)

    def test_auto_end_card_does_not_force_rewrite(self):
        voice={"min_coverage":.85,"max_gap_seconds":1.5}
        scenes=[{"narration":"말"}]*11+[{"narration":"","duration_seconds":5}]
        items=[{"duration":36.67274/11,"segments":[]}]*11+[{"duration":0,"segments":[]}]
        spans,duration,fit=audio_mix.timeline(scenes,items,0,voice)
        self.assertEqual(spans[-1]["duration"],1.5)
        self.assertEqual(fit["status"],"fit")
        self.assertTrue(42<duration<43)
        self.assertEqual(audio_mix.narration_fit(scenes,items,45,voice)["explicit_silent_seconds"],5)
        for item in items[:-1]:
            item["duration"]=2.14
        short=audio_mix.narration_fit(scenes,items,0,voice)
        self.assertEqual(short["status"],"too_short")
        self.assertGreater(short["rewrite_length_multiplier"],1)
