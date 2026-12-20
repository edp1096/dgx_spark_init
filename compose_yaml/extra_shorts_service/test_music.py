"""Exercise the short-video music bridge with generated PCM fixtures and real FFmpeg filters."""
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
import wave

import numpy as np

import audio_mix
import music
import pipeline
from spec import MUSIC_MODEL, Music, Plan
from store import Project


RATE = 48000


def wav(seconds, *, quiet=None, rate=RATE, channels=2, empty_right=False, width=2):
    frames = round(seconds * rate)
    seconds_at = np.arange(frames) / rate
    samples = np.stack([np.cos(2*np.pi*hz*seconds_at) for hz in (317, 601)], axis=1)
    if quiet:
        samples[round(quiet[0]*rate):round(quiet[1]*rate)] = 0
    if empty_right:
        samples[:, 1] = 0
    binary = io.BytesIO()
    with wave.open(binary, "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(width)
        f.setframerate(rate)
        scaled = samples[:, :channels] * 5000
        if width == 3:
            packed = (scaled * 256).astype("<i4").view(np.uint8).reshape(-1, 4)
            f.writeframes(packed[:, :3].tobytes())
        else:
            f.writeframes(scaled.astype("<i2").tobytes())
    return binary.getvalue()


def response(data, **overrides):
    metadata = {
        "model": "ace-music-v1-flash",
        "backend": "ace-music",
        "config": "ACE-Music-V1-Flash",
        "instrumental": True,
        "sha256": hashlib.sha256(data).hexdigest(),
        **overrides,
    }
    return {"audio": base64.b64encode(data).decode(), "metadata": metadata}


class MusicTests(unittest.TestCase):
    def test_health_advertises_loaded_music_contract(self):
        import api
        self.assertEqual(api.health()["music_model"], "ace-music-v1-flash")
        self.assertTrue(api.health()["music_pcm24"])

    def test_pcm24_master_roundtrip_and_signal(self):
        master = wav(3, width=3)
        record = self.produce(3, lambda op, payload: response(master))
        raw = self.folder / "music-original.wav"
        self.assertEqual(raw.read_bytes(), master)
        with wave.open(str(self.folder / "bgm.wav")) as mixed:
            self.assertEqual(mixed.getsampwidth(), 3)
        self.assertAlmostEqual(music.validate_music(raw, 3)["rms"], 5000 / 32768 / np.sqrt(2), places=6)
        self.assertGreater(record["mix_quality"]["active_fraction"], .92)
        raw.write_bytes(wav(3, width=3, empty_right=True))
        with self.assertRaisesRegex(ValueError, "무음 채널"):
            music.validate_music(raw, 3)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.project = SimpleNamespace(session_id="fixture")
        self.plan = {"music": Music(kind="generated", prompt="Soft piano", seed=42, bpm=80).model_dump()}
        self.calls = []

    def bridge(self, operation, payload):
        self.assertEqual(operation, "music")
        self.assertEqual(payload["session_id"], "fixture")
        request = payload["music"]
        self.assertEqual(set(request), {"model", "prompt", "duration_seconds", "seed", "bpm"})
        self.assertEqual(request["model"], "ace-music-v1-flash")
        self.assertIn("instrumental", request["prompt"])
        self.assertIn("cadence", request["prompt"])
        self.assertLessEqual(len(request["prompt"]), 2000)
        self.calls.append(request)
        return response(wav(request["duration_seconds"]))

    def produce(self, duration, bridge=None):
        return music.prepare(self.project, self.plan, self.folder, None, duration, bridge or self.bridge)

    def test_short_first_take_matches_requested_length_and_keeps_the_original(self):
        self.plan["music"]["prompt"] = "나무 사이의 피아노 " * 180
        record = self.produce(3)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual((record["request"]["duration_seconds"], record["request"]["seed"], record["request"]["bpm"]),
                         (3, 42, 80))
        self.assertEqual((self.folder/"music-original.wav").read_bytes(), wav(3))
        self.assertEqual(record["metadata"]["sha256"], hashlib.sha256(wav(3)).hexdigest())
        with wave.open(str(self.folder/"bgm.wav")) as f:
            self.assertEqual((f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()),
                             (RATE, 2, 2, 3 * RATE))
            data = np.frombuffer(f.readframes(3*RATE), dtype="<i2").reshape(-1, 2)
        self.assertLess(np.max(np.abs(data[[0, -1]])), 25)
        self.assertFalse(np.array_equal(data[:, 0], data[:, 1]))
        self.assertGreater(record["mix_quality"]["active_fraction"], .92)

    def test_early_ending_and_internal_silence_retry_with_bounded_duration_and_seed(self):
        self.plan["music"]["seed"] = 2147483647
        def bridge(op, payload):
            accepted = self.bridge(op, payload)
            if len(self.calls) == 1:
                return response(wav(10, quiet=(7, 10)))
            if len(self.calls) == 2:
                return response(wav(11, quiet=(3, 5)))
            return accepted

        record = self.produce(10, bridge)
        self.assertEqual([a["accepted"] for a in record["attempts"]], [False, False, True])
        self.assertEqual([c["seed"] for c in self.calls], [2147483647, 0, 1])
        self.assertEqual([c["duration_seconds"] for c in self.calls], [10, 11, 11])
        self.assertEqual(record["quality"]["duration"], 11)
        self.assertEqual(record["mix_quality"]["duration"], 10)
        self.assertEqual(record["quality"]["start_frame"], RATE)
        self.assertEqual((self.folder/"music-original.wav").read_bytes(), wav(11))

    def test_short_generation_fails_without_padding_or_synthesis(self):
        def bridge(op, payload):
            self.calls.append(payload["music"])
            return response(wav(1 - 1/RATE))
        with self.assertRaisesRegex(ValueError, "길이가 부족"):
            self.produce(1, bridge)
        self.assertEqual(len(self.calls), 3)
        self.assertFalse((self.folder/"bgm.wav").exists())
        self.assertFalse((self.folder/"music.json").exists())

    def test_reuses_verified_parent_and_regenerates_changed_prompt(self):
        first = self.produce(2)
        revised = self.folder/"revision"
        revised.mkdir()
        def revision():
            return music.prepare(self.project, self.plan, revised, self.folder, 2, self.bridge)
        self.assertEqual(first, revision())
        self.assertEqual(len(self.calls), 1)
        for name in ("music-original.wav", "music.json", "bgm.wav"):
            self.assertEqual((revised/name).read_bytes(), (self.folder/name).read_bytes())
        self.plan["music"]["prompt"] = "Bright jazz piano"
        self.assertNotEqual(first["fingerprint"], revision()["fingerprint"])
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(json.loads((self.folder/"music.json").read_text()), first)

    def test_cache_distinguishes_precise_video_duration_and_recovers_from_damaged_files(self):
        for seconds in (2 + 1/24, 2 + 8/24):
            self.produce(seconds)
            with wave.open(str(self.folder/"bgm.wav")) as f:
                self.assertEqual(f.getnframes(), round(seconds * RATE))
        self.assertEqual(len(self.calls), 2)
        (self.folder/"bgm.wav").write_bytes(b"broken")
        self.produce(seconds)
        self.assertEqual(len(self.calls), 2)
        (self.folder/"music-original.wav").write_bytes(b"damaged")
        (self.folder/"music-candidate-0.wav").write_bytes(b"damaged")
        self.produce(seconds)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual((self.folder/"music-original.wav").read_bytes(), wav(3))

    def test_invalid_source_and_identity_never_pass_as_music(self):
        for label, invalid in (
            ("silent", response(wav(1, quiet=(0, 1)))),
            ("dead right channel", response(wav(1, empty_right=True))),
            ("mono", response(wav(1, channels=1))),
            ("wrong rate", response(wav(1, rate=44100))),
            ("damaged", response(b"broken")),
            ("vocal", response(wav(1), instrumental=False)),
            ("other model", response(wav(1), model="other")),
            ("other backend", response(wav(1), backend="other")),
            ("other config", response(wav(1), config="other")),
            ("wrong checksum", response(wav(1), sha256="0"*64)),
        ):
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    self.produce(1, lambda *_: invalid)
                self.assertFalse((self.folder/"bgm.wav").exists())

    def test_short_video_uses_the_natural_ending_unless_that_interval_is_quiet(self):
        record = self.produce(2.5)
        self.assertEqual(record["quality"]["start_frame"], RATE // 2)
        self.plan["music"]["seed"] += 1
        record = self.produce(2.5, lambda *_: response(wav(3, quiet=(2.5, 3))))
        self.assertEqual(record["quality"]["start_frame"], 0)
        self.assertEqual(record["mix_quality"]["duration"], 2.5)

    def test_retries_only_explicit_music_quality_errors_from_the_worker(self):
        def retryable(op, req):
            if not self.calls:
                self.calls.append(req["music"])
                raise RuntimeError("MUSIC_QUALITY_REJECTED Early ending\n")
            return self.bridge(op, req)
        record = self.produce(2, retryable)
        self.assertEqual([request["seed"] for request in self.calls], [42, 43])
        self.assertIn("MUSIC_QUALITY_REJECTED", record["attempts"][0]["error"])
        self.assertTrue(record["attempts"][1]["accepted"])

    def test_nested_error_and_failed_resource_cleanup_do_not_trigger_another_generation(self):
        for detail in (
            '음악 생성 HTTP 500: {"detail":"MUSIC_QUALITY_REJECTED Early ending"}',
            'MUSIC_QUALITY_REJECTED_OTHER failure',
            'MUSIC_QUALITY_REJECTED Silent music; 메모리 회수 실패: worker',
            'CUDA failure\nMUSIC_QUALITY_REJECTED Silent music',
        ):
            with self.subTest(detail=detail):
                self.calls.clear()
                def fail(op, req):
                    self.calls.append(req["music"])
                    raise RuntimeError(detail)
                with self.assertRaises(RuntimeError) as caught:
                    self.produce(2, fail)
                self.assertEqual(str(caught.exception), detail)
                self.assertEqual(len(self.calls), 1)

    def test_backend_failure_propagates(self):
        def bridge(*_):
            self.calls.append("error")
            raise RuntimeError("CUDA failure")
        with self.assertRaisesRegex(RuntimeError, "CUDA failure"):
            self.produce(10, bridge)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse((self.folder/"bgm.wav").exists())

    def test_migration_preserves_saved_score_choices_and_does_not_change_the_parent(self):
        project = Project(session_id="fixture", title="작업", narration_enabled=False)
        raw = {"version": 3, "title": "작업", "design_brief": "자막", "scenes": [{"title":"장면", "caption":"바람 소리"}],
               "music": {**self.plan["music"], "model":"retired"}}
        with self.assertRaises(ValueError):
            Plan.for_project(raw, False)
        pipeline.save(self.folder/"storyboard.json", raw)
        plan = pipeline.plan_project(project, self.folder, {}, [], None)
        self.assertEqual(plan["music"], {**raw["music"], "model":MUSIC_MODEL})
        self.assertEqual(raw["music"]["model"], "retired")
        self.assertNotIn("voice", plan)
        self.assertEqual(Plan.model_json_schema()["$defs"]["Music"]["properties"]["model"]["const"], MUSIC_MODEL)

    def test_only_revisions_accept_a_saved_music_model_and_keep_the_parent_intact(self):
        import store
        from unittest.mock import patch

        raw = {"version": 3, "title": "작업", "design_brief": "자막", "scenes": [{"title":"장면", "caption":"바람 소리"}],
               "music": {**self.plan["music"], "model":"retired"}}
        with patch.object(store, "ROOT", self.folder):
            store.initialize()
            project = Project(session_id="fixture", title="작업", narration_enabled=False)
            parent = store.create(project)
            with self.assertRaises(ValueError):
                store.create(project.model_copy(update={"plan": raw}))
            revision = project.model_copy(update={"source_job_id": parent["id"], "plan": raw})
            with self.assertRaisesRegex(ValueError, "다른 대화"):
                store.create(revision.model_copy(update={"session_id": "other"}))
            child = store.create(revision)
            self.assertEqual(child["project"]["plan"]["music"], {**raw["music"], "model":MUSIC_MODEL})
            self.assertEqual(raw["music"]["model"], "retired")
            self.assertIsNone(store.get(parent["id"])["project"]["plan"])

    def test_largest_duration_does_not_exceed_worker_limit(self):
        def reject(op, payload):
            self.calls.append(payload["music"])
            return response(wav(1))
        with self.assertRaisesRegex(ValueError, "길이가 부족"):
            self.produce(120, reject)
        self.assertEqual([c["duration_seconds"] for c in self.calls], [120, 120, 120])

    def test_final_mux_preserves_distinct_left_and_right_music_with_or_without_voice(self):
        self.produce(1)
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=96x160:r=24:d=1",
                        "-an", "-c:v", "libx264", str(self.folder/"render.mp4")], check=True)
        (self.folder/"narration.wav").write_bytes(wav(1, rate=44100, channels=1, quiet=(0, 1)))
        for narrated in (False, True):
            with self.subTest(narrated=narrated):
                audio_mix.mux(self.folder, 1, self.plan["music"], narration_enabled=narrated)
                output = str(self.folder/"final.mp4")
                info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a",
                                                          "-show_streams", "-of", "json", output]))
                audio = info["streams"][0]
                self.assertEqual((audio["sample_rate"], audio["channels"]), ("48000", 2))
                pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", output, "-vn", "-f", "f32le", "-"])
                channels = np.frombuffer(pcm,"<f4").reshape(-1,2)[:RATE]
                peaks = np.abs(np.fft.rfft(channels, axis=0)).argmax(axis=0)
                self.assertEqual(list(peaks), [317, 601])


if __name__ == "__main__":
    unittest.main()
