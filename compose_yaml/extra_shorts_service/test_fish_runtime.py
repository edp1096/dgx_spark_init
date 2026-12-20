"""Opt-in integration with a running local Rust Fish. No persisted job or published media."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx

import audio_mix
import pipeline
import store
from spec import Plan


@unittest.skipUnless(os.getenv("TEST_LOCAL_FISH") == "1", "requires a running local Fish on port 8726")
class LocalFishTests(unittest.TestCase):
    def test_two_scenes_to_mp4(self):
        calls = []

        def bridge(operation, payload):
            self.assertEqual(operation, "speech")
            calls.append(operation)
            port = int(os.getenv("TEST_LOCAL_FISH_PORT", "8726"))
            response = httpx.post(f"http://127.0.0.1:{port}/v1/audio/batch", trust_env=False,
                                  json={"texts": payload["texts"], "voice": payload["voice"]},
                                  timeout=300)
            response.raise_for_status()
            return response.json()

        plan = Plan(title="기상 관찰", design_brief="음성 시험", voice={"preset": "sohee"},
                    scenes=[{"title": "아침", "narration": "아침 햇살이 비치는 창가에 작은 화분이 놓여 있습니다."},
                            {"title": "오후", "narration": "오후가 되자 잎사귀 위로 물방울이 떨어집니다."}]).model_dump()
        project = store.Project(session_id="test-fish", title=plan["title"], bgm=False)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            def make():
                return pipeline.make_speech(project, plan, folder, None, {}, bridge, lambda *_: None)
            speech = make()
            self.assertEqual(speech["model"], "drama-rs-q4")
            self.assertEqual([item["voice_preset"] for item in speech["items"]], ["sohee", "sohee"])
            self.assertEqual(speech["items"], make()["items"])
            self.assertEqual(calls, ["speech"])
            timeline, seconds, _ = audio_mix.timeline(plan["scenes"], speech["items"], 0, plan["voice"])
            track = audio_mix.narration_track(folder, timeline, seconds)
            self.assertGreater(track["energy_active_seconds"], 1)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=360x640:r=24",
                            "-t", str(seconds), "-threads", "2", str(folder/"render.mp4")], check=True)
            audio_mix.mux(folder, seconds, {"kind": "none"})
            info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                                       "-of", "json", str(folder/"final.mp4")]))
            streams = {s["codec_type"]: s for s in info["streams"]}
            self.assertEqual(streams["audio"]["codec_name"], "aac")
            self.assertAlmostEqual(float(streams["audio"]["duration"]), seconds, delta=.1)
            self.assertAlmostEqual(float(streams["video"]["duration"]), seconds, delta=.1)
            print("Fish batch", speech["model"], "seconds", seconds, "voiced", track["energy_active_seconds"])
