"""Caption shorts never synthesize speech or keep a hidden source sound track."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import api
import audio_mix
import authoring
import pipeline
import quote_script
import store
import voice_tools
from spec import Plan


class CaptionShortsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        root = patch.object(store, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        store.initialize()
        self.raw = {"title": "숨", "design_brief": "잠시 쉬어 가는 바다",
                    "headline": {"mode": "none", "duration_seconds": 0},
                    "scenes": [{"title": "고요", "visual": "typography", "caption": "잠시\n멈춰 보세요.", "duration_seconds": 5},
                               {"title": "파도", "visual": "typography", "narration": "파도가 밀려옵니다. 다시 물러갑니다."}]}

    def test_frames_lines_and_captions_are_exact(self):
        plan = Plan.for_project(self.raw, False)
        scenes, seconds, fit = authoring.caption_scenes(plan, 15)
        self.assertEqual([5, 10], [s["duration"] for s in scenes])
        self.assertEqual(15, seconds)
        self.assertEqual(3, fit["caption_count"])
        self.assertEqual([0, 0], [s["voice_duration"] for s in scenes])
        captions = authoring.caption_timeline(scenes, plan["captions"])
        self.assertEqual("잠시\n멈춰 보세요.", captions[0]["text"])
        self.assertEqual([0, 5], [c["start"] for c in captions[:2]])
        self.assertAlmostEqual(15, captions[-1]["start"] + captions[-1]["duration"])
        for left, right in zip(captions, captions[1:]):
            self.assertAlmostEqual(left["start"] + left["duration"], right["start"])
        for c in captions:
            self.assertGreaterEqual(c["duration"], 1.25)
            self.assertAlmostEqual(c["start"] * 24, round(c["start"] * 24))

    def test_split_limits_and_uneven_durations(self):
        self.raw["captions"] = {"max_lines": 2, "max_chars_per_line": 6, "enabled": False}
        self.raw["scenes"][1]["narration"] = "가나다라마바사아자차카타파하 길을 걸어요."
        self.raw["scenes"].append({"title": "끝", "duration_seconds": 1})
        plan = Plan.for_project(self.raw, False)
        for seconds in [15, 29, 60, 120]:
            timeline, duration, _ = authoring.caption_scenes(plan, seconds)
            captions = authoring.caption_timeline(timeline, plan["captions"])
            self.assertEqual(duration, seconds)
            self.assertEqual(1, timeline[-1]["duration"])
            source = "".join("".join(s["narration"].split()) for s in plan["scenes"])
            self.assertEqual(source, "".join("".join(c["text"].split()) for c in captions))
            self.assertTrue(all(len(c["text"].splitlines()) <= 2 for c in captions))
            self.assertTrue(all(len(row) <= 6 for c in captions for row in c["text"].splitlines()))
        self.raw["scenes"][1]["narration"] = "글" * 200
        with self.assertRaisesRegex(ValueError, "읽기에"):
            authoring.caption_scenes(Plan.for_project(self.raw, False), 15)
        with self.assertRaisesRegex(ValueError, "자막 문구"):
            Plan.for_project({**self.raw, "scenes": [{"title": "빈 장면"}]}, False)

    def test_author_cannot_bring_back_voice_and_retries_bad_density_before_media(self):
        project = store.Project(session_id="test", title="쉼", brief="내레이션 없이", narration_enabled=False, duration_seconds=15)
        calls = []

        def bridge(op, payload):
            self.assertEqual((op, payload["phase"]), ("author", "plan"))
            data = payload["data"]
            calls.append(data)
            self.assertFalse(data["narration_enabled"])
            self.assertNotIn("voice_catalog", data)
            self.assertNotIn("target_narration_characters", data)
            if len(calls) == 1:
                return {**self.raw, "scenes": [{"title": "장문", "caption": "글" * 250}]}
            self.assertIn("읽기에", data["feedback"])
            return {**self.raw, "narration_enabled": True, "captions": {"enabled": False}, "voice": {"preset": "unknown"}}

        with patch.object(pipeline.voice_catalog, "get_voice", side_effect=AssertionError), \
             patch.object(pipeline.voice_catalog, "public_catalog", side_effect=AssertionError):
            plan = pipeline.plan_project(project, self.root, {}, [], bridge)
            self.assertEqual(plan, pipeline.plan_project(project, self.root, {}, [], None))
        self.assertNotIn("voice", plan)
        self.assertFalse(plan["narration_enabled"])
        self.assertTrue(plan["captions"]["enabled"])
        self.assertEqual(("generated", "ace-music-v1-flash"), (plan["music"]["kind"], plan["music"]["model"]))
        self.assertEqual(2, len(calls))

    def test_inherit_render_and_explicitly_restore_voice(self):
        with patch.object(store, "get_voice", side_effect=AssertionError), patch.object(store, "selected_voice", side_effect=AssertionError):
            draft = api.project_tool(api.ProjectRequest(action="draft", session_id="test", title="쉼", plan=self.raw,
                                                        narration_enabled=False, bgm=False, duration_seconds=15))
            original = draft["project"]
            self.assertFalse(original["narration_enabled"])
            self.assertIsNone(original["voice_preset"])
            folder = self.root / draft["id"]
            folder.mkdir()
            pipeline.save(folder/"storyboard.json", original["plan"])
            store.update(draft["id"], "preview_ready", "미리보기", 75)
            revision = api.project_tool(api.ProjectRequest(action="revise", job_id=draft["id"], session_id="test", brief="파란색으로"))
            self.assertFalse(revision["project"]["narration_enabled"])
            self.assertFalse(revision["project"]["bgm"])
            child = store.create(store.Project(session_id="test", title="재사용", source_job_id=draft["id"]))
            self.assertFalse(child["project"]["narration_enabled"])
            self.assertFalse(child["project"]["bgm"])
        restored = voice_tools.execute("test", "apply", "sohee", draft["id"])
        self.assertTrue(restored["project"]["narration_enabled"])
        self.assertTrue(restored["project"]["plan"]["narration_enabled"])
        self.assertEqual("sohee", restored["project"]["voice_preset"])
        rendered = api.project_tool(api.ProjectRequest(action="render", session_id="test", job_id=draft["id"]))
        self.assertFalse(rendered["project"]["narration_enabled"])
        self.assertFalse(rendered["project"]["preview_only"])
        self.assertNotIn("voice", rendered["project"]["plan"])

    def test_quote_survives_line_breaks_without_audio_or_citation(self):
        quote = {"speaker": "한가람", "text": "작은 빗방울도 모이면 길을 따라 흐릅니다.",
                 "title": "가상 원전 제목", "url": "https://example.org/test", "sha256": "a"*64}
        self.raw["scenes"][1]["narration"] = "한가람의 말입니다. {{Q1}}"
        project = store.Project(session_id="test", title="쉼", narration_enabled=False, plan=self.raw,
                                verified_quotes=[quote], duration_seconds=15)
        plan = pipeline.plan_project(project, self.root, {}, [], None)
        timeline, duration, _ = authoring.caption_scenes(plan, 15)
        spec = authoring.specification(plan, timeline, duration, [])
        quote_script.check_captions(project, spec)
        self.assertNotIn("example.org", json.dumps(spec))
        self.assertNotIn("{{Q1}}", json.dumps(spec))
        self.assertIn(quote["text"], plan["scenes"][1]["narration"])

    def test_mux_excludes_source_audio_and_stale_voice(self):
        def ffmpeg(*args):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-cpucount", "2", *args], cwd=self.root, check=True)

        ffmpeg("-f", "lavfi", "-i", "color=black:size=72x128:rate=24:duration=1",
               "-f", "lavfi", "-i", "sine=frequency=900:duration=1", "-c:v", "libx264", "-c:a", "aac", "render.mp4")
        for name, frequency in [("narration.wav", 600), ("bgm.wav", 300)]:
            ffmpeg("-f", "lavfi", "-i", f"sine=frequency={frequency}:duration=1", name)
        for speech, music, expected in [(False, False, None), (False, True, 300), (True, False, 600), (True, True, 600)]:
            score = {"kind": "generated" if music else "none", "gain": .22}
            audio_mix.mux(self.root, 1, score, narration_enabled=speech)
            tracks = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json",
                                                         "final.mp4"], cwd=self.root))["streams"]
            self.assertEqual(["video", "audio"] if expected else ["video"], [s["codec_type"] for s in tracks])
            if music:
                self.assertEqual((48000, 2), (int(tracks[1]["sample_rate"]), tracks[1]["channels"]))
            if expected:
                pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", "final.mp4", "-vn", "-ar", "44100",
                                               "-ac", "1", "-f", "f32le", "-"], cwd=self.root)
                spectrum = np.abs(np.fft.rfft(np.frombuffer(pcm, dtype="<f4")[:44100]))
                self.assertEqual(expected, int(spectrum.argmax()))
                if not speech:
                    self.assertLess(spectrum[600] + spectrum[900], spectrum[300] * .01)
                    self.assertEqual(1.0, audio_mix.music_gain(score, False))

    def test_caption_change_at_shot_midpoint_allows_a_short_fade_but_detects_hidden_text(self):
        # Two equal length captions put the shot sample exactly at the fade.
        plan = Plan.for_project({**self.raw, "scenes": [
            {"title": "하루", "visual": "typography", "caption": "해가 떠요. 해가 져요."}]}, False)
        timeline, duration, _ = authoring.caption_scenes(plan, 5)
        timeline[0].update(kind="typography", asset="")
        spec = authoring.specification(plan, timeline, duration, [])
        self.assertEqual(2.5, spec["captions"][1]["start"])
        css = ("#shorts{background:#071426}.visual{position:absolute;inset:0}"
               ".caption{position:absolute;top:520px;left:80px;width:540px;font-size:48px;color:white}")
        js = ("const tl = gsap.timeline();\n"
              "for (const c of spec.captions) tl.fromTo('#'+c.id,{opacity:0},{opacity:1,duration:.15},c.start);")
        for visible in [True, False]:
            extra = "" if visible else "#caption-0-1{opacity:0!important}"
            authoring.compile_composition(self.root, spec, {"css": css + extra, "javascript": js})
            self.assertNotIn("<audio", (self.root/"index.html").read_text())
            subprocess.run(["node", str(Path(authoring.__file__).with_name("audit.mjs")), str(self.root)],
                           stdout=subprocess.PIPE, timeout=45)
            audit = pipeline.read(self.root/"audit.json")
            self.assertEqual(visible, audit["passed"], audit["issues"])
            self.assertTrue(any(abs(s["time"] - 2.7) < .01 for s in audit["samples"]))
            if not visible:
                self.assertTrue(any(i["code"] == "caption_hidden" for i in audit["issues"]))

class AutoCaptionDuration(unittest.TestCase):
    def test_auto_duration(self):
        for size in [3,20,32]:
            plan={"captions":{},"scenes":[{"narration":"글"*size} for _ in range(9)]}
            _,duration,_=authoring.caption_scenes(plan,0)
            self.assertEqual(duration,min(55,max(30,9*size/5)))
