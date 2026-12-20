from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from pydantic import ValidationError
import api


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        api.busy = api.quiescing = False
        api.backend = "ace-music"
        self.payload = api.Generation(prompt="gentle solo piano")

    async def test_progress_is_scoped_and_redacted(self):
        self.addCleanup(setattr, api, "progress_id", "")
        api.progress_id, api.progress_seq, api.progress_event = "a"*32, 0, {}
        data = dict(stage="vae", decodedFrames=768, targetFrames=1500, percent=71, prompt="private")
        api.update_progress(data)
        api.update_progress(data)
        result = await api.progress(api.progress_id)
        self.assertEqual(result["next"], 1)
        self.assertEqual(result["events"][0]["step"], 71)
        self.assertIn("768/1500", result["events"][0]["detail"])
        self.assertNotIn("private", str(result))
        self.assertFalse((await api.progress("b"*32))["events"])
        self.assertFalse((await api.progress(api.progress_id, 1))["events"])

    def test_only_flash_is_advertised(self):
        self.assertEqual(api.Generation.model_json_schema()["properties"]["model"]["const"], self.payload.model)
        self.assertEqual(self.payload.model, "ace-music-v1-flash")
        self.assertEqual(self.payload.lyrics, "")
        self.assertIsNone(self.payload.language)
        for n in (1, 30, 120):
            api.Generation(prompt="piano", duration_seconds=n)
        for opts in ({"model":"old"}, {"duration_seconds":0}, {"duration_seconds":121}, {"language":"ABC"},
                     {"lyrics":"a"*4091, "prompt":"abcdef"}, {"bpm":301}, {"inference_steps":8}):
            with self.subTest(args=list(opts.keys())), self.assertRaises(ValidationError):
                api.Generation(**{"prompt":"piano",**opts})

    def test_explicit_lyrics_preserved(self):
        data=api.Generation(prompt="piano", lyrics="[Verse]\n손을 잡아", language="ko")
        self.assertEqual(data.language,"ko")
        self.assertIn("손을 잡아",data.lyrics)
        self.assertIsNone(api.Generation(prompt="piano", lyrics="  ", language="ko").language)

    async def test_quality_failure_propagates_retry_marker(self):
        async def spawn(*args, **kwargs):
            kwargs["stdout"].write(b"MusicQualityError: premature end\n")
            kwargs["stdout"].flush()
            return SimpleNamespace(returncode=1)
        with patch.object(api.asyncio, "create_subprocess_exec", spawn):
            with self.assertRaises(HTTPException) as error:
                await api.generate(self.payload, None)
        self.assertEqual(error.exception.status_code, 502)
        self.assertEqual(error.exception.detail, "MUSIC_QUALITY_REJECTED premature end")
        self.assertFalse(api.busy)

    async def test_cancel_kills_child_before_releasing_busy_flag(self):
        process = SimpleNamespace(returncode=None, pid=12345)
        async def wait():
            process.returncode = -15
        process.wait = wait
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=True))
        with patch.object(api.asyncio, "create_subprocess_exec", AsyncMock(return_value=process)), patch.object(api.os, "killpg") as kill:
            with self.assertRaises(HTTPException) as error:
                await api.generate(self.payload, request)
        self.assertEqual(error.exception.status_code, 499)
        kill.assert_called_once()
        self.assertIsNotNone(process.returncode)
        self.assertFalse(api.busy)

    async def test_backend_failure_has_no_audio_fallback(self):
        async def spawn(*args, **kwargs):
            kwargs["stdout"].write(b"CUDA allocation failed")
            kwargs["stdout"].flush()
            return SimpleNamespace(returncode=1)
        with patch.object(api.asyncio, "create_subprocess_exec", spawn):
            with self.assertRaises(HTTPException) as error:
                await api.generate(self.payload, None)
        self.assertEqual(error.exception.status_code, 502)
        self.assertIn("CUDA allocation failed", error.exception.detail)
        self.assertFalse(api.busy)

    async def test_busy_and_wrong_model_never_launch_child(self):
        with patch.object(api.asyncio, "create_subprocess_exec", AsyncMock()) as spawn:
            api.busy = True
            with self.assertRaises(HTTPException) as error:
                await api.generate(self.payload, None)
            self.assertEqual(error.exception.status_code, 409)
            api.busy = False
            with self.assertRaises(ValidationError):
                api.Generation(model="heartmula", prompt="solo piano")
            spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
