"""CPU-only waveform tests for the Flash postprocessor inside the music image."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import generate as music


class WaveformTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name, "music.wav")
        x = np.arange(music.RATE * 3) / music.RATE
        self.wave = np.stack([.4 * np.sin(2 * np.pi * f * x) for f in (220, 440)], axis=1).astype("float32")

    def test_tensa_payload_and_vocal_options(self):
        request = dict(prompt="Warm piano", duration_seconds=3, seed=0, language="ko")
        self.assertEqual(music.payload_for(request), dict(prompt="Warm piano", durationSecs=3,
                                                         seed=0, useAbc=False))
        request.update(lyrics="오늘은", bpm=120)
        self.assertEqual(music.payload_for(request), dict(prompt="Warm piano", durationSecs=3,
                         seed=0, useAbc=True, lyrics="오늘은", language="ko", bpm=120))

    def test_tensa_artifact_and_failure(self):
        child = Mock()
        child.poll.return_value = None
        for subtype in ("PCM_24", "PCM_16"):
            sf.write(self.output, self.wave, music.RATE, subtype=subtype)
            with patch.object(music, "local_request", side_effect=[
                {}, {"id": "song"}, {"state": "completed", "artifactId": "track"}, self.output.read_bytes()
            ]) as http:
                if subtype == "PCM_24":
                    pcm, _ = music.generate_job(1234, child, {})
                    self.assertEqual(pcm.shape, self.wave.shape)
                    http.assert_called_with(1234, "/v1/artifacts/track", wav=True)
                else:
                    with self.assertRaises(music.MusicQualityError):
                        music.generate_job(1234, child, {})
        with patch.object(music, "local_request", side_effect=[
            {}, {"id": "song"}, {"state": "failed", "error": "failed to load"}
        ]):
            with self.assertRaisesRegex(RuntimeError, "failed to load"):
                music.generate_job(1234, child, {})

    def test_failed_job_reaps_child_and_removes_private_files(self):
        with patch.object(music.subprocess, "Popen") as spawn, patch.object(
                music, "generate_job", side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                music.render(dict(prompt="Piano", duration_seconds=3, seed=1), self.output.parent)
            self.assertFalse(spawn.call_args.kwargs.get("start_new_session"))
            self.assertIn("12", spawn.call_args.args[0])
            spawn.return_value.terminate.assert_called_once()
            spawn.return_value.wait.assert_called_once()
            self.assertFalse(Path(spawn.call_args.kwargs["cwd"]).exists())

    def test_short_eos_rounding_preserves_stereo_and_declared_frames(self):
        for drop in (0, 300):
            details = music.publish(self.wave[:len(self.wave)-drop], 3, self.output)
            stats = music.measure(self.output, 3)
            audio, rate = sf.read(self.output, always_2d=True)
            self.assertEqual((rate, len(audio), details["sample_adjustment"]), (48000, 144000, drop))
            self.assertEqual(stats["clipping_fraction"], 0)
            self.assertGreater(np.abs(audio[:, 0]-audio[:, 1]).max(), .01)
            self.assertLess(np.max(np.abs(audio[-1])), .001)
            self.assertGreater(stats["last_second_rms"], .001)
            self.assertEqual(sf.info(self.output).subtype, "PCM_24")

    def test_pitch_and_ending_survive_small_early_stops(self):
        for duration, missing in ((1, 1920), (3, 4608)):
            with self.subTest(seconds=duration):
                audio = self.wave[:music.RATE * duration - missing]
                details = music.publish(audio, duration, self.output)
                self.assertEqual(details["duration_method"], "rubberband-r3")
                self.assertEqual(details["sample_adjustment"], missing)
                y, rate = sf.read(self.output, always_2d=True)
                self.assertEqual(y.shape, (music.RATE * duration, 2))
                for channel, expected in enumerate((220, 440)):
                    spectrum = np.abs(np.fft.rfft(y[:, channel] * np.hanning(len(y))))
                    self.assertLess(abs(np.argmax(spectrum) * rate / len(y) - expected), 1.5)
                self.assertLess(np.abs(y[-1]).max(), .001)
                self.assertEqual(list(self.output.parent.glob("stretch-*")), [])

    def test_full_length_never_stretches_and_large_drift_still_fails(self):
        original = music.publish(self.wave, 3, self.output)
        self.assertEqual(original["duration_method"], "native")
        for deficit in (5761, 9600):
            with self.assertRaisesRegex(music.MusicQualityError, "duration mismatch"):
                music.publish(self.wave[:-deficit], 3, self.output)

    def test_rejects_short_or_silent_channel_data(self):
        for invalid in [self.wave[:-24000], np.zeros_like(self.wave), self.wave[:, :1], self.wave * np.nan]:
            with self.assertRaises(music.MusicQualityError):
                music.publish(invalid, 3, self.output)
            self.assertFalse(self.output.exists())

    def test_trailing_silence_fails_before_delivery(self):
        self.wave[-music.RATE:] = 0
        music.publish(self.wave, 3, self.output)
        with self.assertRaisesRegex(music.MusicQualityError, "ended"):
            music.measure(self.output, 3)

    def test_unfaded_meter_distinguishes_a_strong_note_and_a_quiet_tail(self):
        strong = music.publish(self.wave, 3, self.output)
        self.assertEqual(len(strong["before_ramp_100ms_rms"]), 10)
        self.assertAlmostEqual(strong["tail_ramp_seconds"], 3 / 8)
        quiet = self.wave.copy()
        quiet[-music.RATE//5:] *= .01
        decay = music.publish(quiet, 3, self.output)
        self.assertAlmostEqual(decay["tail_ramp_seconds"], .08)
        self.assertGreater(strong["before_ramp_last_200ms_rms"],
                           20 * decay["before_ramp_last_200ms_rms"])
        self.assertLess(decay["before_ramp_100ms_rms"][-1], decay["before_ramp_rms"] / 10)

    def test_rejects_a_missing_stereo_channel_in_the_published_file(self):
        self.wave[:, 1] = 0
        music.publish(self.wave, 3, self.output)
        with self.assertRaisesRegex(music.MusicQualityError, "Silent"):
            music.measure(self.output, 3)

    def test_duration_cap(self):
        with self.assertRaises(music.MusicQualityError):
            music.publish(self.wave, 2, self.output)
        with self.assertRaises(music.MusicQualityError):
            music.publish(self.wave, 4, self.output)


if __name__ == "__main__":
    unittest.main()
