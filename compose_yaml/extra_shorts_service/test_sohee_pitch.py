import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from audio_mix import narration_track


class NarrationSourceTests(unittest.TestCase):
    def test_timed_voice_samples_are_unchanged(self):
        rate = 44100
        pcm = (10000*np.sin(2*np.pi*240*np.arange(rate)/rate)).astype('<i2').tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with wave.open(str(folder/"voice-0.wav"), "wb") as out:
                out.setparams((1, 2, rate, 0, "NONE", ""))
                out.writeframes(pcm)
            spans = [{"voice_duration":1, "voice_start":.25}]
            dry = narration_track(folder, spans, 1.5, write=False)
            self.assertFalse((folder/"narration.wav").exists())
            self.assertEqual(dry, narration_track(folder, spans, 1.5))
            with wave.open(str(folder/"narration.wav")) as track:
                silence = bytes(rate//2)
                self.assertEqual(track.readframes(track.getnframes()), silence+pcm+silence)
