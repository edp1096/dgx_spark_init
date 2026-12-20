import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

import authoring
import music
import visual_cuts
import voice_quality


class TimingTests(unittest.TestCase):
    def test_actual_pcm_beats_and_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bgm.wav'
            for bpm in (90, 120, 150, 0):
                samples = np.zeros(12 * 22050)
                times = np.arange(.25, 12, 60/bpm) if bpm else []
                t = np.arange(2205)/22050
                for i, start in enumerate(times):
                    pos = round(start * 22050)
                    samples[pos:pos+2205] = (1 if i%4==0 else .45)*np.exp(-45*t)*np.sin(2*np.pi*100*t)
                with wave.open(str(path),'wb') as f:
                    f.setparams((1,2,22050,0,'NONE',''))
                    f.writeframes((samples*30000).astype('<i2').tobytes())
                result = music.beat_times(path)
                self.assertEqual(len(result), len(times), bpm)
                if bpm:
                    np.testing.assert_allclose(result, times, atol=1/24)

    def test_limits_and_exact_length(self):
        counts = [48, 48, 48]
        visual_cuts.align_counts(counts, [3.125,4.875], [40]*3, [False]*3, 1, [52,52,52])
        self.assertEqual(counts,[51,42,51])
        visual_cuts.align_counts(counts, [2], [40]*3, [True]*3)
        self.assertEqual(counts,[51,42,51])

    def test_caption_reading_and_explicit_timing(self):
        plan = dict(captions={}, scenes=[dict(narration='안녕하세요') for _ in range(2)])
        timeline, total, fit = authoring.caption_scenes(plan,6,[3.125])
        self.assertEqual(timeline[1]['start'],3.125)
        self.assertEqual(timeline[-1]['start']+timeline[-1]['duration'],total)
        self.assertGreaterEqual(fit['shortest_caption_seconds'],1.25)
        plan['scenes'][0]['duration_seconds']=3
        self.assertEqual(authoring.caption_scenes(plan,6,[3.125])[0][1]['start'],3)

    def test_narration_keeps_audio_clock(self):
        rows = [dict(start=i, duration=3, voice_start=i+.12, voice_duration=2.8) for i in (0,3)]
        visual_cuts.align_scenes(rows,[3.16,2.83])
        self.assertEqual(rows[1]['start'],3)
        visual_cuts.align_scenes(rows,[3.04])
        self.assertEqual(rows[1]['start'],73/24)
        self.assertEqual(rows[1]['voice_start'],3.12)
        self.assertEqual(sum(r['duration'] for r in rows),6)

    def test_only_duplicate_handoff_is_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shots = []
            for index, first in enumerate((0,23,80)):
                asset = str(index)+'.mkv'
                raw = np.repeat(np.arange(first, first+24, dtype=np.uint8), 32*32)
                subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-s','32x32','-pix_fmt','gray',
                                '-r','24','-i','-','-c:v','ffv1',asset],cwd=folder,input=raw.tobytes(),check=True)
                shots.append(dict(asset=asset,kind='video',available=24,frames=24))
            visual_cuts.remove_shared_frames(folder, shots)
            self.assertEqual([s.get('skip_first',False) for s in shots],[False,True,False])
            visual_cuts._encode(folder, folder/'join.mp4', shots, '32:32')
            self.assertEqual(visual_cuts._video_frames(folder/'join.mp4'),72)

    def test_korean_endings(self):
        sentence = '오늘은 맑습니다 다음에 다시 만나요'
        self.assertEqual(voice_quality.ending_issue(sentence, sentence+' 다시 만나요'),'repeated_ending')
        self.assertEqual(voice_quality.ending_issue(sentence, sentence[:-3]),'missing_ending')
        self.assertIsNone(voice_quality.ending_issue(sentence+' 만나요', sentence+' 만나요'))
        self.assertIsNone(voice_quality.ending_issue(sentence, sentence.replace('맑','막')))
        self.assertIsNone(voice_quality.ending_issue('시간은 12시 30분입니다','시간은 열두 시 삼십 분입니다'))
