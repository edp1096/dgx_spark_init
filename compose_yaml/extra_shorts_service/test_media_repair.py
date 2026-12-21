import unittest

import pipeline
import visual_cuts


class RepairTests(unittest.TestCase):
    def test_media_indices_follow_time_and_exclude_locked_scenes(self):
        audit = {"previews":[{"time":t} for t in (.5, 4, 6, 8)]}
        scenes = [{"visual":"video", "start":2*i, "duration":2} for i in range(5)]
        scenes[3]["attachment_id"] = "source"
        scenes[4]["reuse_scene"] = 0
        review = {"passed":False, "media_frames":[2,3,4]}
        self.assertEqual(pipeline.affected_scenes(review, audit, scenes), {2})
        review = {"passed":False, "issues":["Repeated strips and inconsistent lighting"]}
        self.assertEqual(pipeline.affected_scenes(review, audit, scenes), {0,2})
        review["issues"] = ["Caption has poor contrast"]
        self.assertFalse(pipeline.affected_scenes(review, audit, scenes))

    def test_new_media_keys_without_modifying_plan(self):
        original = {"image_prompt":"clean the shoe", "narration":"대사",
                    "cutaways":[{"visual":"image", "image_prompt":"cloth"}]}
        initial, repair = [pipeline.guided_scene(original, "Dark hallway. Captions yellow.", flag)
                           for flag in [False, True]]
        self.assertNotEqual(initial["image_prompt"],repair["image_prompt"])
        self.assertNotEqual(visual_cuts._cut_key(initial["cutaways"][0]),
                            visual_cuts._cut_key(repair["cutaways"][0]))
        self.assertEqual(original["cutaways"][0]["image_prompt"], "cloth")
        prompt = visual_cuts._insert(repair,0,False)["image_prompt"]
        self.assertIn("Dark hallway", prompt)
        self.assertNotIn("대사", prompt)
        self.assertNotIn("Captions", prompt)
        ko = pipeline.guided_scene(original, "어두운 복도. 자막은 흰색으로 표시.", True)
        self.assertNotIn("자막", ko["image_prompt"])
        self.assertIn("어두운 복도", ko["image_prompt"])
