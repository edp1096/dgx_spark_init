import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pipeline
from spec import Plan
from store import Project
from test_gap import gapped_recording
from test_narration_fit import REFERENCE


class BudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = Project(session_id="test", title="시험", duration_seconds=15)
        self.plan = Plan(title="시험", design_brief="테스트", voice={"preset":"sohee","speed":1.0},
                         captions={"max_chars_per_line":11,"max_lines":1},
                         scenes=[{"title":str(i),"narration":c*55,"visual":"typography"}
                                 for i,c in enumerate("가나다")]).model_dump()

    def test_preflight_before_synthesis_keeps_scenes(self):
        bridge=Mock(side_effect=[{"narrations":[c*40 for c in "가나다"]},
                                 {"narrations":[c*25 for c in "가나다"]}])
        plan=pipeline.preflight_script(self.project,self.plan,self.root,bridge,Mock())
        self.assertEqual([len(s["narration"]) for s in plan["scenes"]],[25]*3)
        self.assertEqual([c.args[0] for c in bridge.call_args_list],["author","author"])
        self.assertEqual(pipeline.read(self.root/"storyboard.json"),plan)
        self.assertEqual(self.plan["scenes"][0]["narration"],"가"*55)

    def test_verbatim_and_user_scripts_are_untouched(self):
        bridge=Mock()
        for project,plan in [(self.project,{**self.plan,"verbatim_narration":True}),
                             (self.project.model_copy(update={"plan":self.plan}),self.plan)]:
            self.assertIs(pipeline.preflight_script(project,plan,self.root,bridge,Mock()),plan)
        bridge.assert_not_called()

    def test_multiple_gaps_one_batch(self):
        calls=[]
        texts=[s["narration"] for s in self.plan["scenes"]]
        def bridge(op,data):
            self.assertEqual(op,"speech")
            calls.append(data["texts"])
            return {"model":"drama-rs-q4","voice_preset":"sohee","reference_sha256":REFERENCE["reference_sha256"],
                    "items":[gapped_recording(t,4.55,2.1 if len(calls)==1 and t!=texts[1] else 0)
                             for t in data["texts"]]}
        with patch.object(pipeline.voice_catalog,"get_voice",return_value=REFERENCE):
            pipeline.make_speech(self.project,self.plan,self.root,None,{},bridge,Mock())
        self.assertEqual(calls,[texts,[texts[0],texts[2]]])
