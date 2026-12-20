"""Narration, shot continuity and soundtrack policy across production retries."""
import base64
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import music
import narrators
import pipeline
from spec import Plan
import store
import visual_cuts
import voice_catalog
from test_narration_fit import recording


class ProductionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.plan = Plan(title="산책",design_brief="담백한 기록",scenes=[
            {"title":"구름","narration":"구름을 봐요."},
            {"title":"바람","narration":"바람이 불어요."},
            {"title":"공원","narration":"함께 걸어요."}]).model_dump()
        self.plan["voice"]["reference_revision"] = 1
        self.project = store.Project(session_id="fixture",title="산책",duration_seconds=15,plan=self.plan)

    def test_model_change_invalidates_only_synthesis_cache(self):
        voice = self.plan["voice"]
        text = self.plan["scenes"][0]["narration"]
        with patch.object(pipeline.fish_runtime, "MODEL", "drama-3-int4-koen160"):
            old_key = pipeline.speech_key(text, voice, "fixture")
        self.assertNotEqual(old_key, pipeline.speech_key(text, voice, "fixture"))
        with self.assertRaisesRegex(ValueError, "drama-rs-q4"):
            pipeline.make_speech(self.project, self.plan, self.folder, None, {},
                                 lambda *_: {"model":"drama-3-int4-koen160"}, lambda *_:None)
        self.assertFalse((self.folder/"speech.json").exists())

    def test_default_flash_even_if_planner_omits_music_and_opt_out_skips_bridge(self):
        self.assertTrue(self.project.bgm)
        plan = pipeline.plan_project(self.project,self.folder,{},[],None)
        self.assertEqual((plan["music"]["kind"],plan["music"]["model"]),("generated","ace-music-v1-flash"))
        self.assertIn("산책",plan["music"]["prompt"])
        music.apply_preference(self.project.model_copy(update={"bgm":False}),plan,{})
        self.assertEqual("none",music.prepare(self.project,plan,self.folder,None,15,None)["kind"])

    def test_voice_only_preserves_original_mute_and_score(self):
        for prior in ({"kind":"none"},{"kind":"generated","prompt":"quiet piano","model":"ace-music-v1-flash"}):
            plan = copy.deepcopy(self.plan)
            music.apply_preference(self.project.model_copy(update={"voice_only":True}),plan,{"music":prior})
            self.assertEqual(prior,plan["music"])

    def test_scope_of_revision_music(self):
        with patch.object(store,"ROOT",self.folder):
            store.initialize()
            job=store.create(self.project)
            parent=self.folder/job["id"]
            parent.mkdir()
            pipeline.save(parent/"storyboard.json",self.plan)
            revision=store.Project(session_id="fixture",title="next",source_job_id=job["id"])
            self.assertFalse(store.create(revision)["project"]["bgm"])
            self.assertTrue(store.create(revision.model_copy(update={"bgm":True}))["project"]["bgm"])

    def test_reference_anchor_catches_even_a_majority_wrong_voice(self):
        timeline=[{"voice_start":0,"voice_duration":5},{"voice_start":6,"voice_duration":1}]
        segments=[{"speaker":5,"start":0,"end":2},{"speaker":2,"start":2.4,"end":7.4},
                  {"speaker":5,"start":8.4,"end":9.4}]
        report=narrators.assess(segments,{"sohee":(0,2)},timeline,["sohee","sohee"])
        self.assertEqual([0],report["rejected"])
        self.assertFalse(report["passed"])
        with self.assertRaisesRegex(ValueError,"판별"):
            narrators.assess([],{"sohee":(0,2)},timeline,["sohee","sohee"])

    def test_different_reference_for_each_explicit_speaker(self):
        project=self.project.model_copy(update={"narrators":["sohee","uncle_fu"]})
        assigned=narrators.voices_for(project,self.plan["scenes"],self.plan["voice"])
        self.assertEqual(["sohee","uncle_fu","sohee"],[v["preset"] for v in assigned])
        assignments=[]
        def fake(operation,req):
            self.assertEqual(operation,"speech")
            assignments.extend(req["voice"]["presets"])
            items=[dict(recording(text,4.6),voice_preset=voice,reference_sha256=voice_catalog.get_voice(voice)["reference_sha256"])
                   for voice,text in zip(assignments,req["texts"],strict=True)]
            return {"model":"drama-rs-q4","items":items,"voice_preset":None,"reference_sha256":None}
        result=pipeline.make_speech(project,self.plan,self.folder,None,{},fake,lambda *_:None)
        self.assertEqual(assignments,[v["voice_preset"] for v in result["items"]])
        self.assertEqual(result["items"][1]["fingerprint"],pipeline.speech_key("바람이 불어요.",assigned[1],"fixture"))
        times=[{"voice_start":0,"voice_duration":2},{"voice_start":3,"voice_duration":2}]
        segments=[{"speaker":1,"start":0,"end":2},{"speaker":2,"start":2.4,"end":4.4},
                  {"speaker":1,"start":4.8,"end":6.8},{"speaker":2,"start":7.8,"end":9.8}]
        self.assertTrue(narrators.assess(segments,{"sohee":(0,2),"uncle_fu":(2.4,4.4)},times,assignments[:2])["passed"])

    def test_mismatch_retries_only_bad_scene_including_cached_parent(self):
        pipeline.save(self.folder/"storyboard.json",self.plan)
        ref=voice_catalog.get_voice("sohee")
        calls=[]
        def fake(operation,req):
            if operation=="speech":
                calls.append(req["texts"])
                return {"model":"drama-rs-q4","items":[recording(text,4.6) for text in req["texts"]],"voice_preset":"sohee","reference_sha256":ref["reference_sha256"]}
            if operation=="transcribe":
                return {"passed":True}
            raise AssertionError(operation)
        parent=self.folder/"old"
        parent.mkdir()
        pipeline.make_speech(self.project,self.plan,parent,None,{},fake,lambda *_:None)
        calls.clear()
        with patch.object(narrators,"verify",side_effect=[{"passed":False,"rejected":[1]},{"passed":True,"rejected":[]}]):
            pipeline.checked_narration(self.project,self.plan,self.folder,parent,self.plan,fake,lambda *_:None)
        self.assertEqual([["바람이 불어요."]],calls)

    def test_repeated_ending_retries_only_affected_scene_with_fresh_seed(self):
        pipeline.save(self.folder/"storyboard.json",self.plan)
        ref = voice_catalog.get_voice("sohee")
        batches = []
        def fake(operation, req):
            if operation == "speech":
                batches.append((len(req["texts"]),req["speech_seed"]))
                return {"model":"drama-rs-q4", "items":[recording(t,4.6) for t in req["texts"]],
                        "voice_preset":"sohee","reference_sha256":ref["reference_sha256"]}
            self.assertEqual(operation, "transcribe")
            heard = req["expected"]
            if len(batches) == 1 and "바람" in heard:
                heard += " 불어요."
            return {"passed":True, "transcript":heard}
        with patch.object(narrators, "verify", return_value={"passed":True}):
            pipeline.checked_narration(self.project,self.plan,self.folder,None,{},fake,lambda *_:None)
        self.assertEqual(batches, [(3,42),(1,100042)])

    def test_repeated_voice_drift_never_published(self):
        pipeline.save(self.folder/"storyboard.json",self.plan)
        ref=voice_catalog.get_voice("sohee")
        calls=[]
        def fake(operation,req):
            self.assertEqual("speech",operation)
            calls.append(len(req["texts"]))
            return {"model":"drama-rs-q4","items":[recording(t,4.6) for t in req["texts"]],"voice_preset":"sohee","reference_sha256":ref["reference_sha256"]}
        with patch.object(narrators,"verify",return_value={"passed":False,"rejected":[1]}):
            with self.assertRaisesRegex(ValueError,"2번 장면"):
                pipeline.checked_narration(self.project,self.plan,self.folder,None,{},fake,lambda *_:None)
        self.assertEqual([3,1,1],calls)
        self.assertFalse((self.folder/"final.mp4").exists())

    def test_legacy_loop_source_is_replaced_by_original_and_fresh_insert(self):
        root=self.folder/"parent"
        root.mkdir()
        subprocess.run(["ffmpeg","-v","error","-cpucount","2","-f","lavfi","-i","color=red:size=96x54:rate=24",
                        "-frames:v","24","-threads","1",str(root/"asset-0.mp4")],check=True)
        pipeline.save(root/"asset-0.json",{"asset":"asset-0.mp4","kind":"video","loop_asset":"loop-0.mp4"})
        pipeline.save(root/"timing.json",{"scenes":[{"kind":"video","asset":"loop-0.mp4","repeated_clip":True}]})
        Image.new("RGB",(64,64),"blue").save(root/"blue.png")
        scene={"title":"산책","narration":"바람이 불어요","visual":"video","image_prompt":"park","reuse_scene":0,"duration":3}
        requests=[]
        def fake(operation,payload):
            self.assertEqual(operation,"asset")
            requests.append(payload["scene"])
            return {"kind":"image","data":base64.b64encode((root/"blue.png").read_bytes()).decode()}
        def edit():
            return pipeline.make_visuals(self.project,self.plan,[dict(scene)],self.folder,root,[],fake,lambda *_:None)[0]
        first=edit()
        self.assertEqual(1,len(requests))
        self.assertIn("park",requests[0]["image_prompt"])
        self.assertEqual([24,48],[x["frames"] for x in first["cuts"]])
        self.assertEqual(72,visual_cuts._video_frames(self.folder/first["asset"]))
        self.assertNotIn("repeated_clip",first)
        self.assertEqual(first,edit())
        self.assertEqual(1,len(requests))
        raw=subprocess.check_output(["ffmpeg","-v","error","-cpucount","2","-i",str(self.folder/first["asset"]),
                                     "-vf","scale=1:1,format=rgb24","-f","rawvideo","-"])
        self.assertGreater(raw[23*3],200)
        self.assertGreater(raw[24*3+2],200)
        self.assertGreater(raw[-1],200)

    def test_no_extra_generation_over_one_rounding_frame(self):
        shots=[{"kind":"video","available":124}]*2
        self.assertEqual([136,137],visual_cuts.allocate(273,shots))
        self.assertEqual([124,124,60],visual_cuts.allocate(308,shots+[{"kind":"image","available":120}]))

    def test_browser_reads_the_middle_of_every_distinct_shot(self):
        source=self.folder/"shots.mp4"
        subprocess.run(["ffmpeg","-v","error","-cpucount","2","-f","lavfi","-i","color=red:size=160x200:rate=24:d=1",
                        "-f","lavfi","-i","color=blue:size=160x200:rate=24:d=1","-filter_complex","concat=n=2:v=1:a=0",
                        "-threads","1",str(source)],check=True)
        from spec import Captions, Headline
        spec={"width":720,"height":1280,"title":"시험","duration":2,"headline_rules":Headline(mode="none").model_dump(),
              "caption_rules":Captions().model_dump(),"captions":[],"assets":[],
              "scenes":[{"start":0,"duration":2,"title":"변화","kind":"video","asset":source.name,
                         "voice_start":0,"voice_duration":0,"segments":[],
                         "cuts":[{"start_frame":0,"frames":24},{"start_frame":24,"frames":24}]}]}
        artwork={"css":".visual{position:absolute;top:0;left:0;width:720px;height:1280px;object-fit:cover}"}
        _,audit=pipeline.audit_artwork(self.folder,spec,artwork)
        self.assertTrue(audit["passed"],audit["issues"])
        self.assertEqual([.5,1.5],[p["time"] for p in audit["previews"]])
        pixels=[]
        for preview in audit["previews"]:
            with Image.open(self.folder/preview["file"]) as image:
                pixels.append(image.convert("RGB").getpixel((200,500)))
        self.assertGreater(pixels[0][0],220)
        self.assertGreater(pixels[1][2],220)


    def test_planner_cannot_substitute_synth_or_another_model_for_default_score(self):
        project=self.project.model_copy(update={"plan":None,"brief":"산책 쇼츠 영상 만들어"})
        for kind in ["synth_keys","synth_pad","generated"]:
            self.plan["music"].update(kind=kind,model="other",prompt="Quiet background")
            music.apply_preference(project,self.plan,{})
            self.assertEqual(("generated","ace-music-v1-flash"),(self.plan["music"]["kind"],self.plan["music"]["model"]))
        project.brief="다른 음악 모델을 써 줘"
        music.apply_preference(project,self.plan,{})
        self.assertEqual("ace-music-v1-flash",self.plan["music"]["model"])

    def test_still_or_video_inserts_follow_the_brief(self):
        for text in ["영상 만들어", "쇼츠 영상 또는 이미지", "영상만들어줘", "사진과 영상 만들기"]:
            self.assertFalse(visual_cuts._video_only(text))
        for text in ["영상만 써줘","영상으로만 구성해","사진 없이 제작","video-only shots"]:
            self.assertTrue(visual_cuts._video_only(text))


    def test_merged_references_still_check_each_role_and_map_original_scene_numbers(self):
        timeline=[{"voice_start":0,"voice_duration":1},{"voice_start":1,"voice_duration":1},
                  {"voice_start":2,"voice_duration":1}]
        anchors={"sohee":(0,1),"vivian":(1.4,2.4)}
        with self.assertRaises(narrators.AmbiguousReferences):
            narrators.assess([{"speaker":1,"start":0,"end":6}],anchors,timeline,["sohee","vivian","sohee"])
        pcm=bytearray(6*32000)
        def check(sample):
            return [{"speaker":1,"start":0,"end":2.4},{"speaker":2,"start":2.8,"end":3.8}]
        report=narrators._separate_roles(pcm,anchors,timeline,["sohee","vivian","sohee"],check)
        self.assertFalse(report["distinct_speakers_confirmed"])
        self.assertEqual([2],report["rejected"])
        self.assertEqual([0,1,2],[item["scene"] for item in report["checks"]])
