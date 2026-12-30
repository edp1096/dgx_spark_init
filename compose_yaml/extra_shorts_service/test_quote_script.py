"""Provenance stays in the worker record and chat, never in the film."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import authoring
import pipeline
import quote_script
import store
from spec import Plan


class QuoteScriptTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.q = {"speaker":"한가람","text":"비가 그치니 길이 다시 보인다.","url":"https://example.org/primary?id=7",
                  "title":"오직 대화에만 나오는 원전 제목","sha256":"f"*64}
        self.project = store.Project(session_id="test",title="한가람의 말",duration_seconds=15,brief="한가람 어록 쇼츠",
                                     verified_quotes=[self.q])
        self.raw = Plan(title="마음에 남는 말",design_brief="잔잔한 자연",headline={"text":"비가 그치면"},
                        scenes=[{"title":"산책","visual":"typography","narration":"오늘은 한가람의 말입니다. {{Q1}}"},
                                {"title":"길","visual":"typography","narration":"우리도 잠시 멈춰 주변을 돌아볼까요? 조금만 기다리면 새로운 길이 보일지도 모릅니다."}],
                        sources=[{"url":"https://untrusted.invalid"}]).model_dump()

    def plan(self):
        result=copy.deepcopy(self.raw)
        quote_script.resolve(self.project,result)
        return result

    def test_translation_separates_original_from_spoken_text(self):
        q = {**self.q, "original": "After the rain the path is visible again."}
        project = store.Project(session_id="test", title="번역", verified_quotes=[q])
        self.assertEqual(quote_script.source_records(project), [q])
        script = quote_script.script_quotes(project)
        self.assertEqual(script[0]["text"], q["text"])
        self.assertNotIn(q["original"], str(script))

    def test_model_only_receives_text_and_speaker(self):
        metadata=quote_script.source_records(self.project)
        self.assertEqual([self.q],metadata)
        def bridge(op,req):
            self.assertEqual("author",op)
            self.assertEqual("plan",req["phase"])
            body=json.dumps(req["data"],ensure_ascii=False)
            for key in ["url","title","sha256"]:
                self.assertNotIn(self.q[key],body)
            self.assertEqual(req["data"]["locked_quotes"],[{"marker":"{{Q1}}","speaker":"한가람","text":self.q["text"]}])
            self.assertEqual([],req["data"]["source_plan"]["sources"])
            return copy.deepcopy(self.raw)
        result=pipeline.plan_project(self.project,self.folder,{"sources":[self.q]},[],bridge)
        self.assertEqual([],result["sources"])
        self.assertIn(self.q["text"],result["scenes"][0]["narration"])
        for key in ["url","title","sha256"]:
            self.assertNotIn(self.q[key],(self.folder/"storyboard.json").read_text())

    def test_script_and_caption_protection(self):
        plan=self.plan()
        timeline=[]
        for i,s in enumerate(plan["scenes"]):
            timeline.append({**s,"kind":"typography","asset":"","start":7.5*i,"duration":7.5,
                             "voice_start":7.5*i,"voice_duration":7,"segments":[{"text":s["narration"],"start":0,"end":7}]})
        spec=authoring.specification(plan,timeline,15,[])
        quote_script.check_captions(self.project,spec)
        spec["captions"][0]["text"]="다른 내용"
        with self.assertRaisesRegex(ValueError,"자막"):
            quote_script.check_captions(self.project,spec)
        for value in ["출처 이곳","문헌 https://example.org/primary", "참고 문헌", "[1]", "www.example.org", self.q["title"]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                quote_script.check_display(self.project,[{"title":value}])
        for key,value in [("overlays_html","<div>출&#52376; 링크</div>"),("css","b:after{content:'출처'}"),
                          ("javascript","tl.set('#id',{text:'https://example.org'})")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                quote_script.check_artwork(self.project,{key:value})

    def test_rewriting_may_only_change_commentary(self):
        plan=self.plan()
        masked=quote_script.mask(self.project,plan["scenes"])
        self.assertNotIn(self.q["text"],str(masked))
        ok=quote_script.rewrite(self.project,plan,["다시 들려 드릴게요. {{Q1}}","창문 너머를 바라봐요."])
        self.assertEqual(ok[0],"다시 들려 드릴게요. "+self.q["text"])
        for lines in [["문장이 바뀌었다.","끝."],["한가람이 말합니다.","{{Q1}}"],["{{Q1}} {{Q1}}","끝."],
                      ["{{Q1}}","출처는 이 신문입니다."],["{{Q1}}","“지어낸 명언입니다.”"]]:
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                quote_script.rewrite(self.project,plan,lines)

    def test_series_duration_rewrite_restores_locked_marker_before_display_checks(self):
        project = self.project.model_copy(update={"series_review":True})
        plan=self.plan()
        lines=["다시 듣습니다. {{Q1}}","창문 너머를 바라봐요."]
        self.assertEqual(quote_script.rewrite(project,plan,lines)[0],"다시 듣습니다. "+self.q["text"])
        for bad in [["{{Q2}}",lines[1]],["","{{Q1}}"],["{{Q1}} {{Q1}}",lines[1]],
                    [lines[0],"출처: 따뜻한 하루"],[lines[0],"https://www.onday.or.kr/?p=29994"]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                quote_script.rewrite(project,plan,bad)

    def test_incomplete_or_modified_quotes_rejected_on_resume(self):
        for value in ["비가 그치면 길이 다시 보인다.","{{Q1}} 와 {{Q1}}","{{Q2}}","{{Q1}} 출처: 누군가"]:
            raw=copy.deepcopy(self.raw)
            raw["scenes"][0]["narration"]=value
            with self.subTest(value=value), self.assertRaises(ValueError):
                quote_script.resolve(self.project,raw)
        pipeline.save(self.folder/"storyboard.json",self.raw)
        with self.assertRaises(ValueError):
            pipeline.plan_project(self.project,self.folder,{},[],None)

    def test_early_expansion_retries_modified_marker_and_does_not_trim_quote(self):
        project=self.project.model_copy(update={"duration_seconds":60})
        plan=self.plan()
        plan["voice"]["instructions"]="차분하고 또렷하게"
        attempts=[]
        def bridge(op,req):
            self.assertEqual(req["phase"],"rewrite")
            self.assertNotIn(self.q["url"],str(req))
            attempts.append(req)
            if len(attempts)==1:
                return {"narrations":["의미를 바꿉니다.","그냥 말합니다."]}
            return {"narrations":["한가람의 말입니다. {{Q1}} "+"함께 주변을 돌아보세요. "*12,
                                  "누구에게나 생각할 시간이 필요합니다. "*7]}
        changed=pipeline.expand_quote_commentary(project,plan,self.folder,bridge,350)
        self.assertEqual(len(attempts),2)
        self.assertIn(self.q["text"],changed["scenes"][0]["narration"])
        self.assertTrue(all(len(s["narration"])<=160 for s in changed["scenes"]))
        with self.assertRaises(ValueError):
            quote_script.rewrite(project,plan,["첫 문장입니다. "*22+"{{Q1}}","그대로 끝."])

    def test_db_revision_voice_and_chat_record_keep_provenance(self):
        import api
        import voice_tools
        with patch.object(store,"ROOT",self.folder):
            store.initialize()
            old=store.create(self.project)
            folder=self.folder/old["id"];folder.mkdir()
            pipeline.save(folder/"storyboard.json",self.plan())
            store.update(old["id"],"completed","완료",100)
            revisions=[api.project_tool(api.ProjectRequest(session_id="test",action="revise",job_id=old["id"],brief="자막만 바꿔")),
                       voice_tools.execute("test","apply","ryan",old["id"])]
            for job in revisions:
                self.assertEqual(job["verified_quotes"],[self.q])
            self.assertEqual(revisions[1]["project"]["plan"]["sources"],[])

    def test_no_changes_to_ordinary_projects(self):
        project=store.Project(session_id="test",title="일상",plan=self.raw)
        plan=copy.deepcopy(self.raw)
        quote_script.resolve(project,plan)
        self.assertEqual(self.raw,plan)
        self.assertEqual(quote_script.source_records(project),[])

class SeriesSourceTests(unittest.TestCase):
    def test_series_provenance(self):
        p=store.Project(session_id="test", title="노부부의 특별한 놀이", series_review=True)
        source="따뜻한 하루 · 2023-02-11 · 61쪽 https://www.onday.or.kr/?p=29994"
        good="오늘도 따뜻한 하루 보내세요."
        plan={"title":p.title,"scenes":[{"narration":good}],"sources":[{"url":source}]}
        quote_script.resolve(p,plan)
        self.assertEqual(plan["sources"],[])
        for value in (source, "출처: 따뜻한 하루", "따뜻한 하루 · 2023-02-11 · 61쪽",
                      "www.onday.or.kr/?p=29994", "따뜻한 하루", "원전 미확인"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    quote_script.resolve(p,{**plan,"scenes":[{"narration":value}]})
                with self.assertRaises(ValueError):
                    quote_script.rewrite(p,plan,[value])
                with self.assertRaises(ValueError):
                    quote_script.check_captions(p,{"scenes":[],"caption_rules":{"enabled":True},"captions":[{"text":value}]})
                with self.assertRaises(ValueError):
                    quote_script.check_artwork(p,{"overlays_html":"<div>"+value+"</div>"})
                with self.assertRaises(ValueError):
                    pipeline.make_speech(p,{**plan,"scenes":[{"narration":value}]},None,None,None,None,None)
        quote_script.check_artwork(p,{"overlays_html":'<svg xmlns="http://www.w3.org/2000/svg"></svg>'})
