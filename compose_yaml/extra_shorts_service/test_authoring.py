import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import authoring
from spec import Captions, Headline


class HeadlineRepairTests(unittest.TestCase):
    def test_repair_undersized_headline_and_oversize_box_then_audit(self):
        from pipeline import audit_artwork
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            spec = {"width": 720, "height": 1280, "title": "제목", "duration": 4,
                    "headline_rules": Headline(text="세 가지 말").model_dump(),
                    "caption_rules": Captions().model_dump(), "assets": [],
                    "scenes": [{"start": 0, "duration": 4, "kind": "typography", "title": "설명",
                                "voice_duration": 0, "voice_start": 0, "segments": []}],
                    "captions": [{"id": "caption-0-0", "text": "본문 자막입니다", "start": 0, "duration": 4}]}
            original = {"css": "#project-title{position:absolute;left:79px;top:960px;width:562px;height:1200px;font-size:24px}"
                               ".caption{position:absolute;left:80px;bottom:240px;width:560px;font-size:42px}",
                        "javascript": "tl.fromTo('#project-title',{opacity:.8},{opacity:1,duration:.1},0);"}
            _, audit = audit_artwork(folder, spec, original)
            codes = {i["code"] for i in audit["issues"]}
            self.assertIn("headline_too_small", codes)
            self.assertIn("headline_outside_safe_area", codes)
            self.assertLessEqual(codes, {"headline_too_small", "headline_outside_safe_area",
                                         "headline_caption_overlap", "caption_outside_safe_area"})
            fixed = authoring.repair_text_position(spec, original, audit)
            self.assertIsNotNone(fixed)
            self.assertEqual(original["javascript"], fixed["javascript"])
            self.assertTrue(fixed["css"].startswith(original["css"]))
            _, rechecked = audit_artwork(folder, spec, fixed)
            self.assertTrue(rechecked["passed"], rechecked["issues"])
            self.assertIsNone(authoring.repair_text_position(spec, fixed, rechecked))
            audit["issues"].append({"code": "caption_hidden"})
            self.assertIsNone(authoring.repair_text_position(spec, original, audit))


class AssetNormalizationTests(unittest.TestCase):
    def test_local_font_stack_and_shorthand(self):
        result = authoring.validate_artwork({"css":
            '.caption{font-family:"Noto Sans KR",sans-serif}'
            '.title{font:700 64px/1.2 "Noto Serif KR",serif}'
            '.body{font-family:Papyrus,sans-serif}'})
        self.assertIn('font-family:"Noto Sans CJK KR",sans-serif', result["css"])
        self.assertIn('font:700 64px/1.2 "Noto Serif CJK KR",serif', result["css"])
        self.assertNotIn("Papyrus", result["css"])
        self.assertEqual(result, authoring.validate_artwork(result))

    def test_repeatable_particle_draws_leave_literal_text_unchanged(self):
        raw = {"css": ".caption{font-size:44px;color:white}",
               "javascript": "const note='Math.random()'; const x=Math.random()*4+Math . random ();"}
        result = authoring.validate_artwork(raw)
        self.assertEqual(result, authoring.validate_artwork(raw))
        self.assertEqual(result, authoring.validate_artwork(result))
        self.assertIn("note='Math.random()'", result["javascript"])
        self.assertEqual(result["javascript"].replace(" ", "").count("__shortsRandom("), 2)


class TypographyRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.spec = {"width":720, "height":1280, "title":"연결", "duration":4,
                     "headline_rules":Headline(mode="none").model_dump(),
                     "caption_rules":Captions().model_dump(), "assets":[],
                     "scenes":[{"start":0,"duration":4,"kind":"typography","title":"설명",
                                "voice_duration":0,"voice_start":0,"segments":[]}],
                     "captions":[{"id":"caption-0-0","text":"이어지는 마음","start":0,"duration":4}]}

    def test_declared_svg_must_contribute_pixels_and_plain_card_is_allowed(self):
        import pipeline
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            fallback = authoring.recovery_layout(self.spec)
            plain = dict(fallback, overlays_html="", javascript="")
            _, audit = pipeline.audit_artwork(folder,self.spec,plain)
            self.assertTrue(audit["passed"], audit["issues"])
            hidden = dict(fallback, css=fallback["css"]+"#ribbon-0{opacity:0!important}")
            _, audit = pipeline.audit_artwork(folder,self.spec,hidden)
            self.assertFalse(audit["passed"])
            self.assertEqual(audit["issues"][0]["code"], "typography_artwork_invisible")
            _, audit = pipeline.audit_artwork(folder,self.spec,fallback)
            self.assertTrue(audit["passed"],audit["issues"])
            self.assertGreaterEqual(audit["typography_pixels"][0]["changed_pixels"],24)

    def test_duplicate_design_goes_to_reviewed_fallback_only_for_auto(self):
        import pipeline, store
        from unittest.mock import patch
        project = store.Project(title="시험", session_id="test", duration_seconds=15)
        rejected = {"css":".caption{position:absolute;opacity:0}"}
        for mode, accepted in [("redesign",True), ("redesign",False), ("preserve",False)]:
            with self.subTest(mode=mode, accepted=accepted), tempfile.TemporaryDirectory() as directory:
                folder=Path(directory)
                inspected=[]
                def audit(folder,spec,artwork):
                    inspected.append(artwork)
                    good=artwork!=rejected
                    return {},{"passed":good,"issues":[] if good else [{"code":"caption_hidden"}],
                               "samples":[], "previews":[]}
                def call(bridge,project,phase,*args):
                    if phase=="design":return rejected
                    self.assertEqual(phase,"review")
                    return {"passed":accepted,"issues":[] if accepted else ["low contrast"]}
                def run():
                    return pipeline.design_project(project.model_copy(update={"design_mode":mode}),
                        {"design_brief":"차분한 구성"},[],4,[],folder,None,None,lambda *_:None)
                with patch.object(authoring,"specification",return_value={**self.spec,"caption_safe_pixels":{}}), \
                     patch.object(pipeline,"audit_artwork",audit), patch.object(pipeline,"call_author",call), \
                     patch.object(pipeline,"previews",return_value=[]),patch.object(pipeline,"design_media_sheet",return_value=[]):
                    if accepted:
                        self.assertEqual(run()[0]["author"],"layout_recovery")
                    else:
                        with self.assertRaisesRegex(ValueError,"템플릿 검사"):
                            run()
                self.assertEqual(inspected.count(rejected),1)
                self.assertEqual(len(inspected),1 if mode=="preserve" else 2)


class BrowserContractTests(unittest.TestCase):
    def test_opening_repair_uses_current_media_and_measured_text_once(self):
        from PIL import Image
        from pipeline import audit_artwork
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            spec = {"width":720, "height":1280, "title":"제목", "duration":4,
                    "headline_rules":Headline(text="도입 제목").model_dump(),
                    "caption_rules":Captions().model_dump(), "assets":[],
                    "scenes":[{"start":0,"duration":4,"kind":"image","asset":"source.png","title":"설명",
                               "voice_duration":0,"voice_start":0,"segments":[]}],
                    "captions":[{"id":"caption-0-0","text":"첫 번째 자막","start":0,"duration":4}]}
            original = {"css":"#project-title{position:absolute;left:60px;top:120px;width:520px;font-size:68px}"
                              ".caption{position:absolute;left:58px;top:850px;width:604px;font-size:44px}"
                              ".visual{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}"}
            Image.new("RGB", (640, 360), "navy").save(folder/"source.png")
            _, audit = audit_artwork(folder, spec, original)
            self.assertTrue(audit["passed"], audit["issues"])
            feedback = [{"code":"visual_review", "issues":["Opening headline has poor contrast."]}]
            fixed = authoring.repair_opening(spec, original, audit, feedback)
            self.assertIsNotNone(fixed)
            self.assertIsNone(authoring.repair_opening(spec, fixed, audit, feedback))
            self.assertIsNone(authoring.repair_opening(spec, original, audit, [{"code":"visual_review","issues":["Wrong scene"]}]))
            _, rechecked = audit_artwork(folder, spec, fixed)
            self.assertTrue(rechecked["passed"], rechecked["issues"])
            self.assertEqual(rechecked["samples"][0]["styles"][0]["id"], "caption-0-0")
            first = (folder/"opening-backdrop.jpg").read_bytes()
            Image.new("RGB", (640, 360), "gold").save(folder/"source.png")
            authoring.compile_composition(folder, spec, fixed)
            self.assertNotEqual(first, (folder/"opening-backdrop.jpg").read_bytes())

    def test_repair_only_measured_position_errors_and_audit_again(self):
        with tempfile.TemporaryDirectory() as directory:
            from pipeline import audit_artwork
            folder = Path(directory)
            spec = {"width":720, "height":1280, "title":"제목", "duration":4,
                    "headline_rules":Headline(text="세 가지 말").model_dump(),
                    "caption_rules":Captions().model_dump(), "assets":[],
                    "scenes":[{"start":0,"duration":4,"kind":"typography","title":"설명",
                               "voice_duration":0,"voice_start":0,"segments":[]}],
                    "captions":[{"id":"caption-0-0","text":"본문 자막입니다","start":0,"duration":4}]}
            original = {"css":"#project-title{position:absolute;left:79px;top:960px;width:562px;font-size:72px}"
                              ".caption{position:absolute;left:58px;bottom:240px;width:604px;font-size:42px}",
                        "javascript":"tl.fromTo('#project-title',{opacity:.8},{opacity:1,duration:.1},0);"}
            _, audit = audit_artwork(folder, spec, original)
            self.assertEqual({i["code"] for i in audit["issues"]},
                             {"headline_caption_overlap","headline_outside_safe_area","caption_outside_safe_area"})
            fixed = authoring.repair_text_position(spec, original, audit)
            self.assertEqual(original["javascript"], fixed["javascript"])
            self.assertTrue(fixed["css"].startswith(original["css"]))
            _, rechecked = audit_artwork(folder, spec, fixed)
            self.assertTrue(rechecked["passed"], rechecked["issues"])
            self.assertIsNone(authoring.repair_text_position(spec, fixed, rechecked))
            audit["issues"].append({"code":"caption_hidden"})
            self.assertIsNone(authoring.repair_text_position(spec, original, audit))

    def test_headline_size_overlap_and_display_interval_are_measured(self):
        from pipeline import review_frames
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            spec={'title':'편안한 60대','duration':6,'headline_rules':Headline(text='편안한\n60대').model_dump(),
                  'caption_rules':Captions().model_dump(),'scenes':[{'start':0,'duration':6,'kind':'typography','title':'설명','voice_duration':0,'voice_start':0,'segments':[]}],
                  'captions':[{'id':'caption-0-0','text':'차분한 설명','start':0,'duration':6}],'assets':[]}
            base='#project-title{position:absolute;left:72px;top:180px;width:540px;margin:0;font-size:80px;line-height:1.2;color:white}.caption{position:absolute;left:80px;top:740px;width:520px;color:white}.caption .line{font-size:44px;line-height:1.3}'
            for extra,code in [('',None),('#project-title{font-size:28px}','headline_too_small'),('#project-title{top:720px}','headline_caption_overlap')]:
                authoring.compile_composition(folder,spec,{'css':base+extra,'javascript':'','overlays_html':'','highlights':{}})
                subprocess.run(['node',str(Path(authoring.__file__).with_name('audit.mjs')),str(folder)],stdout=subprocess.DEVNULL,check=False)
                result=json.loads((folder/'audit.json').read_text())
                if code:self.assertIn(code,{x['code'] for x in result['issues']})
                else:
                    self.assertTrue(result['passed'],result['issues'])
                    self.assertTrue(any(p['time']<1 for p in result['previews']))
                    self.assertEqual([frame['time'] for frame in review_frames(result)], [2.1, 3])
                    self.assertTrue(all(not s['headline'] for s in result['samples'] if s['time']>=3.5))

    def test_opening_title_exit_fade_is_not_a_hidden_headline(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            spec={'title':'같은 말','duration':15,'headline_rules':Headline(text='같은 말').model_dump(),
                  'caption_rules':Captions().model_dump(),'scenes':[{'start':0,'duration':6.958,'kind':'typography','title':'설명','voice_duration':0,'voice_start':0,'segments':[]},{'start':6.958,'duration':8.042,'kind':'typography','title':'설명','voice_duration':0,'voice_start':6.958,'segments':[]}],
                  'captions':[{'id':'caption-0-0','text':'차분한 설명','start':0,'duration':15}],'assets':[]}
            css='#project-title{position:absolute;left:72px;top:180px;width:540px;margin:0;font-size:80px;line-height:1.2;color:black}.headline-line{color:white}.caption{position:absolute;left:80px;top:740px;width:520px;color:white}.caption .line{font-size:44px;line-height:1.3}'
            for javascript,passed in [("tl.to('#project-title',{opacity:0,duration:.5},3);",True),("tl.to('#project-title',{opacity:0,duration:.2},1);",False),("tl.set('#project-title',{opacity:0},0);",False)]:
                authoring.compile_composition(folder,spec,{'css':css,'javascript':javascript,'overlays_html':'','highlights':{}})
                subprocess.run(['node',str(Path(authoring.__file__).with_name('audit.mjs')),str(folder)],stdout=subprocess.DEVNULL,check=False)
                audit=json.loads((folder/'audit.json').read_text())
                self.assertEqual(audit['passed'],passed,audit['issues'])
                if passed:self.assertTrue(all(x['headline']['color']=='rgb(255, 255, 255)' for x in audit['samples'] if x.get('headline')))
                self.assertTrue(any(abs(s['time']-3.479)<.001 for s in audit['samples']))
                if not passed:self.assertIn('headline_hidden',{x['code'] for x in audit['issues']})

    def test_actual_browser_accepts_layout_and_rejects_hidden_caption_and_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'accent.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"><circle cx="50" cy="50" r="30" fill="red"/></svg>')
            spec = {'title':'검사', 'duration':2, 'caption_rules':Captions().model_dump(),
                    'scenes':[{'start':0,'duration':2,'kind':'typography','title':'검사','voice_duration':0,'voice_start':0,'segments':[]}],
                    'captions':[{'id':'caption-0-0','text':'읽을 수 있는 자막','start':0,'duration':2}],
                    'assets':[{'id':'test','kind':'svg','path':'accent.svg','scene_asset':False}]}
            artwork = {'css':'.visual{position:absolute;inset:0;background:#123}.caption{position:absolute;left:80px;top:600px;width:560px;font-size:16px;color:white}.caption .line{font-size:44px;line-height:1.3}.caption:before{content:"";position:absolute;inset:-20px;background:#000;z-index:-1}.decoration{position:absolute;left:100px;top:100px;width:100px;height:100px}.scene-title,.project-title{display:none}', 'javascript':''}
            for bad in (False, True):
                data = dict(artwork)
                if bad: data['css'] += '.caption,.decoration{display:none}'
                authoring.compile_composition(folder,spec,data)
                if not bad:
                    lint=subprocess.run(["hyperframes","lint",str(folder)],capture_output=True,text=True)
                    self.assertEqual(lint.returncode,0,lint.stdout+lint.stderr)
                subprocess.run(['node',str(Path(authoring.__file__).with_name('audit.mjs')),str(folder)],check=False,stdout=subprocess.DEVNULL)
                report=json.loads((folder/'audit.json').read_text())
                self.assertEqual(report['passed'],not bad,report['issues'])
                if bad:
                    codes={issue['code'] for issue in report['issues']}
                    self.assertIn('caption_hidden',codes)
                    self.assertIn('decoration_not_visible',codes)

    def test_lottie_reference_on_photo_is_a_decoration_not_the_photo(self):
        from pipeline import select_assets
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            (folder/"selected-assets.json").write_text(json.dumps([{"id":"heart","kind":"lottie","scene_asset":True}]))
            plan={"scenes":[{"visual":"image","asset_id":"heart"}]}
            records=select_assets(None,plan,folder,None)
            self.assertFalse(records[0]["scene_asset"])
            plan["scenes"][0]["visual"]="lottie"
            self.assertTrue(select_assets(None,plan,folder,None)[0]["scene_asset"])

    def test_template_rejects_network_and_caption_highlight_fabrication(self):
        with self.assertRaises(ValueError):
            authoring.validate_artwork({'css':'.caption{font-size:44px;color:white}', 'javascript':'fetch("https://example.com")'})
        with self.assertRaises(ValueError):
            authoring._caption_html({'id':'c','text':'실제 문장'}, {'c':'없는 단어'})


if __name__ == '__main__': unittest.main()
