"""Quality checks for readable Korean captions and 1080x1920 delivery.

These tests use no browser, FFmpeg or full video render; external processes are
stubbed so only the template output, commands and delivery bookkeeping are checked.
"""
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import authoring
import composition
import render
import store
from spec import Captions, Headline


def minimal_spec(headline="none"):
    return {
        "width": 720, "height": 1280, "title": "고요한 아침", "duration": 4, "assets": [],
        "headline_rules": Headline(mode=headline, text="고요한\n아침").model_dump(),
        "caption_rules": Captions().model_dump(),
        "scenes": [{"start": 0, "duration": 4, "kind": "image", "asset": "source.png", "title": "설명",
                    "voice_duration": 0, "voice_start": 0, "segments": []}],
        "captions": [{"id": "caption-0-0", "text": "아침 햇살이\n창문을 채웁니다", "start": 0, "duration": 4,
                      "emphasis": "햇살"}],
    }


def _noop():
    return nullcontext()


def compiled(folder, spec, artwork):
    """Compile without copying GSAP/Lottie or running the Node normalizer."""
    with patch.object(authoring.shutil, "copyfile"), \
         patch.object(authoring, "normalize_artwork", side_effect=lambda value: value):
        return authoring.compile_composition(folder, spec, artwork)


class CaptionQualityTests(unittest.TestCase):
    def test_working_canvas_and_delivery_constants_stay_separate(self):
        self.assertEqual((720, 1280), authoring.CANVAS)
        self.assertEqual(authoring.CANVAS, (720,1280))
        self.assertEqual((1080, 1920), authoring.DELIVERY_CANVAS)
        self.assertEqual((720, 1280), composition.CANVAS)
        self.assertEqual((1080, 1920), composition.DELIVERY_CANVAS)

    def test_specification_keeps_720x1280_canvas_and_safe_pixel_math(self):
        plan = {"title": "제목", "design_brief": "설명", "version": 3, "captions": Captions().model_dump(),
                "headline": Headline(mode="none").model_dump()}
        timeline = [{"title": "장면", "kind": "typography", "start": 0, "duration": 4, "voice_start": 0,
                     "voice_duration": 0, "segments": []}]
        spec = authoring.specification(plan, timeline, 4, [])
        self.assertEqual((720, 1280), (spec["width"], spec["height"]))
        self.assertAlmostEqual(720 * .08, spec["caption_safe_pixels"]["left"])
        self.assertAlmostEqual(1280 * .78, spec["caption_safe_pixels"]["bottom"])

    def test_compile_appends_readability_layer_after_author_css_without_mutating_artwork(self):
        spec = minimal_spec()
        artwork = {"css": "#shorts{background:#123}.visual{position:absolute;inset:0;width:720px;height:1280px;object-fit:cover}"
                          ".caption{position:absolute;left:58px;bottom:240px;width:604px;font-size:44px;color:#333}"
                          ".caption em{color:#00f}",
                   "javascript": "", "overlays_html": "", "highlights": {}}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            compiled(folder, spec, artwork)
            document = (folder / "index.html").read_text()
            stored = json.loads((folder / "artwork.json").read_text())
        self.assertNotIn(authoring.CAPTION_READABILITY_MARKER, artwork["css"])
        self.assertNotIn(authoring.CAPTION_READABILITY_MARKER, stored["css"])
        self.assertEqual(artwork["css"], stored["css"])
        self.assertEqual(artwork["highlights"], stored["highlights"])
        self.assertIn(authoring.CAPTION_READABILITY_MARKER, document)
        self.assertLess(document.index("color:#333"), document.index(authoring.CAPTION_READABILITY_MARKER))
        self.assertIn('data-width="720" data-height="1280"', document)
        for rule in ("color:#fff!important", "word-break:keep-all", "text-shadow:",
                     ".caption::before", "linear-gradient", "-webkit-text-stroke", "#ffe08a"):
            self.assertIn(rule, document.split(authoring.CAPTION_READABILITY_MARKER, 1)[1])

    def test_recovery_layout_has_high_contrast_captions_and_is_not_double_layered(self):
        spec = minimal_spec(headline="opening")
        layout = authoring.recovery_layout(spec)
        css = layout["css"]
        self.assertIn(authoring.CAPTION_READABILITY_MARKER, css)
        for rule in ("color:#fff", "background:rgba(5,12,27,.9)", "text-shadow:", "-webkit-text-stroke:",
                     "word-break:keep-all", "letter-spacing:-.02em"):
            self.assertIn(rule, css)
        self.assertIn(".caption em{color:#ffe08a", css)
        self.assertIn("#project-title{", css)
        self.assertIn("text-shadow:", css.split("#project-title{", 1)[1])
        self.assertTrue(layout["limitations"])
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            compiled(folder, spec, layout)
            document = (folder / "index.html").read_text()
        self.assertEqual(1, document.count(authoring.CAPTION_READABILITY_MARKER))

    def test_recovery_layout_text_boxes_stay_inside_safe_area(self):
        spec = minimal_spec(headline="opening")
        spec["caption_rules"] = Captions(safe_x=.1, safe_top=.18, safe_bottom=.8, min_font_px=44).model_dump()
        spec["headline_rules"] = Headline(mode="opening", text="고요한\n아침", safe_left=.1, safe_right=.85,
                                          safe_top=.1, safe_bottom=.8, min_font_px=72).model_dump()
        css = authoring.recovery_layout(spec)["css"]
        left = 72
        width = 720 - 2 * left
        self.assertIn(f".caption{{position:absolute;left:{left}px;", css)
        self.assertIn(f"width:{width}px;", css)
        bottom_offset = 1280 * .2 + 12
        self.assertLessEqual(1280 - bottom_offset, 1280 * .8)
        title_left = 72
        title_width = int(720 * .85) - title_left
        self.assertIn(f"#project-title{{position:absolute;left:{title_left}px;width:{title_width}px;top:136px;", css)
