"""Compile model-authored CSS/HTML/GSAP around verified media and speech timing."""
import hashlib
import html
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import uuid

from spec import Artwork, Captions
import store
import visual_cuts

CONTRACT = """You author the visual template, not a fixed-theme selector.
Canvas: 720x1280 at 24fps. The renderer provides these content elements:
#shorts (root), #project-title (.project-title), #visual-N (.visual, image/video/div),
#scene-title-N (.scene-title), #caption-N-J (.caption, children .line and optional em),
#decoration-N (.decoration containing an imported Lottie or SVG), #voice-N (audio for spoken scenes only).
Every element's data-start/data-duration is already verified. Never change/remove
media, audio, clip timing, captions or narration. CSS controls all layout, typography,
colors, shadows, borders, background and visibility of optional scene headings.
For v3, #project-title is an audience-facing headline with spec.headline_rules,
not a permanent file-name label. Its text and display interval are supplied.
Style its .headline-line children with a clear hierarchy; use opacity rather
than autoAlpha/visibility so the supplied display interval remains authoritative.
You may add original HTML/SVG decorations in overlays_html; use unique IDs and
data-start/data-duration/class=clip for timed overlays. {{project_title}} is escaped
and replaced with the title. External URLs, scripts, forms and iframes are forbidden.
Use the installed Korean families Noto Serif CJK KR or Noto Sans CJK KR.
Use the zero-based scene.id for #visual-N. Keep visuals visible by default.
Use deterministic offsets derived from the element index, never Math.random() or wall time.
javascript is a GSAP timeline BODY: const spec and paused const tl already exist.
NEVER declare spec or tl again. Do not include any setup/footer or gsap.timeline().
For example: for (const c of spec.captions) tl.fromTo("#"+c.id,
{opacity:0},{opacity:1,duration:Math.min(.15,c.duration/4)},c.start);
Use tl.fromTo/to/set, loops and Math. Use spec.scenes and spec.captions for timings.
Do not create a new timeline or use timers, autonomous animation, fetch, eval,
media playback, location, storage or runtime imports. The renderer registers tl.
Lottie players are already loaded from local files with autoplay=false, loop=true.
Available offline fonts: Noto Sans CJK KR, Noto Serif CJK KR, Noto Sans, Noto Serif.
Return JSON {name,css,javascript,overlays_html,highlights,notes,limitations}.
highlights maps caption IDs to one exact word/phrase from that caption, when wanted.
Use highlights={} to retain the supplied per-caption emphasis. Do not reuse highlight
IDs from previous artwork: caption segmentation may have changed.
CSS MUST explicitly lay out .visual and .caption; there is no default visual theme.
Keep .caption absolutely positioned so the renderer's readability backing sits behind
its text box. Captions must stay readable over bright, dark and changing backgrounds:
use light text, a dark translucent backing or scrim, and a dark outline or shadow.
Respect caption safe area, minimum font size, maximum lines, and the user's style.
For full-bleed photography, position photos to cover the whole canvas, add readable
contrast layers without hiding the photo. Do not add branding, fake UI or unwanted
progress bars. Follow the requested visual direction; you may use any creative layout.
Keep animations within spec.duration. Prefer gentle movement for calm narration.
Do not claim applied features in notes unless they are present in your code.
"""


def split_caption(text, width, lines):
    words = text.split()
    rows, current = [], ""
    for word in words:
        while len(word) > width:
            if current:
                rows.append(current); current = ""
            rows.append(word[:width]); word = word[width:]
        candidate = (current + " " + word).strip()
        if len(candidate) > width:
            rows.append(current); current = word
        else:
            current = candidate
    if current:
        rows.append(current)
    return ["\n".join(rows[i:i+lines]) for i in range(0, len(rows), lines)]


def _frame_budget(total, weights, minimums):
    """Apportion whole frames by weight, reserving enough time for each page."""
    if total < sum(minimums):
        raise ValueError(f"자막을 읽기에 시간이 부족합니다. {total/24:.2f}초에 최소 {sum(minimums)/24:.2f}초가 필요합니다. "
                         "장면 수 또는 일반 문구를 줄이고 고정 인용문은 보존하세요.")
    result = [0] * len(weights)
    remaining = list(range(len(weights)))
    while remaining:
        weight = sum(weights[i] for i in remaining)
        low = [i for i in remaining if total * weights[i] < weight * minimums[i]]
        if not low:
            for i in remaining:
                result[i] = math.floor(total * weights[i] / weight)
            extra = total - sum(result[i] for i in remaining)
            order = sorted(remaining, key=lambda i: total * weights[i] / weight - result[i], reverse=True)
            for i in order[:extra]:
                result[i] += 1
            break
        for i in low:
            result[i] = minimums[i]
            total -= result[i]
            remaining.remove(i)
    return result


def caption_scenes(plan, target, beats=()):
    """Schedule on-screen text directly on the 24 fps clock, without an audio track."""
    rules = Captions.model_validate(plan["captions"])
    scenes = plan["scenes"]
    total = round(target * 24)
    pages, weights, minimums = [], [], []
    for scene in scenes:
        cards = []
        # An authored newline is a line break. Blank lines and sentence
        # boundaries can move to the next card without splitting short phrases.
        for part in re.split(r"\n\s*\n|(?<=[.!?。！？])\s+", scene["narration"].strip()):
            rows = [row for line in part.splitlines() for row in split_caption(line, rules.max_chars_per_line, 1)]
            cards.extend("\n".join(rows[i:i+rules.max_lines]) for i in range(0, len(rows), rules.max_lines))
        # Keep every card for at least 1.25 seconds and at most 10 non-space
        # characters per second. Empty opening/closing shots get their own time.
        sizes = [len("".join(card.split())) for card in cards]
        limits = [max(30, math.ceil(size * 24 / 10)) for size in sizes]
        pages.append((cards, sizes, limits))
        weights.append(sum(max(5, size) for size in sizes) or 6)
        minimums.append(sum(limits) or 24)
    if not any(cards for cards, _, _ in pages):
        raise ValueError("화면에 표시할 자막 문구가 필요합니다")
    # Explicit scene lengths are respected when they fit. Spread unassigned
    # time among untimed scenes by text length; scale overbooked plans to fit.
    if not target:
        total = min(55*24, max(30*24, sum(minimums), round(sum(weights)*24/5)))
    requested = [s.get("duration_seconds", 0) * 24 for s in scenes]
    untimed = [i for i, value in enumerate(requested) if not value]
    if untimed:
        free = max(total - sum(requested), sum(minimums[i] for i in untimed))
        weight = sum(weights[i] for i in untimed)
        for i in untimed:
            requested[i] = free * weights[i] / weight
    counts = _frame_budget(total, requested, minimums)
    if beats:
        visual_cuts.align_counts(counts, beats, minimums,
                                 [bool(s.get("duration_seconds")) for s in scenes])
    timeline, cursor, durations = [], 0, []
    for scene, count, (cards, sizes, limits) in zip(scenes, counts, pages, strict=True):
        segments, offset = [], 0
        frames = _frame_budget(count, [max(5, size) for size in sizes], limits)
        for text, length in zip(cards, frames, strict=True):
            segments.append({"start": offset/24, "end": (offset+length)/24, "text": text})
            offset += length
            durations.append(length)
        timeline.append({**scene, "start": cursor/24, "duration": count/24,
                         "voice_start": cursor/24, "voice_duration": 0, "segments": segments})
        cursor += count
    return timeline, cursor/24, {"status": "fit", "basis": "caption_reading_time", "duration_seconds": cursor/24,
                                "caption_count": len(durations), "shortest_caption_seconds": min(durations)/24}


def caption_timeline(timeline, settings):
    settings = Captions.model_validate(settings)
    if not settings.enabled:
        return []
    result = []
    for index, scene in enumerate(timeline):
        number = 0
        lead = settings.lead_seconds if scene.get("voice_duration", 1) > 0 else 0
        for segment in scene["segments"]:
            pieces = ([segment["text"]] if scene.get("voice_duration") == 0 else
                      split_caption(segment["text"], settings.max_chars_per_line, settings.max_lines))
            weights = [max(1, len(re.sub(r"\s", "", text))) for text in pieces]
            total = sum(weights)
            start = scene["voice_start"] + segment["start"]
            span = segment["end"] - segment["start"]
            cursor = 0
            for text, weight in zip(pieces, weights):
                begin = max(scene["start"], start + span * cursor / total - lead)
                cursor += weight
                end = start + span * cursor / total - (lead if cursor < total else 0)
                result.append({"id": f"caption-{index}-{number}", "text": text, "start": begin,
                               "duration": max(.08, end-begin), "scene": index,
                               "emphasis": next((word for word in scene.get("emphasis", []) if word in text), "")})
                number += 1
    for first, second in zip(result, result[1:]):
        first["duration"] = min(first["duration"], max(.04, second["start"]-first["start"]))
    return result


def specification(plan, timeline, duration, assets):
    width, height = CANVAS
    return {"width": width, "height": height, "fps": 24, "duration": duration,
            "narration_enabled": plan.get("narration_enabled", True),
            "title": plan["title"], "design_brief": plan["design_brief"],
            "headline_rules": plan.get("headline") if plan.get("version",2)>=3 else None,
            "caption_rules": plan["captions"], "caption_safe_pixels": {"left":width*plan["captions"]["safe_x"],"right":width*(1-plan["captions"]["safe_x"]),"top":height*plan["captions"]["safe_top"],"bottom":height*plan["captions"]["safe_bottom"]}, "scenes": [{**scene, "id": i} for i, scene in enumerate(timeline)],
            "captions": caption_timeline(timeline, plan["captions"]), "assets": assets}


def _local_reference(value):
    return not re.search(r"(?:^[a-z]+:|^//|^/|\\|(?:^|/)\.\.(?:/|$))", value.strip(), re.I)


class OverlayValidator(HTMLParser):
    tags = {"div", "span", "p", "h1", "h2", "h3", "h4", "b", "strong", "em", "small", "br", "svg", "path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "g", "defs", "lineargradient", "radialgradient", "stop", "mask", "clippath", "text", "tspan", "filter", "fegaussianblur"}

    def handle_starttag(self, tag, attrs):
        if tag not in self.tags:
            raise ValueError(f"Overlay tag not supported: {tag}")
        for key, value in attrs:
            if key == "id" and re.fullmatch(r"(?:shorts|project-title|visual-\d+|scene-title-\d+|caption-\d+-\d+|decoration-\d+|voice-\d+)", value or ""):
                raise ValueError("Overlay duplicates a renderer-owned ID: "+value+". Style the existing element instead of creating it again.")
            if key.startswith("on") or key in ("src", "href", "xlink:href"):
                raise ValueError("Overlay external references and handlers are not supported")


FONT_FAMILIES = ("Noto Sans CJK KR", "Noto Serif CJK KR", "Noto Sans", "Noto Serif")

# The working composition stays at 720x1280. A 1080x1920 delivery is derived
# from the finished file after audio muxing; it never changes this canvas.
CANVAS = (720, 1280)
DELIVERY_CANVAS = (1080, 1920)
CAPTION_READABILITY_MARKER = "/* Renderer caption readability layer */"

# Appended after model CSS so literal Korean captions keep strong figure/ground
# separation over arbitrary photos, video and gradients. The backing is a
# pseudo-element, so it does not change the measured .caption text box, its
# safe-area check, or any author animation.
CAPTION_READABILITY_CSS = CAPTION_READABILITY_MARKER + """
.caption{color:#fff!important;font-weight:700;line-height:1.34;letter-spacing:-.02em;
 word-break:keep-all;overflow-wrap:anywhere;isolation:isolate;
 text-shadow:0 1px 2px rgba(0,0,0,.95),0 2px 8px rgba(0,0,0,.85),0 0 18px rgba(0,0,0,.6)!important;
 -webkit-text-stroke:.03em rgba(0,0,0,.55);paint-order:stroke fill}
.caption::before{content:"";position:absolute;inset:-9px -16px;z-index:-1;border-radius:18px;
 background:linear-gradient(180deg,rgba(7,12,24,.74),rgba(7,12,24,.84));
 box-shadow:0 6px 22px rgba(0,0,0,.3),inset 0 0 0 1px rgba(255,255,255,.09);pointer-events:none}
.caption em{color:#ffe08a;text-shadow:0 1px 2px rgba(0,0,0,.95),0 2px 10px rgba(0,0,0,.8)!important}
"""


def normalize_artwork(artwork):
    """Resolve font names and make animation random draws reproducible."""
    if not re.search(r"(?i)font(?:-family)?\s*:", artwork.css) and "random" not in artwork.javascript:
        return artwork
    payload = {"families": FONT_FAMILIES, "css": artwork.css, "javascript": artwork.javascript}
    try:
        result = subprocess.run(["node", str(Path(__file__).with_name("normalize-artwork.mjs"))],
                                input=json.dumps(payload), capture_output=True, text=True, timeout=8)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("화면 코드 검사 시간 초과") from exc
    if result.returncode:
        raise ValueError("화면 스타일과 애니메이션 문법을 확인하세요. " + result.stderr[:300])
    return Artwork.model_validate({**artwork.model_dump(), **json.loads(result.stdout)})


def validate_artwork(value):
    artwork = normalize_artwork(Artwork.model_validate(value))
    if re.search(r"@import|expression\s*\(|-moz-binding", artwork.css, re.I):
        raise ValueError("CSS imports and expressions are not supported")
    for ref in re.findall(r"url\(\s*['\"]?([^)'\"]+)", artwork.css, re.I):
        embedded_image = re.match(r"^data:image/(?:png|jpeg|webp|svg\+xml)(?:;base64|;utf8)?,", ref, re.I)
        if not _local_reference(ref) and not ref.startswith("#") and not embedded_image:
            raise ValueError("CSS assets must be local")
    forbidden = r"\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|eval|Function|import|require|setTimeout|setInterval|requestAnimationFrame|Worker)\b|(?:window|document)\s*\.\s*(?:location|cookie|write|open)|\b(?:localStorage|sessionStorage|navigator)\b|\.\s*(?:play|pause|currentTime|volume|src)\b|</script"
    if re.search(forbidden, artwork.javascript, re.I):
        raise ValueError("Template code may animate visuals but cannot access network, storage, timers or media playback")
    if re.search(r"\b(?:const|let|var)\s+(?:spec|tl)\s*=", artwork.javascript):
        raise ValueError("spec and tl are already declared. Remove their declarations; return only the GSAP body using the supplied spec and tl.")
    if re.search(r"\brepeat\s*:\s*-\s*1\b", artwork.javascript):
        raise ValueError("Infinite repeat:-1 exceeds the video duration. Use a finite repeat count whose final end is <= spec.duration.")
    if "__timelines" in artwork.javascript or re.search(r"gsap\.timeline", artwork.javascript):
        raise ValueError("Use the provided paused tl, not a new timeline")
    OverlayValidator().feed(artwork.overlays_html)
    return artwork.model_dump()


def _caption_html(caption, highlights):
    word = highlights.get(caption["id"], caption.get("emphasis", ""))
    if word and (word not in caption["text"] or len(word) > 32):
        raise ValueError(f"Caption highlight is not in the text: {caption['id']}, highlight={word!r}, actual text={caption['text']!r}. Remove this override or choose an exact substring.")
    escaped = html.escape(caption["text"])
    if word:
        escaped = escaped.replace(html.escape(word), "<em>"+html.escape(word)+"</em>", 1)
    return "".join('<span class="line">'+line+"</span>" for line in escaped.split("\n"))


def repair_text_position(spec, artwork, audit):
    """Reposition only failed text boxes. The result still requires a fresh browser audit."""
    codes = {issue["code"] for issue in audit.get("issues", [])}
    if not codes or not codes <= {"caption_outside_safe_area", "headline_outside_safe_area", "headline_caption_overlap", "visual_not_visible", "headline_too_small"}:
        return None
    samples = audit.get("samples", [])
    width, height = spec["width"], spec["height"]
    css = []
    for issue in audit["issues"]:
        if issue["code"] == "visual_not_visible":
            i = issue.get("scene")
            if type(i) is int and 0 <= i < len(spec["scenes"]):
                # Clip visibility and timing still belong to the renderer.
                css.append(f"#visual-{i}{{opacity:1!important}}")

    def place(selector, boxes, left, right, top, bottom, *, center_y=False):
        # Keep the author's text, font, emphasis, opacity, and child animation.
        # Pin the failed outer box so GSAP offsets cannot move it off canvas again.
        x0, x1 = math.ceil(left), math.floor(right)
        y0, y1 = math.ceil(top), math.floor(bottom)
        w = min(math.ceil(max(b["width"] for b in boxes)), x1 - x0)
        h = math.ceil(max(b["height"] for b in boxes))
        if selector == "#project-title" and h > y1-y0 and y1 > y0:
            # Generated flex containers sometimes span the entire safe area.
            # Let content determine the height and remeasure before rendering.
            css.append("#project-title{height:auto!important;min-height:0!important;max-height:none!important}")
            h = y1-y0
        if w <= 0 or h > y1 - y0:
            return None
        x = max(x0, min(round(boxes[0]["x"]), x1 - w))
        y = (y0 + y1 - h)//2 if center_y else max(y0, min(round(boxes[0]["y"]), y1 - h))
        css.append(f"{selector}{{position:absolute!important;inset:{y}px auto auto {x}px!important;"
                   f"margin:0!important;width:{w}px!important;box-sizing:border-box!important;"
                   "transform:none!important;translate:none!important}")
        return y

    captions = {}
    for sample in samples:
        for box in sample["styles"]:
            captions.setdefault(box["id"], []).append(box)
    rules = spec["caption_rules"]
    affected = {issue["id"] for issue in audit["issues"] if issue["code"] == "caption_outside_safe_area"}
    tops = {}
    for key, boxes in captions.items():
        if key not in affected:
            tops[key] = min(b["y"] for b in boxes)
            continue
        if not re.fullmatch(r"caption-\d+-\d+", key):
            return None
        tops[key] = place("#"+key, boxes, width*rules["safe_x"], width*(1-rules["safe_x"]),
                          height*rules["safe_top"], height*rules["safe_bottom"])
        if tops[key] is None:
            return None
    titles = [s["headline"] for s in samples if s.get("headline")]
    if titles:
        rules = spec["headline_rules"]
        bottom = min([height*rules["safe_bottom"]] +
                     [tops[b["id"]] - 24 for s in samples if s.get("headline") for b in s["styles"]])
        if "headline_too_small" in codes:
            minimum = int(rules["min_font_px"])
            css.append(f"#project-title,#project-title .headline-line{{font-size:{minimum}px!important}}")
        collision = "headline_caption_overlap" in codes or any(b["y"] + b["height"] > bottom for b in titles)
        if "headline_outside_safe_area" in codes or collision:
            if place("#project-title", titles, width*rules["safe_left"], width*rules["safe_right"],
                     height*rules["safe_top"], bottom, center_y=collision) is None:
                return None
    if not css:
        return None
    return {**artwork, "css": artwork["css"] + "\n/* Measured text positions */\n" + "\n".join(css)}


OPENING_REPAIR = "/* Opening media separation */"


def repair_opening(spec, artwork, audit, feedback):
    """Try one measured alternative when visual review flags the opening over media."""
    if not artwork or OPENING_REPAIR in artwork.get("css", "") or not audit or not audit.get("passed"):
        return None
    issues = " ".join(str(issue) for item in feedback if item.get("code") == "visual_review"
                      for issue in item.get("issues", [])).lower()
    if not re.search(r"opening|first (?:frame|scene)|hook|오프닝|첫 (?:장면|화면)", issues):
        return None
    if not re.search(r"overlap|cover|obscur|contrast|shadow|legib|겹|가리|대비|가독", issues):
        return None
    if spec["scenes"][0]["kind"] not in ("video", "image"):
        return None
    seen = [s for s in audit["samples"] if s["time"] < spec["scenes"][0]["duration"]]
    titles = [s["headline"] for s in seen if s.get("headline")]
    captions = [c for s in seen for c in s["styles"]]
    if not titles or not captions:
        return None
    top = math.ceil(max(h["y"] + h["height"] for h in titles)) + 36
    height = math.floor(min(c["y"] for c in captions)) - 36 - top
    if height < spec["width"] * .5:
        return None
    css = f"""
{OPENING_REPAIR}
#opening-backdrop{{position:absolute;inset:0;z-index:0;
 background:linear-gradient(180deg,rgba(0,0,0,.65),rgba(0,0,0,.12) 45%,rgba(0,0,0,.46)),url('opening-backdrop.jpg') center/cover}}
#visual-0{{position:absolute!important;inset:{top-68}px 0 auto!important;z-index:1;
 width:100%!important;height:{height+136}px!important;object-fit:cover!important;
 object-position:center!important;transform:none!important;
 mask-image:linear-gradient(180deg,transparent,#000 13%,#000 86%,transparent)}}
#project-title .headline-line{{text-shadow:0 2px 4px #000,0 4px 16px #000!important;
 -webkit-text-stroke:1px rgba(0,0,0,.6);paint-order:stroke fill}}
"""
    if len(artwork["css"]) + len(css) > 30000:
        return None
    return {**artwork, "css": artwork["css"] + css}


def opening_backdrop(folder, scene):
    # Regenerate from the current media on template reuse or a voice revision.
    # Bind the overlay to this scene's duration without a second video decoder.
    source = (folder/scene["asset"]).resolve()
    if not source.is_relative_to(folder.resolve()) or not source.is_file():
        raise ValueError("도입 장면의 배경 소재를 찾지 못했습니다.")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-frames:v", "1",
                    "-vf", "scale=90:160:force_original_aspect_ratio=increase,crop=90:160,gblur=sigma=9",
                    "-threads", "1", str(folder/"opening-backdrop.jpg")], timeout=30, check=True)
    return (f'<div id="opening-backdrop" class="clip" data-start="0" '
            f'data-duration="{scene["duration"]}" data-track-index="9"></div>')


def compile_composition(folder, spec, artwork):
    # The host already constructs this timeline. Some caption designs repeat
    # the exact one-line boilerplate. Strip only that redundant declaration.
    if spec.get("narration_enabled") is False and isinstance(artwork, dict) and isinstance(artwork.get("javascript"), str):
        js = re.sub(r"^\s*(?:const|let|var)\s+tl\s*=\s*gsap\.timeline\(\s*(?:\{\s*paused\s*:\s*true\s*\})?\s*\)\s*;\s*",
                    "", artwork["javascript"], count=1)
        artwork = {**artwork, "javascript": js}
    artwork = validate_artwork(artwork)
    highlight_errors = []
    for caption in spec["captions"]:
        try:
            _caption_html(caption, artwork["highlights"])
        except ValueError as error:
            highlight_errors.append(str(error))
    if highlight_errors:
        raise ValueError("\n".join(highlight_errors)+"\nUse highlights={} to retain all supplied emphasis words.")
    for source, name in [("gsap/dist/gsap.min.js", "gsap.js"), ("lottie-web/build/player/lottie_light.min.js", "lottie.js")]:
        shutil.copyfile(Path("/opt/shorts/node_modules")/source, folder/name)
    clips, animations = [], []
    for index, scene in enumerate(spec["scenes"]):
        attrs = f'id="visual-{index}" class="clip visual visual-{scene["kind"]}" data-start="{scene["start"]}" data-duration="{scene["duration"]}" data-track-index="10"'
        if scene["kind"] == "image":
            clips.append(f'<img {attrs} src="{html.escape(scene["asset"], quote=True)}">')
        elif scene["kind"] == "video":
            clips.append(f'<video {attrs} src="{html.escape(scene["asset"], quote=True)}" muted playsinline></video>')
        elif scene["kind"] == "lottie":
            clips.append(f'<div {attrs}></div>')
            animations.append({"id": f"visual-{index}", "path": scene["asset"]})
        else:
            clips.append(f'<div {attrs}></div>')
        clips.append(f'<h2 id="scene-title-{index}" class="clip scene-title" data-start="{scene["start"]}" data-duration="{scene["duration"]}" data-track-index="20">{html.escape(scene["title"])}</h2>')
        if scene["voice_duration"] > 0:
            clips.append(f'<audio id="voice-{index}" src="voice-{index}.wav" data-start="{scene["voice_start"]}" data-duration="{scene["voice_duration"]}" data-track-index="{100+index}" data-volume="1"></audio>')
    for caption in spec["captions"]:
        clips.append(f'<div id="{caption["id"]}" class="clip caption" data-start="{caption["start"]}" data-duration="{caption["duration"]}" data-track-index="200">{_caption_html(caption, artwork["highlights"])}</div>')
    for index, asset in enumerate(spec["assets"]):
        if asset.get("scene_asset"):
            continue
        if asset["kind"] == "lottie":
            clips.append(f'<div id="decoration-{index}" class="clip decoration" data-start="0" data-duration="{spec["duration"]}" data-track-index="30"></div>')
            animations.append({"id": f"decoration-{index}", "path": asset["path"]})
        elif asset["kind"] == "svg":
            clips.append(f'<img id="decoration-{index}" class="clip decoration" src="{asset["path"]}" data-start="0" data-duration="{spec["duration"]}" data-track-index="30">')
    # Only canvas and timing infrastructure live here; the model owns the theme.
    width, height = CANVAS
    reset = (f"*{{box-sizing:border-box}}html,body{{margin:0;width:{width}px;height:{height}px;overflow:hidden}}"
             f"#shorts{{position:relative;width:{width}px;height:{height}px;overflow:hidden}}"
             ".clip{visibility:hidden}.scene-title{display:none}#project-title{margin:0}"
             ".caption .line{display:block}.caption em{font-style:normal}")
    for family in FONT_FAMILIES:
        reset += '@font-face{font-family:"'+family+'";src:local("'+family+'");font-weight:normal}@font-face{font-family:"'+family+'";src:local("'+family+' Bold");font-weight:bold}'
    csp = "default-src 'none'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; object-src 'none'"
    overlays = artwork["overlays_html"].replace("{{project_title}}", html.escape(spec["title"]))
    if OPENING_REPAIR in artwork["css"] and spec["scenes"][0]["kind"] in ("image", "video"):
        overlays += opening_backdrop(folder, spec["scenes"][0])
    headline = spec.get("headline_rules")
    title_duration = spec["duration"]
    title_text = html.escape(spec["title"])
    if headline:
        title_duration = 0 if headline["mode"] == "none" else min(spec["duration"],headline["duration_seconds"]) if headline["mode"] == "opening" else spec["duration"]
        title_text = ''.join('<span class="headline-line">'+html.escape(line)+'</span>' for line in (headline["text"] or spec["title"]).split('\n'))
        reset += '.headline-line{display:block}'
    # Authored artwork gets the renderer contrast layer after its own CSS so
    # equal-specificity author colors cannot accidentally reduce legibility.
    # The recovery layout already embeds equivalent contrast rules and carries
    # the marker, so it is not darkened twice.
    styling = artwork["css"]
    if CAPTION_READABILITY_MARKER not in styling:
        styling += "\n" + CAPTION_READABILITY_CSS
    document = ('<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="'+csp
                +f'"><meta name="viewport" content="width={width},height={height}"><title>'+html.escape(spec["title"])
                +'</title><script src="gsap.js"></script><script src="lottie.js"></script><style>'+reset+"\n"+styling
                +'</style></head><body><div id="shorts" data-composition-id="shorts" data-start="0" data-duration="'+str(spec["duration"])
                +f'" data-width="{width}" data-height="{height}" data-fps="24"><h1 id="project-title" class="clip project-title" data-start="0" data-duration="'+str(title_duration)
                +'" data-track-index="210">'+title_text+"</h1>"+"\n".join(clips)+overlays+'</div><script src="artwork.js"></script></body></html>')
    js_spec = json.dumps(spec, ensure_ascii=False).replace("<", "\\u003c")
    js = "const spec="+js_spec+";const tl=gsap.timeline({paused:true});window.__shorts_spec=spec;window.__hfLottie=[];window.__lottieReady=[];\n"
    js += "for(const a of "+json.dumps(animations)+"){const p=lottie.loadAnimation({container:document.getElementById(a.id),renderer:'svg',autoplay:false,loop:true,path:a.path});window.__hfLottie.push(p);window.__lottieReady.push(new Promise((resolve,reject)=>{p.addEventListener('DOMLoaded',resolve);p.addEventListener('data_failed',()=>reject(new Error('Lottie load failed')));}));}\n"
    js += "window.__hf=window.__hf||{};window.__hf.buildReady=window.__hf.buildReady||{};window.__hf.buildReady.lottie=Promise.all(window.__lottieReady);\n"
    js += artwork["javascript"]+"\ntl.to({}, {duration:spec.duration},0);window.__timelines={shorts:tl};"
    document = document.replace('<script src="artwork.js"></script>', "<script>"+js+"</script>")
    (folder/"index.html").write_text(document)
    (folder/"artwork.js").write_text(js)
    (folder/"composition-spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2))
    (folder/"artwork.json").write_text(json.dumps(artwork, ensure_ascii=False, indent=2))
    return {"template_sha256": hashlib.sha256((artwork["css"]+artwork["javascript"]+artwork["overlays_html"]).encode()).hexdigest(), "author": "local_model", "name": artwork["name"]}


def template_root(session_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", session_id):
        raise ValueError("잘못된 대화 ID")
    return store.ROOT / "_templates" / session_id


def save_template(session_id, name, artwork, source_job_id=""):
    artwork = validate_artwork(artwork)
    template_id = uuid.uuid4().hex
    root = template_root(session_id); root.mkdir(parents=True, exist_ok=True)
    record = {"id": template_id, "name": name[:120], "source_job_id": source_job_id, "artwork": artwork}
    (root/(template_id+".json")).write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return {key: value for key, value in record.items() if key != "artwork"}


def get_template(session_id, template_id):
    if not re.fullmatch(r"[a-f0-9]{32}", template_id):
        raise ValueError("잘못된 템플릿 ID")
    path = template_root(session_id)/(template_id+".json")
    if not path.exists():
        raise ValueError("이 대화에 템플릿이 없습니다")
    return json.loads(path.read_text())


def list_templates(session_id):
    return [{key:value for key,value in json.loads(path.read_text()).items() if key!="artwork"} for path in template_root(session_id).glob("*.json")]


def recovery_layout(spec):
    """Use the existing scene clock, assets and literal captions for a final audited layout."""
    width, height = spec["width"], spec["height"]
    cap = spec["caption_rules"]
    left = math.ceil(width * cap["safe_x"])
    bottom = math.ceil(height * (1 - cap["safe_bottom"])) + 12
    css = f"""{CAPTION_READABILITY_MARKER}
#shorts{{background:#101b32;color:white}}
.visual{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;z-index:1}}
.visual-typography{{background:radial-gradient(ellipse at 70% 38%,#234564,#0b1428 74%)}}
.scene-title{{display:none}}
.caption{{position:absolute;left:{left}px;bottom:{bottom}px;width:{width-2*left}px;
font:700 {cap["min_font_px"]}px/1.32 'Noto Sans CJK KR',sans-serif;
text-align:center;letter-spacing:-.02em;word-break:keep-all;overflow-wrap:anywhere;
color:#fff;background:rgba(5,12,27,.9);
padding:10px 0;border-radius:14px;z-index:8;
text-shadow:0 1px 2px rgba(0,0,0,.95),0 2px 8px rgba(0,0,0,.8);
-webkit-text-stroke:.03em rgba(0,0,0,.5);paint-order:stroke fill;
box-shadow:0 6px 20px rgba(0,0,0,.28)}}
.caption em{{color:#ffe08a;text-shadow:0 1px 2px rgba(0,0,0,.95),0 2px 8px rgba(0,0,0,.8)}}
.decoration{{position:absolute;width:150px;height:150px;top:42%;right:12%;z-index:4}}
"""
    title = spec.get("headline_rules")
    if title and title["mode"] != "none":
        x = math.ceil(width*title["safe_left"])
        w = math.floor(width*title["safe_right"])-x
        css += f"""
#project-title{{position:absolute;left:{x}px;width:{w}px;top:{math.ceil(height*title["safe_top"])+8}px;
text-align:center;background:rgba(5,12,27,.86);border-radius:14px;padding:10px 0;
color:#fff;font:700 {title["min_font_px"]}px/1.25 'Noto Serif CJK KR',serif;z-index:7;
text-shadow:0 1px 2px rgba(0,0,0,.95),0 3px 14px rgba(0,0,0,.8);
-webkit-text-stroke:.02em rgba(0,0,0,.45);paint-order:stroke fill}}
.headline-line:first-child{{color:#ffe09d}}
"""
    else:
        css += "#project-title{display:none}"
    overlays, motion = [], []
    for index, scene in enumerate(spec["scenes"]):
        if scene["kind"] != "typography":
            continue
        # Make the decorative layer independent of model-provided selectors.
        start, duration = scene["start"], scene["duration"]
        paths = ''.join(
            f'<path d="M -100 {540+j*13} C 140 {150+j*24} 460 {970-j*19} 820 {485+j*18}" '
            f'fill="none" stroke="#f1ce88" stroke-width="{3 if j==0 else 1.5}" opacity="{.9-j*.09}"/>'
            for j in range(8))
        overlays.append(f'<svg class="clip" id="ribbon-{index}" data-track-index="35" '
                        f'data-start="{start}" data-duration="{duration}" viewBox="0 0 720 1280" '
                        f'style="position:absolute;inset:0;width:100%;height:100%;z-index:3">{paths}</svg>')
        motion.append(f'tl.fromTo("#ribbon-{index} path",{{x:-50}},{{x:50,duration:{duration},ease:"sine.inOut"}},{start});')
    return Artwork(name="읽기 중심 대체 레이아웃", css=css, overlays_html="".join(overlays),
                   javascript="\n".join(motion),
                   limitations=["자동 디자인 검사 실패로 기본 레이아웃을 적용했습니다."]).model_dump()
