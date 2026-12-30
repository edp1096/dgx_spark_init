"""Keep external references out of spoken and rendered material."""
from html import unescape
import unicodedata
import re
from urllib.parse import urlsplit

from speech import TAGGED_TEXT_LIMIT, spoken_text, has_tags

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Quotation(BaseModel):
    original: str | None = Field(default=None, min_length=7, max_length=200, exclude_if=lambda value: value is None)
    model_config = ConfigDict(extra="forbid")
    speaker: str = Field(min_length=1,max_length=48)
    text: str = Field(min_length=7,max_length=92)
    title: str = Field(max_length=150)
    url: str = Field(max_length=1400)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @field_validator("url")
    @classmethod
    def valid_url(cls, value):
        # The official Beopjeong archive links to its entries over HTTP.
        # These are citation metadata only. This validator never fetches a URL.
        if re.fullmatch(r"http://beopjeong\.clean94\.or\.kr/destiny/[0-9]+", value):
            return value
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or any(c.isspace() or ord(c)<32 for c in value):
            raise ValueError("올바른 어록 원문 링크가 필요합니다")
        return value

    @field_validator("text")
    @classmethod
    def plain_text(cls, value):
        if any(c in value for c in "[]{}<>\n\r") or CITATION.search(value):
            raise ValueError("인용문에 주소, 출처 또는 음성 명령을 넣을 수 없습니다")
        return value


MARKER = re.compile(r"\{\{Q(\d+)\}\}")
CITATION = re.compile(r"https?://|www\.|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|kr|edu|gov)\b|"
                      r"출처|참고\s*(?:문헌|자료|링크|사이트)|자료\s*제공|원문\s*(?:보기|링크|주소)|"
                      r"\b(?:sources?|references?|credits?|bibliography)\s*[:：]|\[\s*\d+\s*\]|"
                      r"[①-⑳]|\bdoi\s*:",re.I)


def script_quotes(project):
    # These are the only fields passed to the creative model.
    return [{"marker":"{{Q%d}}" % i, "speaker":q.speaker, "text":q.text}
            for i,q in enumerate(project.verified_quotes,1)]


def source_records(project):
    return [item.model_dump(exclude_none=True) for item in project.verified_quotes]


def _strings(value):
    if isinstance(value,str):
        yield value
    elif isinstance(value,dict):
        for field in value.values():
            yield from _strings(field)
    elif isinstance(value,list):
        for field in value:
            yield from _strings(field)


SERIES_SOURCE = re.compile(
    r"따뜻한\s*하루\s*(?:[·•|:：]|에서\s*(?:가져|발췌|인용|제공)|제공|20\d\d[년./-])|"
    r"^\s*따뜻한\s*하루\s*$|원전\s*미확인|수록처\s*표기|"
    r"20\d{2}[-./]\d{1,2}[-./]\d{1,2}\s*[·•|]\s*\d+\s*쪽|"
    r"\bon[\s.]*day\s*\.\s*or\s*\.\s*kr|\?p=\d{3,}", re.I)


def check_display(project, content):
    series = getattr(project, "series_review", False)
    if not (project.verified_quotes or series):
        return
    # Catch a source label even if the model guessed it without seeing the URL.
    for value in _strings(content):
        value=unicodedata.normalize("NFKC", unescape(value))
        if series:
            value=re.sub(r"[\u200b\u200c\u200d\ufeff]", "", value)
            if SERIES_SOURCE.search(value) or CITATION.search(value):
                raise ValueError("쇼츠에 출처나 주소가 포함됐습니다. 출처 표기를 빼고 본문만 작성하세요.")
        if CITATION.search(value) or MARKER.search(value) or any(
                urlsplit(q.url).hostname in value.lower() or (len(q.title)>=12 and q.title in value)
                for q in project.verified_quotes):
            raise ValueError("어록의 출처·주소·각주·인용 기호는 영상, 자막, 낭독에서 빼세요. 링크는 대화에 별도로 제공합니다.")


def validate(project, plan):
    if getattr(project, "series_review", False):
        check_display(project, [plan.get("title",""), plan.get("headline",{}).get("text",""),
                                plan["scenes"],plan.get("voice",{}).get("instructions","")])
    if not project.verified_quotes:
        return
    texts = [s["narration"] for s in plan["scenes"]]
    check_display(project,[plan["title"],plan["headline"]["text"],plan["scenes"],plan.get("voice",{}).get("instructions","")])
    for scene in plan["scenes"]:
        for cut in [scene,*scene.get("cutaways",[])]:
            if cut.get("visual")=="video" and any(q.speaker.replace(" ","") in cut.get("image_prompt","").replace(" ","")
                                                  for q in project.verified_quotes):
                raise ValueError("인물의 모습을 움직이는 영상 대신 인용문의 뜻을 보여 주는 풍경이나 사물을 사용하세요.")
    for item in project.verified_quotes:
        if sum(text.count(item.text) for text in texts)!=1:
            raise ValueError("확인한 인용문을 빠짐없이 각 한 번씩 사용해야 합니다. 인용문을 고치거나 장면 사이에서 나누지 마세요.")
    for text in texts:
        if project.narration_enabled and (plan["voice"].get("instructions") or has_tags(text)) and len(spoken_text(text))>TAGGED_TEXT_LIMIT:
            raise ValueError("지시가 있는 장면은 인용문까지 160자 이내로 구성하세요.")
        for item in project.verified_quotes:
            text=text.replace(item.text,"")
        if re.search(r'[“「『"]\s*[^”」』"]{3,}[”」』"]',text):
            raise ValueError("확인되지 않은 직접 인용문을 추가하지 마세요. 해설은 인용과 구별해 작성하세요.")


def resolve(project, plan):
    if not project.verified_quotes:
        if getattr(project, "series_review", False):
            plan["sources"]=[]
            validate(project, plan)
        return
    quotes=script_quotes(project)
    for scene in plan["scenes"]:
        for q in quotes:
            scene["narration"]=scene["narration"].replace(q["marker"],q["text"])
    # Do not inherit model-proposed citations. Provenance is stored separately.
    plan["sources"]=[]
    validate(project,plan)


def mask(project,scenes):
    """Mask the immutable phrases before asking for a duration rewrite."""
    if not project.verified_quotes:
        return scenes
    result=[]
    for scene in scenes:
        text=scene["narration"]
        for q in script_quotes(project):
            text=text.replace(q["text"],q["marker"])
        result.append({**scene,"narration":text})
    return result


def _fit_commentary(text, required):
    # A global Fish direction limits one take to 160 spoken characters. Drop
    # whole trailing commentary sentences only, never truncate a quotation.
    if len(spoken_text(text))<=TAGGED_TEXT_LIMIT or has_tags(text):
        return text
    for stop in reversed(list(re.finditer(r"[.!?。！？](?=\s|$)",text))):
        head=text[:stop.end()].rstrip()
        if len(head)<=TAGGED_TEXT_LIMIT and all(line in head for line in required):
            return head
    return text


def _quote_only(project,text):
    quotes=[q.text for q in project.verified_quotes]
    has_quote=bool(MARKER.search(text)) or any(q in text for q in quotes)
    if not has_quote:
        return False
    rest=MARKER.sub("",text)
    for q in quotes:
        rest=rest.replace(q,"")
    return not any(char.isalnum() for char in rest)


def rewrite(project,plan,texts):
    # Locked quotes are still markers here. Validate their positions first,
    # then validate the actual restored narration with validate() below.
    if not project.verified_quotes:
        if getattr(project, "series_review", False):
            check_display(project, texts)
        return texts
    if len(texts)!=len(plan["scenes"]) or any(not isinstance(line,str) for line in texts):
        raise ValueError("모든 기존 장면에 해당하는 대사가 필요합니다.")
    masked=mask(project,plan["scenes"])
    for scene,new in zip(masked,texts,strict=True):
        if bool(scene["narration"].strip())!=bool(new.strip()):
            raise ValueError("내레이션이 없는 장면과 말하는 장면을 그대로 유지하세요.")
        if MARKER.findall(scene["narration"])!=MARKER.findall(new):
            raise ValueError("길이 조정 중 인용문을 변경하거나 이동했습니다. 기존 인용 기호를 같은 장면에 그대로 두세요.")
        if _quote_only(project,scene["narration"]) and new!=scene["narration"]:
            raise ValueError("인용문만 있는 장면은 그대로 유지하세요.")
    for q in script_quotes(project):
        texts=[line.replace(q["marker"],q["text"]) for line in texts]
    if plan["voice"].get("instructions"):
        texts=[_fit_commentary(text,[q.text for q in project.verified_quotes if q.text in scene["narration"]])
               for text,scene in zip(texts,plan["scenes"],strict=True)]
    updated=[{**s,"narration":text} for s,text in zip(plan["scenes"],texts,strict=True)]
    validate(project,{**plan,"scenes":updated})
    return texts


def check_artwork(project,artwork):
    if not (project.verified_quotes or getattr(project, "series_review", False)):
        return
    # Ignore non-rendered comments and the standard SVG namespace.
    code=[re.sub(r"/\*.*?\*/","",artwork.get(k,""),flags=re.S).replace("http://www.w3.org/2000/svg","")
          for k in ("css","overlays_html","javascript")]
    check_display(project,code)
    if getattr(project, "series_review", False):
        check_display(project,re.sub(r"<[^>]+>", "", artwork.get("overlays_html","")))


def check_captions(project,spec):
    if not (project.verified_quotes or getattr(project, "series_review", False)):
        return
    check_display(project,[[seg["text"] for seg in scene["segments"]] for scene in spec["scenes"]])
    if not spec["caption_rules"]["enabled"]:
        return
    check_display(project,[c["text"] for c in spec["captions"]])
    for item in project.verified_quotes:
        index=next(i for i,s in enumerate(spec["scenes"]) if item.text in s["narration"])
        combined="".join("".join(c["text"].split()) for c in spec["captions"] if c["scene"]==index)
        if "".join(item.text.split()) not in combined:
            raise ValueError("인용문과 화면 자막이 일치하지 않습니다")


def needs_expansion(project,plan,target):
    """Catch gross under-runs before paying for a full TTS batch. Real WAV timing still decides."""
    if (not project.verified_quotes or project.plan or project.scenes or project.voice_only or
            plan["verbatim_narration"] or not project.duration_seconds):
        return False
    count=sum(len(spoken_text(s["narration"])) for s in plan["scenes"])
    return count < target*plan["voice"]["speed"]*.60


def commentary_targets(project,scenes,total):
    spoken=[i for i,s in enumerate(scenes) if s["narration"].strip()]
    editable=[i for i in spoken if not _quote_only(project,scenes[i]["narration"])]
    targets=[0]*len(scenes)
    remaining=total
    for i in spoken:
        locked=sum(len(q.text) for q in project.verified_quotes if q.text in scenes[i]["narration"])
        targets[i]=locked
        remaining-=locked
    # Allocate overflow to the other commentary scenes when one reaches its limit.
    while editable and remaining > 0:
        share=max(1,remaining//len(editable))
        for i in editable:
            added=min(share,remaining,max(0,148-targets[i]))
            targets[i]+=added
            remaining-=added
        editable=[i for i in editable if targets[i]<148]
    return targets
