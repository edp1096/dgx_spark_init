"""Verify the actual spoken voice separately from transcript and preset checks."""
import base64
import hashlib
import json
import subprocess

from speech import wav_bytes
import voice_catalog


def voices_for(project, scenes, voice):
    """One locked reference unless the caller explicitly selected a cast."""
    cast = project.narrators
    if not cast:
        return [voice] * len(scenes)
    if len(cast) > sum(bool(s["narration"].strip()) for s in scenes):
        raise ValueError("요청한 화자마다 내레이션 장면이 한 개 이상 필요합니다")
    result, cursor = [], 0
    for scene in scenes:
        result.append({**voice, "preset":cast[cursor % len(cast)], "reference_revision":1})
        if scene["narration"].strip():
            cursor += 1
    return result


def _pcm(path):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-cpucount", "2", "-i", str(path),
                                    "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=45)


class AmbiguousReferences(ValueError):
    """Two authorized references shared a diarization label."""


def assess(segments, anchors, timeline, presets):
    """Compare each utterance to its reference in *one* diarization pass."""
    def overlaps(start, end):
        seconds = {}
        for segment in segments:
            span = min(end, segment["end"])-max(start, segment["start"])
            if span > 0:
                label = segment["speaker"]
                seconds[label] = seconds.get(label, 0.) + span
        return seconds

    labels = {}
    for preset, (start, end) in anchors.items():
        audible = overlaps(start, end)
        if not audible or max(audible.values()) < .3:
            raise ValueError("내레이터 참조 음성에서 화자를 판별하지 못했습니다")
        labels[preset] = max(audible, key=audible.get)
    if len(set(labels.values())) != len(labels):
        raise AmbiguousReferences("지정한 여러 화자의 참조 음성을 구분할 수 없습니다")
    offset = max(end for _, end in anchors.values()) + .4
    checks, rejected = [], []
    for index, (scene, preset) in enumerate(zip(timeline, presets, strict=True)):
        if not scene["voice_duration"]:
            continue
        start = offset + scene["voice_start"]
        voiced = overlaps(start, start + scene["voice_duration"])
        matched = voiced.get(labels[preset], 0.)
        other = sum(voiced.values()) - matched
        # Small boundary overlaps are common at adjacent utterances.
        passed = matched >= min(.25, scene["voice_duration"] * .25) and other < .45 and matched > other
        if not passed:
            rejected.append(index)
        checks.append({"scene":index,"preset":preset,"matched_seconds":round(matched,3),
                       "other_seconds":round(other,3),"passed":passed})
    return {"passed":bool(checks) and not rejected, "references":labels, "checks":checks, "rejected":rejected}


def _separate_roles(pcm, anchors, timeline, presets, diarize):
    # Some similar references merge into one speaker label. Check each
    # assigned role against its own anchor without claiming distinct identities.
    narration_start = round((max(end for _, end in anchors.values())+.4)*16000)*2
    checks, rejected = [], []
    for preset, (start, end) in anchors.items():
        sample = pcm[round(start*16000)*2:round(end*16000)*2]
        sample.extend(bytes(12800))
        indices, spans = [], []
        for index, (scene, assigned) in enumerate(zip(timeline, presets, strict=True)):
            if assigned != preset or not scene["voice_duration"]:
                continue
            indices.append(index)
            spans.append({"voice_start":len(sample)/32000-(end-start)-.4,"voice_duration":scene["voice_duration"]})
            begin = narration_start + round(scene["voice_start"]*16000)*2
            sample.extend(pcm[begin:begin+round(scene["voice_duration"]*16000)*2])
            sample.extend(bytes(12800))
        result = assess(diarize(sample),{preset:(0,end-start)},spans,[preset]*len(spans))
        for check in result["checks"]:
            checks.append({**check,"scene":indices[check["scene"]]})
        rejected.extend(indices[i] for i in result["rejected"])
    return {"passed":bool(checks) and not rejected, "references":list(anchors),
            "checks":sorted(checks,key=lambda c:c["scene"]), "rejected":sorted(rejected),
            "method":"per_role_reference_diarization", "distinct_speakers_confirmed":False}


def verify(project, folder, plan, timeline, bridge):
    voices = voices_for(project, plan["scenes"], plan["voice"])
    presets = [v["preset"] for v in voices]
    anchors, pcm = {}, bytearray()
    for voice in voices:
        preset = voice["preset"]
        if preset in anchors:
            continue
        reference, _ = voice_catalog.reference(preset, project.session_id, voice.get("reference_revision"), allow_history=True)
        start = len(pcm)/32000
        pcm.extend(_pcm(reference)[:12*32000])
        anchors[preset] = (start, len(pcm)/32000)
        pcm.extend(bytes(12800))
    pcm.extend(_pcm(folder/"narration.wav"))
    identity = [2, anchors, presets, [(s["voice_start"],s["voice_duration"]) for s in timeline]]
    digest = hashlib.sha256(pcm)
    digest.update(json.dumps(identity).encode())
    key = digest.hexdigest()
    path = folder/"speaker-check.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("fingerprint") == key:
            return cached
    def diarize(samples):
        data = base64.b64encode(wav_bytes(samples, 16000)).decode()
        return bridge("diarize", {"session_id":project.session_id,"audio":data})["segments"]
    try:
        result = assess(diarize(pcm), anchors, timeline, presets)
        result["method"] = "reference_and_narration_diarization"
    except AmbiguousReferences:
        result = _separate_roles(pcm,anchors,timeline,presets,diarize)
    result["fingerprint"] = key
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    temp.replace(path)
    return result
