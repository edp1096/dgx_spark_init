"""Measured narration pacing and original score synthesis; music never counts as speech."""
import base64
import math
from pathlib import Path
import subprocess
import wave

import numpy as np

from speech import analyze, has_tags


def prepare_voice(item, folder, index, voice):
    raw = folder/f"voice-{index}-raw.wav"
    raw.write_bytes(base64.b64decode(item.pop("audio"), validate=True))
    return _render_voice(item, raw, folder/f"voice-{index}.wav", voice)


def _render_voice(item, raw, target, voice):
    tagged = item.get("native_tags", False) or has_tags(item.get("text", ""))
    if tagged and voice['speed'] == 1:
        # Native delivery includes intentional gain and silence changes.
        target.write_bytes(raw.read_bytes())
    else:
        filters = f"atempo={voice['speed']}"
        if not tagged:
            filters += ",loudnorm=I=-18:TP=-2:LRA=7,afade=t=in:d=0.015"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af", filters,
                        "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(target)], check=True)
    with wave.open(str(target)) as audio:
        duration = audio.getnframes()/audio.getframerate()
    ratio = duration/item["duration"]
    item["raw_duration"] = item["duration"]
    item["duration"] = duration
    item["segments"] = [{**segment, "start": segment["start"]*ratio, "end": segment["end"]*ratio} for segment in item["segments"]]
    item["speed"] = voice["speed"]
    item["native_gain_preserved"] = tagged
    return item


def retime_voice(item, folder, index, voice, *, output=None):
    """Always start from the unmodified Fish recording and its original timing."""
    raw = folder / f"voice-{index}-raw.wav"
    if not raw.exists():
        raise ValueError("음성 속도를 맞출 원본 합성 파일이 없습니다")
    original = dict(item)
    ratio = item['raw_duration'] / item['duration']
    original['segments'] = [{**s, 'start':s['start']*ratio, 'end':s['end']*ratio} for s in item['segments']]
    original['duration'] = item['raw_duration']
    return _render_voice(original, raw, (output or folder)/f"voice-{index}.wav", voice)


def _scene_frames(scenes, items, auto=False):
    return [math.ceil((item["duration"] + .24) * 24) if scene["narration"].strip()
            else min(36 if auto else math.inf, round((scene.get("duration_seconds") or 1.5) * 24))
            for scene, item in zip(scenes, items, strict=True)]


def narration_fit(scenes, items, target, voice):
    speech = sum(item["duration"] for item in items)
    frames = _scene_frames(scenes, items, auto=not target)
    silent = sum(n for n,scene in zip(frames,scenes) if not scene["narration"].strip())/24
    spoken_scenes = sum(bool(scene["narration"].strip()) for scene in scenes)
    intended = target
    if not target:
        # Auto duration follows measured speech, reserving only short scene edges.
        # Clamp on the same 24 fps clock used to render the final video.
        minimum = sum(frames)
        preferred = round((speech + silent + spoken_scenes*.4)*24)
        coverage_limit = math.floor((silent+speech/voice["min_coverage"])*24)
        gap_limit_frames = math.floor((speech+silent+spoken_scenes*voice["max_gap_seconds"])*24)
        intended = max(30*24, min(55*24, max(minimum, min(preferred,coverage_limit,gap_limit_frames))))/24
    coverage = speech/max(.01, intended)
    # Explicitly silent scenes count towards runtime, not missing narration.
    # Fixed-duration requests keep their existing whole-video coverage contract.
    coverage_base = intended if target else intended-silent
    minimum_speech = max(coverage_base*voice["min_coverage"], intended-silent-spoken_scenes*voice["max_gap_seconds"])
    budget = max(1, intended-silent-spoken_scenes*.55)
    if speech + silent + spoken_scenes*.24 > intended or sum(frames) > round(intended*24):
        status = "too_long"
    elif speech+1e-8 < minimum_speech:
        status = "too_short"
        budget = max(budget, minimum_speech)
    else:
        status = "fit"
    return {"status": status, "minimum_speech": minimum_speech, "narration_seconds": speech, "duration_seconds": intended,
            "narration_coverage": coverage, "desired_narration_seconds": budget,
            "rewrite_length_multiplier": budget/max(.01, speech), "explicit_silent_seconds": silent}


def timeline(scenes, items, target, voice):
    fit = narration_fit(scenes, items, target, voice)
    if fit["status"] != "fit":
        raise ValueError(f"내레이션 길이 검증 실패: {fit['status']} (음성 {fit['narration_seconds']:.1f}초 / 영상 {fit['duration_seconds']:.1f}초)")
    target_frames = round(fit["duration_seconds"]*24)
    frames = _scene_frames(scenes, items, auto=not target)
    voiced = [index for index, scene in enumerate(scenes) if scene["narration"].strip()]
    extra, remainder = divmod(target_frames-sum(frames), len(voiced))
    if extra < 0:
        raise ValueError("내레이션이 최종 프레임 예산을 초과합니다")
    for ordinal, index in enumerate(voiced):
        frames[index] += extra + (ordinal < remainder)
    cursor, result = 0, []
    for index, (scene, item, count) in enumerate(zip(scenes, items, frames)):
        result.append({**scene, "start": cursor/24, "duration": count/24,
                       "voice_start": cursor/24+.12, "voice_duration": item["duration"], "segments": item["segments"]})
        cursor += count
    return result, cursor/24, fit


def narration_track(folder, timeline, duration, *, write=True, gap_threshold=None):
    rate = 44100
    data = bytearray(round(duration*rate)*2)
    for index, scene in enumerate(timeline):
        if scene["voice_duration"] <= 0:
            continue
        with wave.open(str(folder/f"voice-{index}.wav")) as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, rate):
                raise ValueError("음성 WAV 규격이 잘못됐습니다")
            pcm = audio.readframes(audio.getnframes())
        start = round(scene["voice_start"]*rate)*2
        if start+len(pcm) > len(data):
            raise ValueError("음성이 영상 끝에서 잘립니다")
        data[start:start+len(pcm)] = pcm
    if write:
        with wave.open(str(folder/"narration.wav"), "wb") as audio:
            audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(rate); audio.writeframes(data)
    metrics = analyze(data, rate, gap_limit=gap_threshold)
    metrics.pop("hit_cap", None)
    metrics["energy_active_seconds"] = metrics.pop("voiced_seconds")
    return metrics


def gap_limit(voice):
    return voice["max_gap_seconds"] + .25


def measured_fit(folder, scenes, items, target, voice):
    """Count quiet WAV edges and timeline padding together, before accepting a take."""
    fit = narration_fit(scenes, items, target, voice)
    if fit["status"] == "fit":
        spans, duration, _ = timeline(scenes, items, target, voice)
        metrics = narration_track(folder, spans, duration, write=False, gap_threshold=gap_limit(voice))
        fit["longest_internal_silence"] = metrics["longest_internal_silence"]
        if fit["longest_internal_silence"] > gap_limit(voice):
            fit["status"] = "gap_too_long"
            fit["gap_start_seconds"] = metrics["longest_gap_start"]
            fit["gaps"] = metrics["gaps"]
            fit["gap_scenes"] = [
                i for i, span in enumerate(spans)
                if span["voice_duration"] and any(
                    min(end, span["voice_start"] + span["voice_duration"]) -
                    max(start, span["voice_start"]) > .04 for start, end in metrics["gaps"])
            ]
    return fit


def pace_options(fit, voice, spoken_count):
    """Try the usual speech budget, then a tighter frame-safe spacing if needed."""
    total = fit["duration_seconds"]
    available = total - fit["explicit_silent_seconds"]
    minimum = fit.get("minimum_speech", max(total * voice["min_coverage"], available - spoken_count * voice["max_gap_seconds"]))
    maximum = available - spoken_count * (.24 + 1/24)
    if maximum <= 0:
        return
    seen = {round(voice["speed"], 6)}
    for desired in (fit["desired_narration_seconds"], available - spoken_count * .34):
        budget = min(maximum, max(minimum, desired))
        speed = max(.8, min(1.2, voice["speed"] * fit["narration_seconds"] / budget))
        # The recording already contains the sentence pauses. Preserve their raw
        # duration so the saved settings would produce the same timing on a retry.
        pause = voice["sentence_pause"] * voice["speed"] / speed
        if round(speed, 6) in seen or not .08 <= pause <= .8:
            continue
        seen.add(round(speed, 6))
        yield {**voice, "speed":speed, "sentence_pause":pause}


def synth_music(path, duration, music):
    rate = 22050
    samples = np.zeros(round(duration*rate), dtype=np.float64)
    notes = music["notes"]
    if not notes and music["kind"] == "synth_pad":
        notes = [{"start":0,"duration":duration,"midi":key,"velocity":.22} for key in (48,55,60,64)]
    if not notes:
        raise ValueError("건반 BGM에는 실제 음표·타이밍이 필요합니다")
    for note in notes:
        start = round(note["start"]*rate)
        length = min(round(note["duration"]*rate), len(samples)-start)
        if length <= 0:
            continue
        t = np.arange(length)/rate
        frequency = 440*2**((note["midi"]-69)/12)
        if music["kind"] == "synth_keys":
            # Original additive keyboard timbre, explicitly not a recorded piano.
            signal = sum((1/h**1.6)*np.sin(2*np.pi*frequency*h*t)*np.exp(-t*(.6+h*.17)) for h in range(1,7))
            envelope = np.minimum(1,t/.008)*np.minimum(1,np.maximum(0,(length/rate-t)/.12))
        else:
            signal = np.sin(2*np.pi*frequency*t)+.18*np.sin(4*np.pi*frequency*t)
            envelope = np.minimum(1,t/.8)*np.minimum(1,np.maximum(0,(length/rate-t)/1.2))
        samples[start:start+length] += signal*envelope*note["velocity"]
    peak = np.max(np.abs(samples))
    if peak > 0:
        samples *= .65/peak
    fade = np.minimum(1,np.arange(len(samples))/rate/1.5)*np.minimum(1,(len(samples)-np.arange(len(samples)))/rate/2)
    pcm = (np.clip(samples*fade,-1,1)*32767).astype('<i2').tobytes()
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(rate);audio.writeframes(pcm)


def music_gain(music, narration_enabled):
    if music["kind"] == "none":
        return 0
    # The normalized -18 LUFS instrumental is the only audio in caption mode.
    # Preserve quieter choices relative to the usual 0.22 narration bed.
    return music["gain"] if narration_enabled else min(1.0, music["gain"] / .22)


def mux(folder, duration, music, *, narration_enabled=True):
    score = music["kind"] != "none"
    if score:
        if music["kind"] == "generated":
            if not (folder/"bgm.wav").is_file():
                raise ValueError("생성한 BGM 파일이 없습니다")
        else:
            synth_music(folder/"bgm.wav", duration, music)
    gain = music_gain(music, narration_enabled)
    # Never import sound from a source clip or from an earlier render.
    args = ["-i", "render.mp4"]
    tracks = ["-map", "0:v:0"]
    if narration_enabled and score:
        # Keep both music channels when mixing the 44.1 kHz mono narrator.
        filters = (
            "[1:a]aresample=48000,pan=stereo|c0=c0|c1=c0,asplit=2[voice][side];"
            f"[2:a]aresample=48000,volume={gain}[music];"
            "[music][side]sidechaincompress=threshold=0.02:ratio=8:attack=20:release=250[bed];"
            "[voice][bed]amix=inputs=2:normalize=0[a]"
        )
        args += ["-i", "narration.wav", "-i", "bgm.wav"]
        args += ["-filter_complex", filters]
        tracks += ["-map", "[a]"]
    elif narration_enabled or score:
        args += ["-i", "narration.wav" if narration_enabled else "bgm.wav"]
        tracks += ["-map", "1:a:0"]
        if score and gain != 1:
            args += ["-af", f"volume={gain}"]
    else:
        args += ["-an"]
    args += tracks
    if narration_enabled or score:
        args += ["-c:a", "aac"]
    if music["kind"] == "generated":
        args += ["-ar", "48000", "-ac", "2", "-b:a", "192k"]
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args, "-vf", "scale=1080:1920:flags=lanczos,setsar=1",
                    "-c:v", "libx264", "-threads", "4", "-crf", "16", "-preset", "fast",
                    "-pix_fmt", "yuv420p", "-t", str(duration),
                    "-movflags", "+faststart", "final.mp4"], cwd=folder, check=True)
