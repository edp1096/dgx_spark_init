"""Instrumental scores for shorts. Keep the original PCM and the exact request for every accepted take."""
import base64
import hashlib
import json
import math
import re
import shutil
import subprocess
import wave

import numpy as np

from spec import MUSIC_MODEL, Music, saved_music_plan


RATE = 48000
MAX_ATTEMPTS = 3
POLICY = 2


def apply_preference(project, plan, parent_plan):
    """The user controls whether to score a short. The planner chooses its sound."""
    prior = saved_music_plan(parent_plan).get("music")
    if project.voice_only and prior:
        plan["music"] = dict(prior)
    elif not project.bgm:
        plan["music"] = Music(kind="none").model_dump()
    elif plan["music"]["kind"] == "none" or (
            plan["music"]["kind"].startswith("synth_") and not project.plan
            and not re.search(r"synth_(?:keys|pad)|additive synth|가산 합성", project.brief, re.I)):
        if prior and prior["kind"] != "none":
            plan["music"] = dict(prior)
        else:
            prompt = (("Instrumental underscore for a narrated short about " if project.narration_enabled
                       else "Instrumental score for a short with on-screen captions about ")
                      + plan["title"][:100] + ". " + ", ".join(s["title"] for s in plan["scenes"])[:500]
                      + ". Subtle steady rhythm, unobtrusive melodic phrases, warm natural instruments."
                      + (" Leave room for the narrator." if project.narration_enabled else ""))
            plan["music"] = Music(kind="generated", prompt=prompt).model_dump()
    if plan["music"]["kind"] == "generated":
        plan["music"]["model"] = MUSIC_MODEL


def _candidate(request, duration, attempt):
    # Leave only a small margin on retries if the first take ended too soon.
    seconds = min(120, request["duration_seconds"] + min(attempt, math.ceil(duration * .05)))
    ending = (
        f"A complete {seconds}-second instrumental cue. Start immediately, keep a continuous pulse. "
        f"Resolve the final phrase with a natural cadence and a short decay ending at {seconds} seconds. "
        "No vocals, speech, silent breaks or early fade."
    )
    if attempt:
        ending += " Sustain the accompaniment until the final beat."
    prompt = request["prompt"][:1998-len(ending)].rstrip(" .") + ". " + ending
    return {**request, "duration_seconds": seconds, "prompt": prompt, "seed": (request["seed"] + attempt) % 2147483648}


def validate_music(path, duration):
    """Measure both channels across the actual video interval, including the final partial window."""
    frames = round(duration * RATE)
    with wave.open(str(path)) as audio:
        width = audio.getsampwidth()
        if (audio.getframerate(), audio.getnchannels()) != (RATE, 2) or width not in (2, 3):
            raise ValueError("음악 WAV는 48 kHz 스테레오 PCM16 또는 PCM24여야 합니다")
        count = audio.getnframes()
        pcm = audio.readframes(count)
    frame_bytes = 2 * width
    if len(pcm) != count * frame_bytes or count < frames:
        raise ValueError(f"생성 음악 길이가 부족합니다. {len(pcm) / (frame_bytes * RATE):.3f}초 / {duration:.3f}초")
    # Prefer the real musical ending for fractional timelines and longer retries.
    # An early natural decay may leave excess silence there. In that case check
    # the opening excerpt instead. Both choices are continuous, unpadded audio.
    if width == 3:
        # A signed high word and an unsigned low byte preserve all 24 bits.
        packed = np.frombuffer(pcm, dtype=[("low", "u1"), ("high", "<i2")])
        samples = packed["high"].astype(np.float32)
        samples += packed["low"].astype(np.float32) / 256
    else:
        samples = np.frombuffer(pcm, dtype="<i2")
    source = samples.reshape(-1, 2)
    start = count - frames
    if start:
        try:
            return _quality(source, start, frames)
        except ValueError:
            pass
    return _quality(source, 0, frames)


def _quality(source, start, frames):
    data = source[start:start+frames].astype(np.float32) / 32768
    channel_rms = np.sqrt(np.mean(data**2, axis=0, dtype=np.float64))
    if min(channel_rms) < .0015:
        raise ValueError("생성 음악에 무음 채널이 있습니다")
    rms = float(np.sqrt(np.mean(channel_rms**2)))
    step = RATE // 20
    threshold = max(.0015, rms * .025)
    live = np.array([np.mean(data[i:i+step]**2) > threshold**2 for i in range(0, frames, step)])
    indices = np.flatnonzero(live)
    if not len(indices):
        raise ValueError("생성 음악에 유효한 오디오가 없습니다")
    lead = int(indices[0]) * step / RATE
    tail = max(0, frames - (int(indices[-1]) + 1) * step) / RATE
    longest = int(np.max(np.diff(indices) - 1, initial=0)) * step / RATE
    active_seconds = min(step, frames - int(indices[-1]) * step) + (len(indices)-1)*step
    quality = {"duration": len(source) / RATE, "start_frame": start,
               "active_fraction": active_seconds / frames, "rms": rms,
               "leading_quiet_seconds": lead, "trailing_quiet_seconds": tail,
               "longest_internal_quiet_seconds": longest}
    if quality["active_fraction"] < .92 or max(lead, tail, longest) > 1.5:
        raise ValueError("음악이 너무 일찍 끝나거나 긴 무음이 있습니다. " + json.dumps(quality))
    return quality


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_source(raw, metadata):
    if (not isinstance(metadata, dict) or metadata.get("model") != MUSIC_MODEL
            or metadata.get("backend") != "ace-music" or metadata.get("config") != "ACE-Music-V1-Flash"
            or metadata.get("instrumental") is not True or metadata.get("sha256") != _sha256(raw)):
        raise ValueError("무보컬 음악 모델 또는 생성 원본의 해시가 일치하지 않습니다")


def _read_record(path):
    try:
        data = json.loads(path.read_text())
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    temporary.replace(path)


def _reuse(source, folder, fingerprint):
    record = _read_record(source / "music.json")
    raw, bgm = source / "music-original.wav", source / "bgm.wav"
    if record.get("fingerprint") != fingerprint or not raw.is_file() or not bgm.is_file():
        return None
    try:
        _verify_source(raw, record.get("metadata"))
    except ValueError:
        return None
    if _sha256(bgm) != record.get("bgm_sha256"):
        return None
    if source != folder:
        for path in (raw, bgm):
            shutil.copy2(path, folder / path.name)
        _save(folder / "music.json", record)
    return record


def _finish(raw, folder, duration, quality):
    """Keep the full master. Shape only the final mix copy and never add missing samples."""
    frames = round(duration * RATE)
    fade_in = min(.045, duration * .02)
    fade_out = min(.35, duration * .05)
    # EBU gating can be unstable for cues shorter than its 3 s short-term window.
    normalize = ("loudnorm=I=-18:TP=-2:LRA=9,aresample=48000" if duration >= 3
                 else f"volume={min(1.0, .12 / quality['rms'])}")
    start = quality["start_frame"]
    filters = (f"atrim=start_sample={start}:end_sample={start + frames},asetpts=PTS-STARTPTS,"
               f"{normalize},afade=t=in:d={fade_in},"
               f"afade=t=out:st={duration-fade_out}:d={fade_out},atrim=end_sample={frames}")
    with wave.open(str(raw)) as master:
        width = master.getsampwidth()
    fmt = "s24le" if width == 3 else "s16le"
    output = folder / "music-mix.tmp.wav"
    try:
        # FFmpeg's PCM24 WAV uses WAVE_FORMAT_EXTENSIBLE, unsupported by Python 3.11 wave.
        # Write the raw mix with a conventional PCM header, preserving the master depth.
        mixed = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(raw), "-af", filters,
                                         "-ar", str(RATE), "-ac", "2", "-f", fmt, "pipe:1"])
        if len(mixed) != frames * 2 * width:
            raise ValueError("후처리한 음악 길이가 영상과 일치하지 않습니다")
        with wave.open(str(output), "wb") as audio:
            audio.setnchannels(2)
            audio.setsampwidth(width)
            audio.setframerate(RATE)
            audio.writeframes(mixed)
        final_quality = validate_music(output, duration)
        output.replace(folder / "bgm.wav")
    finally:
        output.unlink(missing_ok=True)
    return final_quality


def prepare(project, plan, folder, parent, duration, bridge):
    music = plan["music"]
    if music["kind"] != "generated":
        return {"kind": music["kind"], "notes": music.get("notes", []),
                "source": "None" if music["kind"] == "none" else "Original additive synthesis"}
    if not 0 < duration <= 120:
        raise ValueError("음악을 넣을 영상 길이는 0초 초과 120초 이하여야 합니다")
    request = {key: music[key] for key in ("prompt", "seed", "bpm")}
    request.update(model=MUSIC_MODEL, duration_seconds=math.ceil(duration))
    policy = {"request": request, "frames": round(duration * RATE), "policy": POLICY}
    fingerprint = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    for source in (folder, parent):
        if source is not None:
            record = _reuse(source, folder, fingerprint)
            if record:
                return record
    attempts = []
    for attempt in range(MAX_ATTEMPTS):
        candidate = _candidate(request, duration, attempt)
        raw = folder / f"music-candidate-{attempt}.wav"
        sidecar = raw.with_suffix(".json")
        cached = _read_record(sidecar)
        entry = {"fingerprint": fingerprint, "request": candidate}
        metadata = cached.get("metadata")
        if not (cached.get("fingerprint") == fingerprint and cached.get("request") == candidate
                and cached.get("accepted") and raw.is_file() and isinstance(metadata, dict)
                and metadata.get("sha256") == _sha256(raw)):
            try:
                result = bridge("music", {"session_id": project.session_id, "music": candidate})
            except RuntimeError as error:
                # Talk unwraps the worker's 502 detail as a single line. Other
                # failures can quote this marker in a nested error or log.
                reason = str(error).rstrip("\r\n")
                if (not reason.startswith("MUSIC_QUALITY_REJECTED ")
                        or "\n" in reason or "; 메모리 회수 실패:" in reason):
                    raise
                entry.update(accepted=False, error=reason)
                _save(sidecar, entry)
                attempts.append(entry)
                continue
            metadata = result.get("metadata")
            try:
                raw.write_bytes(base64.b64decode(result.get("audio", ""), validate=True))
            except (TypeError, ValueError) as error:
                entry.update(accepted=False, error=f"음악 WAV를 해독할 수 없습니다. {error}")
        entry["metadata"] = metadata
        if "error" not in entry:
            try:
                _verify_source(raw, metadata)
                quality = validate_music(raw, duration)
                mixed = _finish(raw, folder, duration, quality)
                entry.update(accepted=True, quality=quality)
            except (ValueError, wave.Error, EOFError) as error:
                entry.update(accepted=False, error=str(error) or "음악 WAV가 손상되었습니다")
        _save(sidecar, entry)
        attempts.append(entry)
        if entry["accepted"]:
            break
    else:
        raise ValueError(f"BGM 연속성 검사 {MAX_ATTEMPTS}회 실패. " + attempts[-1]["error"])
    shutil.copy2(raw, folder / "music-original.wav")
    record = {"kind": "generated", "source": "ACE-Music V1 Flash instrumental",
              "fingerprint": fingerprint, "request": candidate, "metadata": metadata,
              "used_duration_seconds": duration, "quality": quality, "mix_quality": mixed, "attempts": attempts,
              "bgm_sha256": _sha256(folder / "bgm.wav")}
    _save(folder / "music.json", record)
    return record


# Adapted from Imagination Studio app/beats.py (Apache-2.0, NOTICE-Imagination-Studio).
# The final PCM mix has already been clipped to the requested duration.
def beat_times(path):
    """Measure beat times without loading a model or trusting the requested BPM."""
    try:
        pcm = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-t", "120",
            "-ar", "22050", "-ac", "1", "-f", "f32le", "-"], timeout=15)
    except (OSError, subprocess.SubprocessError):
        return []
    audio = np.frombuffer(pcm, dtype="<f4")
    if len(audio) < 22050*3 or not np.isfinite(audio).all() or np.max(np.abs(audio)) < .001:
        return []
    # Positive spectral flux across logarithmically spaced frequency bands.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, 512), 1024)[::256]
    window = np.hanning(1024).astype(np.float32)
    edges = np.unique(np.geomspace(1, 510, 44).astype(int))
    levels = np.empty((len(frames), len(edges)), dtype=np.float32)
    for i in range(0, len(frames), 512):
        chunk = frames[i:i+512] * window
        power = np.abs(np.fft.rfft(chunk))**2
        levels[i:i+len(chunk)] = np.add.reduceat(power, edges, axis=1)
    levels = np.log(np.maximum(levels, levels.max()*1e-7 + 1e-12))
    flux = np.maximum(0, np.diff(levels, axis=0)).sum(axis=1)
    flux -= flux.mean()
    energy = float(flux @ flux)
    if energy < 1e-6:
        return []
    # Score both the beat and the bar. Reject weakly periodic sound.
    hz = 22050/256
    spectrum = np.fft.rfft(flux, n=2*len(flux))
    ac = np.fft.irfft(np.abs(spectrum)**2) / energy
    kernel = np.exp(-.5*(np.arange(-4,5)/1.5)**2)
    ac = np.convolve(ac, kernel/kernel.sum(), mode="same")
    lags = np.arange(hz*.30, hz, .1)
    score = np.interp(lags, np.arange(len(ac)), ac) + .45*np.interp(4*lags, np.arange(len(ac)), ac, right=0)
    best = int(np.argmax(score * np.exp(-.25*np.log2(lags/(hz*.5))**2)))
    if score[best] < .15:
        return []
    # Follow local attacks with a penalty for drifting off tempo.
    period = lags[best]
    gaps = np.arange(round(period*.65), round(period*1.4)+1)
    penalty = 100*np.log(gaps/period)**2
    strengths = flux / flux.std()
    scores = strengths.copy()
    back = np.full(len(scores), -1)
    for j in range(gaps[0], len(scores)):
        prev = scores[max(0,j-gaps[-1]):j-gaps[0]+1][::-1]
        options = prev - penalty[:len(prev)]
        k = int(options.argmax())
        if options[k] > 0:
            scores[j] += options[k]
            back[j] = j - gaps[k]
    j = int(scores.argmax())
    times = []
    while j >= 0:
        if strengths[j] > .25:
            times.append(round(float(j+1)/hz, 4))
        j = back[j]
    return times[::-1] if len(times) >= 4 else []
