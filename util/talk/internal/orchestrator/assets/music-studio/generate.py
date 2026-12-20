"""Run one ACE Music v1 Flash session. A per-request Tensa child owns CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import io
from http.client import HTTPConnection
import signal
import socket
import subprocess
from urllib.parse import quote
from tempfile import TemporaryDirectory
import time

import numpy as np
import soundfile as sf

MODEL = "ace-music-v1-flash"
WEIGHTS = "24af681c6be59f85cca8213a898de2e0b854ea04"
CHECKPOINT = Path("/models") / MODEL
RATE = 48000


class MusicQualityError(ValueError):
    """Only audio quality failures can be retried by the Shorts director."""


def payload_for(request):
    lyrics = (request.get("lyrics") or "").strip()
    payload = {"prompt": request["prompt"], "durationSecs": request["duration_seconds"],
               "seed": request["seed"], "useAbc": bool(lyrics)}
    if request.get("bpm") is not None:
        payload["bpm"] = request["bpm"]
    if lyrics:
        payload["lyrics"] = lyrics
        if request.get("language"):
            payload["language"] = request["language"]
    return payload


def local_request(port, path, payload=None, *, wav=False):
    conn = HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        conn.request("POST" if body else "GET", path, body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if not 200 <= resp.status < 300:
            raise RuntimeError(f"Tensa HTTP {resp.status}: {resp.read(1024).decode(errors='replace')}")
        if wav:
            return resp.read()
        return json.load(resp)
    finally:
        conn.close()


def report(folder, stage, meta=None):
    if folder is None:
        return
    data = {"stage": stage}
    if meta:
        for key in ("percent", "decodedFrames", "targetFrames", "generatedTokens", "targetTokens"):
            value = meta.get(key)
            if type(value) in (int, float) and 0 <= value <= 1000000:
                data[key] = int(value)
        if meta.get("phase") in ("vae", "dit", "lm", "loading", "plan", "abc"):
            data["stage"] = meta["phase"]
    temp = folder / "progress.tmp"
    temp.write_text(json.dumps(data))
    temp.replace(folder / "progress.json")


def generate_job(port, process, payload, folder=None):
    deadline = time.monotonic() + 120
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"Tensa exited during startup ({process.returncode})")
        try:
            local_request(port, "/v1/music/presets")
            break
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Tensa startup timed out") from None
            time.sleep(.1)
    job = local_request(port, "/v1/music/generations", payload)
    path = "/v1/jobs/" + quote(job["id"], safe="")
    while True:
        job = local_request(port, path)
        if job["state"] == "completed":
            break
        if job["state"] in ("failed", "cancelled"):
            raise RuntimeError(f"Tensa job {job['state']}: {job.get('error', '')}")
        report(folder, "composing", job.get("metadata"))
        time.sleep(.25)
    report(folder, "export")
    data = local_request(port, "/v1/artifacts/" + quote(job["artifactId"], safe=""), wav=True)
    with sf.SoundFile(io.BytesIO(data)) as stream:
        if (stream.format, stream.samplerate, stream.channels, stream.subtype) != ("WAV", RATE, 2, "PCM_24"):
            raise MusicQualityError("Expected a 48 kHz stereo PCM24 Tensa WAV")
        pcm = stream.read(dtype="float32", always_2d=True)
    return pcm, ((job.get("metadata") or {}).get("result") or job.get("result") or {})


def render(request, folder):
    payload = payload_for(request)
    with TemporaryDirectory(dir=folder, prefix="tensa-") as temp:
        home = str(Path(temp).resolve())
        env = dict(os.environ, HOME=home, XDG_DATA_HOME=home, XDG_CACHE_HOME=home,
                   XDG_CONFIG_HOME=home, TMPDIR=home)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        # Inherit the outer worker's process group so Talk cancellation reaches CUDA.
        process = subprocess.Popen([
            "/tensa", "serve", "--bind", f"127.0.0.1:{port}", "--music-model-dir",
            str(CHECKPOINT), "--memory-budget-gib", "12",
        ], cwd=home, env=env)
        try:
            pcm, result = generate_job(port, process, payload, folder)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return pcm, {
        "backend": "ace-music", "config": "ACE-Music-V1-Flash",
        "source_revision": Path("/opt/flash/SOURCE").read_text().strip(),
        "weights_revision": WEIGHTS, "lm_backend": "tensa", "lm_bits": 8, "pcm_bits": 24,
        "instrumental": not payload["useAbc"], "score_requested": payload["useAbc"],
        "engine_result": {k: result[k] for k in ("bpm", "language", "mode", "durationSecs",
                          "ttfaMs", "elapsedMs") if k in result},
    }


def fit_duration(samples, seconds, folder):
    """Correct a small EOS drift without pitch transposition or repeated bars."""
    with TemporaryDirectory(dir=folder, prefix="stretch-") as temp:
        src, dest = Path(temp) / "decoded.wav", Path(temp) / "fitted.wav"
        sf.write(src, samples, RATE, subtype="FLOAT")
        subprocess.run(["rubberband", "--fine", "--duration", str(seconds), str(src), str(dest)],
                       check=True, timeout=90, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        fitted, rate = sf.read(dest, always_2d=True, dtype="float32")
        if rate != RATE or fitted.shape != (seconds * RATE, 2) or not np.isfinite(fitted).all():
            raise MusicQualityError("Flash tempo correction did not produce the requested stereo length")
        return fitted


def publish(pcm, seconds, output):
    """Keep the decoded stereo track, including its last window. Never loop or pad."""
    expected = RATE * seconds
    missing = expected - len(pcm)
    if len(pcm.shape) != 2 or pcm.shape[1] != 2 or not len(pcm) or not np.isfinite(pcm).all():
        raise MusicQualityError("Invalid Flash stereo PCM")
    # A maximum 4% tempo change (one 25 Hz frame per second), capped at one second.
    tolerance = min(RATE, expected // 25)
    if abs(missing) > tolerance:
        raise MusicQualityError(f"Flash duration mismatch ({len(pcm) / RATE:.3f}s for {seconds}s)")
    if np.max(np.abs(pcm)) < 1e-5:
        raise MusicQualityError("Empty Flash waveform")
    # Tensa has already mastered the stereo track to -16 LUFS.
    samples = np.array(pcm, dtype=np.float32, copy=True)
    if missing:
        samples = fit_duration(samples, seconds, Path(output).parent)
    # Record levels before either our taper or the Shorts mixer can mask the ending.
    # A high final level is evidence of sound, not proof of a complete musical phrase.
    level = float(np.sqrt(np.mean(np.square(samples))))
    tail_rms = float(np.sqrt(np.mean(np.square(samples[-RATE//5:]))))
    width = RATE // 10
    n = min(10, len(samples) // width)
    envelope = np.sqrt(np.square(samples[-n*width:]).reshape(n, width, 2).mean(axis=(1, 2)))
    # Apply the taper after stretching so the final sample remains silent.
    tail_seconds = .4 if tail_rms > .25 * level else .08
    last = min(len(samples) // 8, int(tail_seconds * RATE))
    samples[-last:] *= (.5 + .5 * np.cos(np.linspace(0, np.pi, last, dtype=np.float32)))[:, None]
    first = int(.005 * RATE)
    samples[:first] *= np.linspace(0, 1, first, dtype=np.float32)[:, None]
    peak = float(np.max(np.abs(samples)))
    if not np.isfinite(peak) or peak < 1e-5:
        raise MusicQualityError("Invalid processed audio")
    # Leave some headroom for downstream AAC encoding.
    gain = min(1.0, .89 / peak)
    samples *= gain
    sf.write(output, samples, RATE, subtype="PCM_24", format="WAV")
    return {"decoded_seconds": len(pcm) / RATE, "sample_adjustment": missing,
            "duration_method": "rubberband-r3" if missing else "native",
            "tail_ramp_seconds": last / RATE, "gain": gain,
            "before_ramp_rms": level, "before_ramp_last_200ms_rms": tail_rms,
            "before_ramp_100ms_rms": envelope.tolist()}


def measure(output, seconds):
    samples, rate = sf.read(output, always_2d=True, dtype="float32")
    if rate != RATE or samples.shape != (seconds * RATE, 2) or not np.isfinite(samples).all():
        raise MusicQualityError("Invalid published audio format or length")
    squared = np.square(samples)
    rms = float(np.sqrt(np.mean(squared)))
    frames = np.sqrt(squared.reshape(-1, rate // 10, 2).mean(axis=(1, 2)))
    active = np.flatnonzero(frames > max(.001, rms * .01))
    if not len(active) or rms < .001 or np.any(squared.mean(axis=0) < 1e-8):
        raise MusicQualityError("Silent music")
    gaps = np.diff(active) - 1
    tail = (len(frames) - 1 - active[-1].item()) / 10
    if tail > min(2.5, seconds * .2):
        raise MusicQualityError(f"Flash music ended {tail:.1f}s early")
    return {
        "duration_actual": len(samples) / rate, "sample_rate": rate, "channels": 2,
        "peak": float(np.max(np.abs(samples))), "rms": rms,
        "clipping_fraction": float(np.mean(np.abs(samples) >= .9999)),
        "longest_internal_silence_seconds": int(gaps.max(initial=0)) / 10,
        "leading_quiet_seconds": active[0].item() / 10, "trailing_quiet_seconds": tail,
        "last_second_rms": float(np.sqrt(np.mean(squared[-rate:]))),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }


def cancel_generation(signum, _frame):
    # Unwind through render() even if Tensa is still draining a long GPU job.
    raise SystemExit(128 + signum)


def main():
    signal.signal(signal.SIGTERM, cancel_generation)
    parser = argparse.ArgumentParser(description="ACE Music · https://acemusic.ai")
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    if request["model"] != MODEL or not 1 <= request["duration_seconds"] <= 120:
        raise ValueError("Unsupported model or duration")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    pcm, details = render(request, args.output.parent)
    seconds = request["duration_seconds"]
    report(args.output.parent, "mastering")
    details.update(publish(pcm, seconds, args.output))
    report(args.output.parent, "quality")
    details.update(measure(args.output, seconds))
    metadata = {**request, **details, "generation_seconds": time.monotonic() - start}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
