"""Run one ACE Music v1 Flash session. Only the two child workers own CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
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


def model_worker():
    """Record the actual PyTorch peaks of each isolated CUDA process."""
    _, _, stats, module, *args = sys.argv
    sys.argv = [module, *args]
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("ACE Music requires a CUDA GPU")
    try:
        runpy.run_module(module, run_name="__main__")
    finally:
        Path(stats).write_text(json.dumps({
            "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        }))


def render(request, folder):
    from acemusic.backend import add_model_arguments, worker_commands
    from acemusic.host.logging_setup import configure
    from acemusic.options import validate_options
    from acemusic.pipeline import Pipeline
    from acemusic.session import Session

    configure("music")
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    args = parser.parse_args([
        "--models", str(CHECKPOINT), "--backend", "pytorch",
        "--lm-backend", "nanovllm", "--bits", "16",
        "--lm-device", "cuda", "--audio-device", "cuda",
    ])
    options = validate_options({
        "caption": request["prompt"], "lyrics": request.get("lyrics") or "",
        "language": request.get("language"), "bpm": request.get("bpm"),
        "duration": request["duration_seconds"], "seed": request["seed"],
        "abc": bool(request.get("lyrics")), "music": True, "cfg_scale": 1, "fixed_window": True,
        "streaming": True,
    })
    session = Session(folder, options)
    commands = worker_commands(args)
    for name, command in commands.items():
        if command[1] != "-m":
            raise RuntimeError("Unexpected ACE Music worker command")
        command[1:2] = [str(Path(__file__).resolve()), "--worker", str(folder / (name + ".peak"))]
    pipeline = Pipeline(commands, session.directory / "logs")
    try:
        pipeline.run(session)
    finally:
        pipeline.close()
    if session.status != "complete":
        error = next((e["message"] for e in reversed(session.events) if e["event"] == "error"), "")
        raise RuntimeError(f"ACE Music session {session.status}: {error}")
    stages = {
        event["stage"]: {key: event[key] for key in ("reason", "tokens", "seconds") if key in event}
        for event in session.events if event["event"] == "stage_end"
    }
    peaks = {name: json.loads((folder / (name + ".peak")).read_text()) for name in commands
             if (folder / (name + ".peak")).exists()}
    return session.pcm, {
        "backend": "ace-music", "config": "ACE-Music-V1-Flash",
        "source_revision": Path("/opt/flash/SOURCE").read_text().strip(),
        "weights_revision": WEIGHTS, "lm_backend": "nanovllm", "lm_bits": 16,
        "instrumental": not bool(options["lyrics"]), "score_requested": options["abc"],
        "stages": stages,
        "music_tokens": len(session.state["music_tokens"]),
        "cuda_worker_peaks": peaks,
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
    from acemusic.audio_output import BLOCK, processed_range, track_gain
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
    gain = track_gain(pcm)
    samples = np.empty_like(pcm, dtype=np.float32, subok=False)
    for start in range(0, len(pcm), BLOCK):
        end = min(start + BLOCK, len(pcm))
        samples[start:end] = processed_range(pcm, start, end, gain)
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
    samples *= min(1.0, .89 / peak)
    sf.write(output, samples, RATE, subtype="PCM_16", format="WAV")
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


def main():
    from acemusic.audio_output import committed_pcm
    parser = argparse.ArgumentParser(description="ACE Music · https://acemusic.ai")
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    if request["model"] != MODEL or not 1 <= request["duration_seconds"] <= 120:
        raise ValueError("Unsupported model or duration")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    path, details = render(request, args.output.parent)
    seconds = request["duration_seconds"]
    details.update(publish(committed_pcm(path), seconds, args.output))
    details.update(measure(args.output, seconds))
    metadata = {**request, **details, "generation_seconds": time.monotonic() - start}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        model_worker()
    else:
        main()
