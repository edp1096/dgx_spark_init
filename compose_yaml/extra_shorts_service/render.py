"""One durable job, isolated process group. Existing successful stages are reused."""
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

import httpx

import store

TALK = os.environ.get("SHORTS_TALK_ENDPOINT", "http://127.0.0.1:8585").rstrip("/")


def bridge(operation, payload):
    with httpx.Client(timeout=1920 if operation == "music" else 1200) as client:
        response = client.post(TALK + "/api/shorts/" + operation, json=payload)
        if response.status_code != 200:
            raise RuntimeError(response.text[:2000])
        return response.json()


def render_frames(folder, job_id):
    # --workers limits browser capture only. HyperFrames also starts an FFmpeg
    # process per source in parallel, each seeing all host cores despite Docker's
    # CPU quota. Bound decoder, filter and encoder auto-sizing in this render only.
    with tempfile.TemporaryDirectory(prefix="shorts-render-") as directory:
        ffmpeg = os.environ.get("HYPERFRAMES_FFMPEG_PATH") or shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg 실행 파일을 찾지 못했습니다.")
        wrapper = Path(directory)/"ffmpeg"
        wrapper.write_text(f'#!/bin/sh\nexec {shlex.quote(ffmpeg)} -cpucount 2 -filter_threads 1 -filter_complex_threads 1 "$@"\n')
        wrapper.chmod(0o700)
        env = {**os.environ, "HYPERFRAMES_FFMPEG_PATH":str(wrapper)}
        _render_frames(folder, job_id, env)


def _render_frames(folder, job_id, env):
    arguments = ["hyperframes", "render", str(folder), "--output", str(folder / "render.mp4"), "--fps", "24", "--workers", "1", "--no-browser-gpu", "--low-memory-mode", "--no-best-effort"]
    process = subprocess.Popen(arguments, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    capture_started, last_update = None, 0
    extraction_failed = False
    for line in process.stdout:
        print(line, end="", flush=True)
        if "VIDEO_SOURCE_UNRENDERABLE" in line:
            extraction_failed = True
        if not line.startswith("@hf-progress "):
            continue
        data = json.loads(line[len("@hf-progress "):])
        now = time.monotonic()
        if data.get("code") != "capture" or data.get("done", 0) < 1:
            continue
        if capture_started is None:
            capture_started = now
        done, total = data["done"], data.get("total", 0)
        if total and (now - last_update >= 1 or done >= total):
            eta = (now - capture_started) / done * max(0, total - done)
            label = f"세로 영상 렌더링 {done}/{total}프레임"
            if done >= 12 and eta > 1:
                label += f" · 약 {math.ceil(eta)}초 남음"
            store.update(job_id, "running", label, 75 + 17 * done / total)
            last_update = now
    if process.wait():
        if extraction_failed:
            raise RuntimeError("HyperFrames가 장면 영상에서 프레임을 추출하지 못했습니다. 원본 영상과 작업 로그를 보존했습니다.")
        raise RuntimeError("HyperFrames 영상 렌더링에 실패했습니다. 작업 로그를 보존했습니다.")


def run(job_id):
    from pipeline import produce
    produce(job_id, bridge, render_frames)


if __name__ == "__main__":
    try:
        run(sys.argv[1])
    except Exception as error:
        (store.ROOT / sys.argv[1] / "error.txt").write_text(str(error))
        raise
