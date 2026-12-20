"""Private music worker; Talk owns GPU admission and image restoration."""
import asyncio
import base64
import json
import os
import re
from pathlib import Path
import signal
import tempfile
import time
from contextlib import suppress
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
import uvicorn

app = FastAPI(title="ACE Music", description="[ACE Music](https://acemusic.ai)")
busy = False
quiescing = False
last_used = time.monotonic()
backend = "ace-music"


class Generation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    model: Literal["ace-music-v1-flash"] = "ace-music-v1-flash"
    prompt: str = Field(min_length=5, max_length=2000)
    duration_seconds: int = Field(default=30, ge=1, le=120)
    seed: int = Field(default=42, ge=0, le=2147483647)
    bpm: int | None = Field(default=None, ge=30, le=300)
    lyrics: str = Field(default="", max_length=4091)
    language: str | None = Field(default=None, pattern=r"^[a-z]{2,3}$")

    @model_validator(mode="after")
    def validate_text(self):
        if len(self.prompt) + len(self.lyrics) > 4096:
            raise ValueError("Description and lyrics must fit 4096 characters")
        if not self.lyrics:
            self.language = None
        return self


@app.get("/health")
async def health():
    return {"status": "ok", "backend": backend, "runtime": "tensa-int8-pcm24", "model": "ace-music-v1-flash", "busy": busy}


@app.get("/v1/runtime/memory")
async def memory():
    return {"status": "ok", "ready": True, "busy": busy, "queued": 0,
            "quiescing": quiescing, "idle_for_seconds": time.monotonic() - last_used}


@app.post("/v1/runtime/{operation}")
async def lifecycle(operation: str):
    global quiescing
    if operation not in ("quiesce", "resume"):
        raise HTTPException(404)
    if operation == "quiesce" and busy:
        raise HTTPException(409, "Music generation is active")
    quiescing = operation == "quiesce"
    return {"status": "ok"}


# Single-flight worker. Retain only the last request's counters for the final poll.
progress_id = ""
progress_event = {}
progress_seq = 0


def update_progress(data):
    global progress_event, progress_seq
    stage = data["stage"]
    label = {"plan": "곡 구성 설계", "abc": "악보 생성", "loading": "음악 엔진 준비", "composing": "음악 생성", "lm": "음악 토큰 생성",
             "dit": "음악 합성", "vae": "오디오 디코딩", "export": "WAV 출력",
             "mastering": "길이·음량 조정", "quality": "음질 검사",
             "save": "음악 파일 전송", "failed": "음악 생성 실패"}[stage]
    if stage == "vae" and data.get("targetFrames"):
        label += f" {data.get('decodedFrames', 0)}/{data['targetFrames']}프레임"
    elif stage in ("lm", "composing") and data.get("targetTokens"):
        label += f" {data.get('generatedTokens', 0)}/{data['targetTokens']}토큰"
    event = dict(kind="music", stage=stage, detail=label, event="failed" if stage == "failed" else "progress")
    if "percent" in data:
        event.update(step=min(100, data["percent"]), total=100)
    if progress_event != event:
        progress_event = event
        progress_seq += 1


@app.get("/v1/runtime/progress/{key}")
async def progress(key: str, after: int = 0):
    if not progress_id or key != progress_id:
        return {"next": 0, "events": []}
    return {"next": progress_seq, "events": [progress_event] if after < progress_seq else []}


@app.post("/v1/music/generate")
async def generate(payload: Generation, request: Request):
    global busy, last_used
    if busy or quiescing:
        raise HTTPException(409, "Music worker is busy or quiescing")
    global progress_id, progress_event, progress_seq
    key = request.headers.get("X-SparkTalk-Request-ID", "") if isinstance(request, Request) else ""
    progress_id = key if re.fullmatch("[a-f0-9]{32}", key) else ""
    progress_event, progress_seq = {}, 0
    update_progress({"stage": "loading"})
    busy = True
    process = None
    try:
        with tempfile.TemporaryDirectory(prefix="music-") as directory:
            folder = Path(directory)
            (folder / "request.json").write_text(payload.model_dump_json())
            with (folder / "generate.log").open("wb") as log:
                process = await asyncio.create_subprocess_exec(
                    "python", "/app/generate.py", str(folder / "request.json"), str(folder / "music.wav"),
                    stdout=log, stderr=log, start_new_session=True)
                started = time.monotonic()
                while process.returncode is None:
                    if progress_id:
                        with suppress(FileNotFoundError, json.JSONDecodeError, KeyError):
                            update_progress(json.loads((folder / "progress.json").read_text()))
                    if await request.is_disconnected():
                        raise HTTPException(499, "Client disconnected")
                    if time.monotonic() - started > 1800:
                        raise HTTPException(504, "Music generation exceeded 30 minutes")
                    try:
                        await asyncio.wait_for(process.wait(), timeout=.5)
                    except TimeoutError:
                        pass
                if process.returncode != 0:
                    error = (folder / "generate.log").read_text(errors="replace")[-6000:]
                    last = error.rstrip().splitlines()[-1] if error.strip() else ""
                    if last.startswith("MusicQualityError: "):
                        raise HTTPException(502, "MUSIC_QUALITY_REJECTED " + last.partition(": ")[2][:200])
                    raise HTTPException(502, "Music generation failed: " + error)
            metadata = json.loads((folder / "music.json").read_text())
            update_progress({"stage": "save"})
            return {"audio": base64.b64encode((folder / "music.wav").read_bytes()).decode(),
                    "mime_type": "audio/wav", "metadata": metadata}
    except Exception:
        update_progress({"stage": "failed"})
        raise
    finally:
        if process is not None and process.returncode is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), timeout=10)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
        busy = False
        last_used = time.monotonic()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("MUSIC_PORT", "8727")))
