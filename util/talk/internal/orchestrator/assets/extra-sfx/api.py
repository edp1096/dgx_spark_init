"""Loopback-only SparkTalk SFX adapter. One reusable native CUDA pipeline."""
import json
import math
import os
import select
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

LOCK = threading.Lock()
MODEL = "stable-audio-3-medium"
busy = paused = False
last = time.monotonic()
worker = reply = None
current = ""
events = []


def stop():
    global worker, reply
    if worker:
        worker.kill()
        worker.wait()
        worker.stdin.close()
        reply.close()
        worker = reply = None


def generate(prompt, duration, seed, client):
    global worker, reply
    if not worker or worker.poll() is not None:
        stop()
        read, write = os.pipe()
        try:
            worker = subprocess.Popen(
                ["/usr/local/lib/sa3-generate"], stdin=subprocess.PIPE,
                env=dict(os.environ, SFX_REPLY_FD=str(write)), pass_fds=(write,))
        except Exception:
            os.close(read)
            raise
        finally:
            os.close(write)
        reply = os.fdopen(read, "rb", buffering=0)
    samples = math.floor(duration*44100+.5)
    data = ("TrackType: SFX, " + prompt).encode()
    worker.stdin.write(f"{seed} {samples} {len(data)}\n".encode()+data)
    worker.stdin.flush()
    deadline = time.monotonic()+300
    while time.monotonic() < deadline:
        ready, _, _ = select.select([reply, client], [], [], .2)
        if client in ready and not client.recv(1, socket.MSG_PEEK):
            raise ConnectionAbortedError("request canceled")
        if reply not in ready:
            continue
        fields = reply.readline(128).decode().split()
        if not fields:
            raise RuntimeError("SA3 process stopped")
        if fields[0] == "wav":
            size = int(fields[1])
            if size != 44+samples*4:
                raise RuntimeError("unexpected WAV size")
            audio = bytearray()
            while len(audio) < size:
                block = reply.read(size-len(audio))
                if not block:
                    raise RuntimeError("truncated WAV")
                audio.extend(block)
            return audio
        stage, step, total = fields
        with LOCK:
            fraction = int(step)/max(1,int(total))
            detail, pct = {
                "encoding": ("효과음 설명 인코딩", 3),
                "sampling": (f"효과음 생성 {step}/{total}", 5+int(80*fraction)),
                "decoding": ("효과음 디코딩", 85+int(12*fraction)),
                "done": ("WAV 저장", 99)
            }.get(stage, ("효과음 준비", 1))
            events.append(dict(kind="sfx", stage=stage, detail=detail, step=pct, total=100))
    raise TimeoutError("SA3 timeout")


class Handler(BaseHTTPRequestHandler):
    def send(self, code, data):
        binary = isinstance(data, (bytes, bytearray))
        if not binary:
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "audio/wav" if binary else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        with LOCK:
            if url.path in ("/health", "/v1/runtime/memory"):
                body = dict(status="ok", model=MODEL, busy=busy, queued=0, quiescing=paused,
                            loaded=bool(worker and worker.poll() is None),
                            idle_for_seconds=time.monotonic()-last)
            elif url.path.startswith("/v1/runtime/progress/"):
                n = parse_qs(url.query).get("after", ["0"])[0]
                offset = int(n) if n.isdecimal() and len(n)<8 else 0
                history = events if current==url.path.split("/")[-1] else []
                body = dict(events=history[offset:], next=len(history))
            else:
                body = None
        self.send(200 if body else 404, body)

    def do_POST(self):
        global busy, paused, last, current, events
        if self.path in ("/v1/runtime/quiesce", "/v1/runtime/resume"):
            with LOCK:
                conflict = busy and self.path.endswith("quiesce")
                if not conflict:
                    paused = self.path.endswith("quiesce")
                    if paused:
                        stop()
            return self.send(409 if conflict else 200, {"status":"busy" if conflict else "ok"})
        if self.path != "/v1/sfx/generate":
            return self.send(404, {})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0<n<=16384:
                raise ValueError()
            a = json.loads(self.rfile.read(n))
            prompt = a["prompt"].strip()
            seconds, seed = a.get("duration_seconds",3), a.get("seed",42)
            if (not 1<=len(prompt)<=1000 or "\0" in prompt or a.get("model",MODEL)!=MODEL
                    or type(seconds) not in (int,float) or not .1<=seconds<=120
                    or type(seed)!=int or not 0<=seed<=2147483647):
                raise ValueError()
        except (ValueError, TypeError, KeyError, AttributeError):
            return self.send(400, {"detail":"Invalid SFX request"})
        with LOCK:
            conflict = busy or paused
            if not conflict:
                busy = True
                current = self.headers.get("X-SparkTalk-Request-ID","")
                events = [dict(kind="sfx",stage="preparing",detail="효과음 준비",step=0,total=100)]
        if conflict:
            return self.send(409, {"detail":"SFX unavailable"})
        try:
            wav = generate(prompt, seconds, seed, self.connection)
        except Exception as exc:
            stop()
            if isinstance(exc, ConnectionAbortedError):
                return
            return self.send(502, {"detail":str(exc)})
        finally:
            with LOCK:
                busy = False
                last = time.monotonic()
        self.send(200, wav)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(os.getenv("SFX_PORT",8731))), Handler).serve_forever()
