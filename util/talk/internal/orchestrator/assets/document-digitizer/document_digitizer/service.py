"""Private support service: durable jobs, bounded uploads and owned downloads."""
import argparse
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse, parse_qs

from .store import atomic_json, digest_file

MAX_UPLOAD = 128 * 1024 * 1024
OUTPUTS = {"document.zip": "application/zip", "document.json": "application/json",
           "document.md": "text/markdown", "document.html": "text/html"}


class Jobs:
    def __init__(self, root, command=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.command = command or [sys.executable, "-m", "document_digitizer"]
        self.engine = os.environ.get("DIGITIZER_ENGINE", "tesseract")
        if self.engine not in ("tesseract", "rapidocr", "gpu"):
            raise ValueError("invalid DIGITIZER_ENGINE")
        self.capacity = 1 if self.engine == "gpu" else 2
        if self.engine == "gpu" and not os.environ.get("DIGITIZER_GPU_MODEL"):
            raise ValueError("GPU service needs an explicit pinned model")
        self.lock = threading.RLock()
        self.processes = {}
        self.watchers = {}
        self.closing = False
        # Interrupted subprocesses cannot be assumed alive after restart.
        for path in self.root.glob("*/job.json"):
            job = json.loads(path.read_text())
            if job["status"] in ("running", "pausing"):
                job["status"] = "paused"
                job["restart_pending"] = True
                job["error"] = "service restarted; resume from committed pages"
                atomic_json(path, job)

    def health(self):
        with self.lock:
            active=sum(process.poll() is None for process in self.processes.values())
            return {"status": "ok", "engine": self.engine, "capacity": self.capacity,
                    "model": os.environ.get("DIGITIZER_GPU_MODEL", ""), "active": active, "busy": active > 0}

    def get(self, job_id, owner):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", job_id):
            raise FileNotFoundError("job not found")
        job = json.loads((self.root / job_id / "job.json").read_text())
        if not owner or not hmac.compare_digest(job["owner"], owner):
            raise FileNotFoundError("job not found")
        return job

    def view(self, job):
        result = {k: v for k, v in job.items() if k != "owner"}
        checkpoint = self.root / job["id"] / "output/manifest.json"
        if checkpoint.exists():
            manifest = json.loads(checkpoint.read_text())
            result["total_pages"] = len(manifest["selected_pages"])
            result["completed_pages"] = sum(p["status"] == "completed" for p in manifest["pages"].values())
            result["quality"] = manifest["quality"]
            result["complete_source"] = manifest["complete_source"]
        return result

    def create(self, job_id, owner, stream, size, language, filename):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", job_id) or not re.fullmatch(r"[a-zA-Z0-9_-]{16,128}", owner):
            raise ValueError("invalid job identity")
        if size < 5 or size > MAX_UPLOAD or not re.fullmatch(r"[a-zA-Z0-9:+_-]{1,32}", language):
            raise ValueError("invalid upload size or OCR language")
        filename = Path(filename.replace('\\', '/')).name
        if not filename or len(filename.encode()) > 240:
            filename = "source.pdf"
        with self.lock:
            if self.closing:
                raise ValueError("service is shutting down")
            folder = self.root / job_id
            existing = self.get(job_id, owner) if (folder / "job.json").exists() else None
            if existing and (existing["language"] != language or existing["filename"] != filename):
                raise ValueError("retry settings differ from saved job")
            if not existing and sum(p.poll() is None for p in self.processes.values()) >= self.capacity:
                raise ValueError("extraction capacity reached; retry later")
            folder.mkdir(exist_ok=True)
            temporary = folder / "upload.partial"
            digest = hashlib.sha256()
            try:
                with temporary.open("wb") as output:
                    remaining = size
                    first = True
                    while remaining:
                        chunk = stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError("upload interrupted")
                        if first and not chunk.startswith(b"%PDF-"):
                            raise ValueError("only PDF uploads are supported")
                        first = False
                        digest.update(chunk)
                        output.write(chunk)
                        remaining -= len(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                if existing:
                    if existing["sha256"] != digest.hexdigest():
                        raise ValueError("retry source differs from saved job")
                    return self.view(existing)
                # Keep caller filenames out of service-owned metadata paths.
                source = folder / "input" / filename
                source.parent.mkdir(exist_ok=True)
                os.replace(temporary, source)
                job = {"id": job_id, "owner": owner, "filename": filename, "language": language,
                       "sha256": digest.hexdigest(), "ocr_engine": self.engine, "gpu_model": os.environ.get("DIGITIZER_GPU_MODEL", ""), "gpu_pipeline": os.environ.get("DIGITIZER_GPU_PIPELINE", "structured"), "status": "paused", "created": time.time()}
                atomic_json(folder / "job.json", job)
                self.start(job)
                return self.view(job)
            finally:
                temporary.unlink(missing_ok=True)

    def start(self, job):
        with self.lock:
            if self.closing:
                raise ValueError("service is shutting down")
            if job["status"] == "completed":
                return
            if job["status"] == "canceled":
                raise ValueError("canceled jobs are immutable; start a new job")
            process = self.processes.get(job["id"])
            if process and process.poll() is None:
                return
            if sum(p.poll() is None for p in self.processes.values()) >= self.capacity:
                raise ValueError("extraction capacity reached; retry later")
            folder = self.root / job["id"]
            source = folder / "input" / job["filename"]
            if digest_file(source) != job["sha256"]:
                raise ValueError("saved source is corrupt")
            if job.get("ocr_engine") == "gpu":
                from .gpu_engine import available_memory
                if available_memory() < int(os.environ.get("DIGITIZER_ADMISSION_GIB", "32")) * 1024**3:
                    raise ValueError("insufficient shared RAM for GPU OCR; resume later")
            job["status"] = "running"
            job.pop("restart_pending", None)
            job.pop("error", None)
            atomic_json(folder / "job.json", job)
            # Progress is read from atomic checkpoints; never accumulate model
            # logs or document text in server memory or chat responses.
            process = subprocess.Popen(self.command + [str(source), str(folder / "output"), "--language", job["language"], "--ocr-engine", job.get("ocr_engine", "rapidocr")],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True,
                                       env={**os.environ, "DOCUMENT_DIGITIZER_PARENT_PID": str(os.getpid()), "DIGITIZER_GPU_MODEL": job.get("gpu_model", ""), "DIGITIZER_GPU_PIPELINE": job.get("gpu_pipeline", "structured")})
            self.processes[job["id"]] = process
            watcher = threading.Thread(target=self.finish, args=(job["id"], job["owner"], process), daemon=True)
            self.watchers[job["id"]] = watcher
            watcher.start()

    def finish(self, job_id, owner, process):
        tail = b""
        if process.stderr is not None:
            for chunk in iter(lambda: process.stderr.read(4096), b""):
                tail = (tail + chunk)[-8192:]
            process.stderr.close()
        code = process.wait()
        detail = ""
        for line in tail.decode("utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
                if event.get("event") == "error":
                    detail = str(event.get("error", ""))[:1000]
            except (ValueError, AttributeError):
                pass
        with self.lock:
            job = self.get(job_id, owner)
            if job["status"] == "pausing":
                job["status"] = "paused"
            elif job["status"] != "canceled":
                job["status"] = "completed" if code == 0 else "failed"
                if code:
                    job["error"] = detail or f"extraction process exited with code {code}; committed pages can be resumed"
            atomic_json(self.root / job_id / "job.json", job)
            if self.processes.get(job_id) is process:
                self.processes.pop(job_id, None)
                self.watchers.pop(job_id, None)

    def control(self, job_id, owner, action):
        with self.lock:
            job = self.get(job_id, owner)
            if action == "resume":
                self.start(job)
            elif action in ("pause", "cancel"):
                if job["status"] in ("completed", "canceled"):
                    return self.view(job)
                process = self.processes.get(job_id)
                job.pop("restart_pending", None)
                job["status"] = "canceled" if action == "cancel" else "pausing" if process and process.poll() is None else "paused"
                atomic_json(self.root / job_id / "job.json", job)
                if process and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    # A wedged inference must not keep a canceled job running.
                    threading.Thread(target=self.reap, args=(process,), daemon=True).start()
            else:
                raise ValueError("unknown action")
            return self.view(job)

    @staticmethod
    def reap(process):
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def close(self):
        with self.lock:
            self.closing = True
            saved = [json.loads((self.root / key / "job.json").read_text()) for key in self.processes]
            identities = [(job["id"], job["owner"]) for job in saved]
            interrupted = {job["id"] for job in saved if job["status"] == "running"}
            processes = list(self.processes.values())
            watchers = list(self.watchers.values())
        for job_id, owner in identities:
            self.control(job_id, owner, "pause")
        for process in processes:
            self.reap(process)
        for watcher in watchers:
            watcher.join(timeout=30)
        with self.lock:
            for job_id, owner in identities:
                job = self.get(job_id, owner)
                if job_id in interrupted and job["status"] == "paused":
                    job["restart_pending"] = True
                    job["error"] = "service stopped; resume from committed pages"
                    atomic_json(self.root / job_id / "job.json", job)


def handler(jobs):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.dispatch()

        def do_POST(self):
            self.dispatch()

        def dispatch(self):
            try:
                self.connection.settimeout(60)
                url = urlparse(self.path)
                if url.path in ("/health", "/healthz") and self.command == "GET":
                    return self.reply(200, jobs.health())
                parts = url.path.strip('/').split('/')
                if len(parts) not in (3, 4) or parts[:2] != ['v1', 'jobs']:
                    return self.reply(404, {"error": "not found"})
                job_id, owner = parts[2], self.headers.get("X-Document-Owner", "")
                query = parse_qs(url.query)
                if self.command == "POST" and len(parts) == 3:
                    view = jobs.create(job_id, owner, self.rfile, int(self.headers.get("Content-Length", "0")),
                                       query.get("language", ["en"])[0], query.get("filename", ["source.pdf"])[0])
                    return self.reply(200, view)
                with jobs.lock:
                    job = jobs.get(job_id, owner)
                    if self.command == "GET" and len(parts) == 3:
                        return self.reply(200, jobs.view(job))
                    if self.command == "GET" and parts[3] in OUTPUTS:
                        if job["status"] != "completed":
                            raise ValueError("outputs are not ready")
                        path = jobs.root / job_id / "output" / parts[3]
                        stream = path.open("rb")
                        size = path.stat().st_size
                    elif self.command == "POST" and len(parts) == 4:
                        return self.reply(200, jobs.control(job_id, owner, parts[3]))
                    else:
                        return self.reply(404, {"error": "not found"})
                # Never hold the job lock during a slow artifact download.
                with stream:
                    self.send_response(200)
                    self.send_header("Content-Type", OUTPUTS[parts[3]])
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        self.wfile.write(chunk)
            except FileNotFoundError:
                self.reply(404, {"error": "job not found"})
            except (ValueError, OSError) as exc:
                self.reply(400, {"error": str(exc)[:500]})
    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.environ.get("DIGITIZER_ROOT", "/data/jobs"))
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8697)
    args = parser.parse_args()
    jobs = Jobs(args.root)
    server = ThreadingHTTPServer((args.bind, args.port), handler(jobs))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        jobs.close()


if __name__ == '__main__':
    main()
