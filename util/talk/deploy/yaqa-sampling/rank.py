"""Start the selected TensorFold rank, supervising the head's optional ViT."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
stopping = False


def shutdown(signum, frame):
    global stopping
    stopping = True


def run():
    rank = os.environ["TF_TP_RANK"]
    if rank not in ("0", "1"):
        raise ValueError("Expected TF_TP_RANK=0 or 1")
    if os.environ.get("DSV41_PENALTIES") == "1":
        os.environ["PATH"] = str(ROOT / "sampling") + ":" + os.environ["PATH"]
    if rank == "1":
        os.execvp("tf-dsv41", ["tf-dsv41", "follow", "/model", "/assets"])
    server = ["tensorfold-dsv41", "serve", "/model", *sys.argv[1:]]
    if os.environ.get("TF_DSV41_IMAGES") != "native":
        os.execvp(server[0], server)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    children = []
    ready = Path("/tmp/ds41-vision-ready")
    ready.unlink(missing_ok=True)
    try:
        vision = subprocess.Popen([
            sys.executable, "-B", str(ROOT / "vision/vision_encoder.py"),
            "--model", str(ROOT / "vision"), "--host", "127.0.0.1", "--port", "18950",
            "--max-images", os.environ["TF_DSV41_VISION_MAX_IMAGES"],
            "--max-rows", os.environ["TF_DSV41_VISION_MAX_ROWS"],
        ], env=dict(os.environ, VISION_PRELOAD="1", VISION_READY_FILE=str(ready)))
        children.append(vision)
        deadline = time.monotonic() + 90
        while not ready.exists():
            if stopping:
                return 0
            if vision.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("Vision encoder failed to start")
            time.sleep(0.1)
        children.append(subprocess.Popen(server))
        while not stopping:
            for child in children:
                if child.poll() is not None:
                    print("Rank 0 child exited:", child.args[0], child.returncode, file=sys.stderr)
                    return child.returncode or 1
            time.sleep(0.25)
        return 0
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 23
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        ready.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(run())
