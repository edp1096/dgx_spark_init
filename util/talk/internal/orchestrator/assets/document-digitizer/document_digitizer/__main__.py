import argparse
from contextlib import ExitStack
import json
import os
import signal
import sys

from .job import run


def main():
    parent = os.environ.get("DOCUMENT_DIGITIZER_PARENT_PID")
    if parent and sys.platform == "linux":
        import ctypes
        if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0:
            raise RuntimeError("cannot bind worker lifetime to service")
        if os.getppid() != int(parent):
            raise SystemExit(143)
    parser = argparse.ArgumentParser(description="Extract PDF pages with original images and resumable checkpoints")
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--end-page", type=int)
    parser.add_argument("--language", default="en")
    parser.add_argument("--ocr-engine", choices=["tesseract", "rapidocr", "gpu"], default=os.environ.get("DIGITIZER_ENGINE", "tesseract"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-formulas", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.threads > 64:
        parser.error("threads must be between 1 and 64")
    if args.ocr_engine == "gpu" and args.no_formulas:
        parser.error("--no-formulas is CPU-only; GPU extraction preserves formula content and crops")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        with ExitStack() as stack:
            if args.ocr_engine == "gpu":
                from .gpu_engine import GPUEngine, gpu_lease
                stack.enter_context(gpu_lease())
                engine = GPUEngine(args.language)
                stack.callback(engine.close)
            else:
                from .engine import DoclingEngine
                engine = DoclingEngine(args.language, not args.no_formulas, args.threads, args.ocr_engine)
            run(args.source, args.output, engine, args.start_page, args.end_page,
                emit=lambda event: print(json.dumps(event, ensure_ascii=False), flush=True))
    except (Exception, KeyboardInterrupt) as exc:
        print(json.dumps({"event": "error", "error": str(exc)[:1000]}, ensure_ascii=False), file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
