"""Bounded per-page execution; resumability does not depend on a chat session."""
from pathlib import Path

from .export import export_document
from .store import Store, atomic_json


def run(source, output, engine, start=1, end=None, emit=lambda event: None):
    source = Path(source).resolve()
    count = engine.page_count(source)
    end = count if end is None else end
    if start < 1 or end < start or end > count:
        raise ValueError("page range is outside the source")
    selected = list(range(start, end + 1))
    store = Store(output)
    with store.locked():
        manifest = store.initialize(source, engine.settings, count, selected)
        try:
            for number in selected:
                entry = manifest["pages"].get(str(number))
                if entry and entry["status"] == "completed":
                    store.verify_page(entry)
                    emit({"event": "page", "number": number, "status": "resumed", "total": len(selected)})
                    continue
                manifest["status"] = "running"
                manifest.pop("error", None)
                atomic_json(store.root / "manifest.json", manifest)
                emit({"event": "page", "number": number, "status": "running", "total": len(selected)})
                # Always read the frozen original, never a changing caller path.
                page = engine.extract(store.root / "original.pdf", number, store)
                if page["number"] != number:
                    raise ValueError("engine returned the wrong page")
                manifest["pages"][str(number)] = store.checkpoint(number, page)
                atomic_json(store.root / "manifest.json", manifest)
                emit({"event": "page", "number": number, "status": "completed", "quality": page["quality"], "total": len(selected)})
            manifest.pop("error", None)
            manifest["complete_source"] = start == 1 and end == count
            manifest["quality"] = "needs_review"
            manifest["status"] = "extracted"
            atomic_json(store.root / "manifest.json", manifest)
            export_document(store, manifest)
            emit({"event": "extracted", "complete_source": manifest["complete_source"],
                  "quality": manifest["quality"], "outputs": ["document.md", "document.html", "document.json", "document.zip"]})
            return manifest
        except BaseException as exc:
            manifest["status"] = "paused" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
            manifest["error"] = str(exc)[:1000]
            atomic_json(store.root / "manifest.json", manifest)
            raise
