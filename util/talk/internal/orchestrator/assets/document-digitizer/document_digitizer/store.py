"""Atomic page checkpoints and portable, content-addressed assets."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from . import SCHEMA_VERSION


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".checkpoint-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def locked(self):
        with (self.root / ".lock").open("a") as lock:
            # Never allow concurrent writers to corrupt a checkpoint.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield self
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def initialize(self, source, settings, page_count, selected):
        source = Path(source)
        identity = {"sha256": digest_file(source), "original_name": source.name,
                    "mime": "application/pdf", "page_count": page_count}
        manifest_path = self.root / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if (manifest["schema_version"] != SCHEMA_VERSION or
                    manifest["source"] != identity or manifest["settings"] != settings or
                    manifest["selected_pages"] != selected):
                raise ValueError("source, schema, page range or extraction settings changed; use a new output directory")
            if digest_file(self.root / "original.pdf") != identity["sha256"]:
                raise ValueError("stored original is missing or corrupt")
            return manifest
        fd, temporary = tempfile.mkstemp(dir=self.root, prefix=".original-")
        try:
            with source.open("rb") as src, os.fdopen(fd, "wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            if digest_file(temporary) != identity["sha256"]:
                raise ValueError("source changed while being copied")
            os.replace(temporary, self.root / "original.pdf")
        finally:
            Path(temporary).unlink(missing_ok=True)
        manifest = {"format": "sparktalk-digitized-document", "schema_version": SCHEMA_VERSION, "source": identity, "settings": settings,
                    "selected_pages": selected, "pages": {}, "status": "running",
                    "complete_source": False, "quality": "unverified"}
        atomic_json(manifest_path, manifest)
        return manifest

    def save_image(self, image):
        folder = self.root / "assets"
        folder.mkdir(exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=folder, suffix=".png")
        os.close(fd)
        try:
            image.save(temporary, format="PNG")
            with open(temporary, "rb") as stream:
                os.fsync(stream.fileno())
            digest = digest_file(temporary)
            path = folder / (digest + ".png")
            os.replace(temporary, path)
            directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            return {"path": path.relative_to(self.root).as_posix(), "sha256": digest,
                    "mime": "image/png", "bytes": path.stat().st_size}
        finally:
            Path(temporary).unlink(missing_ok=True)

    def checkpoint(self, number, page):
        path = self.root / "pages" / f"{number:06d}.json"
        atomic_json(path, page)
        return {"path": path.relative_to(self.root).as_posix(), "sha256": digest_file(path),
                "status": "completed", "quality": page["quality"]}

    def verify_page(self, entry):
        path = self.root / entry["path"]
        if digest_file(path) != entry["sha256"]:
            raise ValueError("page checkpoint is corrupt")
        page = json.loads(path.read_text())
        for asset in page["assets"]:
            if digest_file(self.root / asset["path"]) != asset["sha256"]:
                raise ValueError("page asset is missing or corrupt")
        return page
