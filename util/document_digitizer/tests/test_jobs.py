import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from document_digitizer.job import run
from document_digitizer.store import Store, digest_file


class FakeEngine:
    settings = {"engine": "test", "version": "1"}

    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def page_count(self, source):
        return 3

    def extract(self, source, number, store):
        self.calls.append(number)
        if number == self.fail:
            raise RuntimeError("interrupted extraction")
        return {"number": number, "size": {"width": 100, "height": 200},
                "original_page": "original.pdf", "assets": [], "quality": "needs_review",
                "warnings": ["Unverified OCR"], "ordered_blocks": [{
                    "stable_id": f"p{number}", "kind": "text", "text": "<script>alert('unsafe')</script>"}]}


class JobTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "test.pdf"
        self.source.write_bytes(b"original fixture")
        self.output = self.root / "output"

    def test_resume_keeps_committed_pages_and_exports_all_pages(self):
        engine = FakeEngine(fail=2)
        with self.assertRaises(RuntimeError):
            run(self.source, self.output, engine)
        saved = (self.output / "pages/000001.json").read_bytes()
        engine = FakeEngine()
        result = run(self.source, self.output, engine)
        self.assertEqual(engine.calls, [2, 3])
        self.assertEqual((self.output / "pages/000001.json").read_bytes(), saved)
        self.assertTrue(result["complete_source"])
        self.assertEqual(result["quality"], "needs_review")
        data = json.loads((self.output / "document.json").read_text())
        self.assertEqual([p["number"] for p in data["pages"]], [1, 2, 3])
        self.assertNotIn("<script>", (self.output / "document.html").read_text())
        with zipfile.ZipFile(self.output / "document.zip") as archive:
            self.assertEqual(archive.read("original.pdf"), self.source.read_bytes())
            self.assertIn("pages/000003.json", archive.namelist())
        again = FakeEngine()
        run(self.source, self.output, again)
        self.assertEqual(again.calls, [])

    def test_changed_source_or_settings_cannot_resume(self):
        run(self.source, self.output, FakeEngine())
        self.source.write_bytes(b"different source")
        with self.assertRaises(ValueError):
            run(self.source, self.output, FakeEngine())
        self.source.write_bytes(b"original fixture")
        engine = FakeEngine()
        engine.settings = {"engine": "test", "version": "2"}
        with self.assertRaises(ValueError):
            run(self.source, self.output, engine)
        with self.assertRaises(ValueError):
            run(self.source, self.output, FakeEngine(), start=2)

    def test_partial_range_does_not_claim_full_source(self):
        result = run(self.source, self.output, FakeEngine(), start=2, end=2)
        self.assertFalse(result["complete_source"])
        self.assertEqual(list(result["pages"]), ["2"])

    def test_corrupt_checkpoint_is_rejected(self):
        run(self.source, self.output, FakeEngine())
        (self.output / "pages/000002.json").write_text("{}")
        with self.assertRaises(ValueError):
            run(self.source, self.output, FakeEngine())

    def test_missing_asset_cannot_resume(self):
        class AssetEngine(FakeEngine):
            def extract(self, source, number, store):
                page = super().extract(source, number, store)
                asset = store.root / "asset.png"
                asset.write_bytes(b"original region")
                page["assets"] = [{"path": "asset.png", "sha256": digest_file(asset)}]
                return page
        run(self.source, self.output, AssetEngine())
        (self.output / "asset.png").unlink()
        with self.assertRaises(FileNotFoundError):
            run(self.source, self.output, AssetEngine())

    def test_concurrent_writer_is_rejected(self):
        first, second = Store(self.output), Store(self.output)
        with first.locked():
            with self.assertRaises(BlockingIOError):
                with second.locked():
                    self.fail("concurrent writer acquired the checkpoint")

    def test_interrupt_is_persisted_as_paused(self):
        class Interrupted(FakeEngine):
            def extract(self, *args):
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            run(self.source, self.output, Interrupted())
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "paused")
        self.assertFalse(manifest["complete_source"])


if __name__ == "__main__":
    unittest.main()
