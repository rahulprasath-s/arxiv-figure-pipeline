from contextlib import closing
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageDraw
from arxiv_figures.archive import archive_batch
from arxiv_figures.audit import audit_collection
from arxiv_figures.cleanup import cleanup_sources
from arxiv_figures.common import inventory, read_records, sha256
from arxiv_figures.review import preview
from arxiv_figures.staging import prepare
from arxiv_figures.upload import upload
from arxiv_figures.verify import receipt_path, verify


class FakeHub:
    def __init__(self, stage):
        self.private = True
        self.stage = stage
        self.uploads = []
        self.corrupt = False

    def dataset_info(self, repo):
        return SimpleNamespace(private=self.private)

    def upload_folder(self, **kwargs):
        self.uploads.append(kwargs)
        return "fixture-commit"

    def list_repo_tree(self, repo, **kwargs):
        for path in inventory(self.stage):
            data = path.read_bytes()
            relative = path.relative_to(self.stage).as_posix()
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if path.suffix == ".png" else None
            git = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if self.corrupt and path.name == "README.md":
                git = "0" * 40
            yield SimpleNamespace(path=kwargs["path_in_repo"] + "/" + relative, size=len(data), lfs=lfs, blob_id=git)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.root, self.stage = base / "data", base / "stage"
        for folder in ["images", "reports", "metadata", "sources"]:
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (400, 300), "white")
        ImageDraw.Draw(image).line((1, 1, 300, 200), fill="blue", width=4)
        digest = hashlib.sha256(b"400x300:RGB:" + image.tobytes()).hexdigest()
        self.image = self.root / "images" / f"{digest}.png"
        image.save(self.image)
        record = {"image_file": f"images/{digest}.png", "pixel_sha256": digest,
                  "storage_status": "local", "versioned_id": "2607.12345v1",
                  "submitted": "2026-07-02T00:00:00+00:00", "caption_tex": "a <script>plot</script>",
                  "source_asset": "figure.png", "review_status": "pending"}
        self.record = record
        with closing(sqlite3.connect(self.root / "collection.sqlite3")) as db, db:
            db.execute("CREATE TABLE images(hash TEXT PRIMARY KEY, paper TEXT, asset TEXT, record TEXT)")
            db.execute("CREATE TABLE papers(id TEXT PRIMARY KEY, status TEXT, report TEXT)")
            db.execute("INSERT INTO images VALUES (?,?,?,?)", (digest, "2607.12345v1", "figure.png", json.dumps(record)))
            db.execute("INSERT INTO papers VALUES (?,?,?)", ("2607.12345v1", "complete", "{}"))
        (self.root / "images.jsonl").write_text(json.dumps(record) + "\n")
        (self.root / "reports/paper.json").write_text('{"status":"screened"}')
        (self.root / "metadata/week.json").write_text("[]")
        self.repo, self.commit = "user/private-figures", "a" * 40

    def prepare(self):
        return prepare(self.root, self.stage, "batch-004", self.repo)

    def verified(self):
        self.prepare()
        verify(self.stage, self.commit, api=FakeHub(self.stage))

    def test_staging_hardlinks_only_pending_and_shards_reports(self):
        result = self.prepare()
        staged = read_records(self.stage / "images.jsonl")[0]
        self.assertEqual(result["images"], 1)
        self.assertTrue(os.path.samefile(self.image, self.stage / staged["image_file"]))
        support = json.loads((self.stage / "support_file_map.json").read_text())
        self.assertTrue(all(len(Path(item["remote_path"]).parts) >= 3 for item in support))
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_public_upload_refused(self):
        self.prepare()
        api = FakeHub(self.stage)
        api.private = False
        with self.assertRaises(ValueError):
            upload(self.stage, api=api)
        self.assertFalse(api.uploads)

    def test_private_upload_preserves_batch_prefix(self):
        self.prepare()
        api = FakeHub(self.stage)
        upload(self.stage, api=api)
        self.assertEqual(api.uploads[0]["path_in_repo"], "batches/batch-004")

    def test_verify_git_and_lfs_hashes(self):
        self.verified()
        receipt = json.loads(receipt_path(self.stage).read_text())
        self.assertEqual(receipt["revision"], self.commit)
        self.assertEqual(receipt["file_count"], len(inventory(self.stage)))

    def test_failed_reverification_invalidates_old_receipt(self):
        self.verified()
        api = FakeHub(self.stage)
        api.corrupt = True
        with self.assertRaises(ValueError):
            verify(self.stage, self.commit, api=api)
        self.assertFalse(receipt_path(self.stage).exists())

    def test_archive_requires_explicit_deletion_and_verification(self):
        self.prepare()
        with self.assertRaises(ValueError):
            archive_batch(self.root, self.stage)
        with self.assertRaises(FileNotFoundError):
            archive_batch(self.root, self.stage, True)
        self.assertTrue(self.image.is_file())

    def test_archive_refuses_changed_files(self):
        self.verified()
        (self.stage / "README.md").write_text("changed")
        with self.assertRaises(ValueError):
            archive_batch(self.root, self.stage, True)
        self.assertTrue(self.image.is_file())

    def test_verified_archive_preserves_metadata_and_is_idempotent(self):
        self.verified()
        receipt = archive_batch(self.root, self.stage, True)
        self.assertEqual(receipt["local_cleanup_status"], "complete")
        self.assertFalse(self.image.exists())
        self.assertFalse(self.stage.exists())
        self.assertTrue((self.root / "reports/paper.json").exists())
        self.assertTrue((self.root / "metadata/week.json").exists())
        record = read_records(self.root / "images.jsonl")[0]
        self.assertEqual(record["archive"]["revision"], self.commit)
        self.assertTrue(record["archive"]["path_in_repo"].startswith("batches/batch-004/images/"))
        self.assertEqual(read_records(self.root / "pending_images.jsonl"), [])
        self.assertEqual(archive_batch(self.root, self.stage, True), receipt)
        audit = audit_collection(self.root)
        self.assertEqual(audit["integrity"], "ok")
        self.assertEqual(audit["archived_images"], 1)
        self.assertEqual(audit["missing_local_images"], [])

    def test_interrupted_cleanup_can_resume(self):
        self.verified()
        with patch("arxiv_figures.archive.shutil.rmtree", side_effect=OSError("fixture interruption")):
            with self.assertRaises(OSError):
                archive_batch(self.root, self.stage, True)
        receipt = archive_batch(self.root, self.stage, True)
        self.assertEqual(receipt["local_cleanup_status"], "complete")
        self.assertFalse(self.stage.exists())

    def test_source_cleanup_is_dry_run_and_keeps_unknown(self):
        completed = self.root / "sources/2607.12345v1.source"
        unknown = self.root / "sources/2607.12346v1.source"
        completed.write_bytes(b"cache")
        unknown.write_bytes(b"unknown")
        self.assertEqual(cleanup_sources(self.root)["files"], 1)
        self.assertTrue(completed.exists())
        cleanup_sources(self.root, True)
        self.assertFalse(completed.exists())
        self.assertTrue(unknown.exists())

    def test_gallery_escapes_caption_and_preserves_original(self):
        before = sha256(self.image)
        gallery = preview(self.root, 1)
        self.assertIn("&lt;script&gt;", gallery.read_text())
        self.assertEqual(sha256(self.image), before)
        self.assertTrue((self.root / "previews/sheet_01.jpg").exists())
