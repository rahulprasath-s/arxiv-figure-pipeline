import contextlib
import datetime as dt
import io
import json
import sqlite3
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import arxiv
from PIL import Image, ImageDraw
from arxiv_figures import collector as c


def source_archive(path, files):
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_literal_figure_and_nested_caption(self):
        path = self.root / "source"
        source_archive(path, {"main.tex": br"\begin{figure}\includegraphics[width=2cm]{images/a.png}\caption{A {nested} caption}\end{figure}", "images/a.png": b"fixture"})
        report, assets = c.inspect_source(path)
        self.assertEqual(report["status"], "screened_no_tikz_indicators")
        self.assertEqual(assets[0][0]["caption_tex"], "A {nested} caption")

    def test_package_import_excludes_entire_paper(self):
        path = self.root / "source"
        source_archive(path, {"main.tex": b"text", "paper.sty": br"\usepackage{tikz}"})
        report, assets = c.inspect_source(path)
        self.assertEqual(report["status"], "excluded_tikz_indicators")
        self.assertFalse(assets)

    def test_missing_macro_asset_stays_unresolved(self):
        path = self.root / "source"
        source_archive(path, {"main.tex": br"\begin{figure}\includegraphics{\fig}\end{figure}"})
        report, assets = c.inspect_source(path)
        self.assertFalse(assets)
        self.assertEqual(len(report["unresolved_references"]), 1)

    def test_unsafe_member_rejected_without_extraction(self):
        path = self.root / "source"
        source_archive(path, {"../escape.tex": b"bad"})
        with self.assertRaises(ValueError):
            c.inspect_source(path)
        self.assertFalse((self.root.parent / "escape.tex").exists())

    def test_exact_png_budget_and_replacement(self):
        image = Image.new("RGB", (400, 300), "white")
        ImageDraw.Draw(image).line((1, 1, 300, 200), fill="blue", width=4)
        data, size = c.encode_image_with_budget(image, 0, None)
        self.assertEqual(size, len(data))
        self.assertEqual(c.encode_image_with_budget(image, size, size, size)[1], size)
        with self.assertRaises(c.ImageBudgetReached):
            c.encode_image_with_budget(image, 0, size - 1)

    def test_disk_guard(self):
        with patch.object(c.shutil, "disk_usage", return_value=SimpleNamespace(free=1024)):
            with self.assertRaises(c.LowDiskSpace):
                c.ensure_free_space(self.root)

    def test_archived_records_remain_deduplicatable_but_not_pending(self):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        database.execute("CREATE TABLE images(record TEXT)")
        for record in [{"storage_status": "archived", "archive": {"revision": "fixed"}}, {"storage_status": "local"}, {}]:
            database.execute("INSERT INTO images VALUES (?)", (json.dumps(record),))
        c.export_manifest(database, self.root)
        self.assertEqual(len((self.root / "images.jsonl").read_text().splitlines()), 3)
        self.assertEqual(len((self.root / "pending_images.jsonl").read_text().splitlines()), 2)

    def test_metadata_split_and_complete_cache_reuse(self):
        start = dt.datetime(2026, 9, 23, tzinfo=dt.timezone.utc)
        end = start + dt.timedelta(minutes=1)
        calls = []
        class Client:
            def results(self, search):
                low, high = search.query.split("[")[1].rstrip("]").split(" TO ")
                calls.append((low, high))
                records = []
                for index in range(1000):
                    date = start if index < 500 else end
                    if low <= date.strftime("%Y%m%d%H%M") <= high:
                        records.append(SimpleNamespace(get_short_id=lambda i=index: f"2609.{i:05d}v2", published=date, title="fixture", categories=[]))
                return iter(records[:search.max_results])
        with patch.object(c, "ensure_free_space"), contextlib.redirect_stdout(io.StringIO()):
            first = c.fetch_metadata_window(Client(), self.root, start, end)
            second = c.fetch_metadata_window(Client(), self.root, start, end)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 1000)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(r["versioned_id"].endswith("v1") for r in first))

    def test_terminal_api_failure_does_not_cache_incomplete_window(self):
        date = dt.datetime(2026, 9, 23, tzinfo=dt.timezone.utc)
        class Client:
            def results(self, search):
                raise arxiv.HTTPError("https://example.invalid", 3, 500)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            c.fetch_metadata_window(Client(), self.root, date, date)
        self.assertFalse(list(self.root.glob("*.json")))
