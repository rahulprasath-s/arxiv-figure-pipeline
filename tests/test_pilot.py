import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from arxiv_figures.pilot import create_manifest


class PilotTests(unittest.TestCase):
    def test_original_date_filter_and_v1_manifest(self):
        class Client:
            def results(self, search):
                self.query = search.query
                return iter([SimpleNamespace(
                    get_short_id=lambda: "2607.12345v3", title="fixture",
                    published=dt.datetime(2026, 7, 2, tzinfo=dt.timezone.utc), categories=["cs.LG"])])
        client = Client()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pilot.json"
            self.assertEqual(create_manifest(path, dt.date(2026, 7, 1), dt.date(2026, 11, 28), client=client), 1)
            record = json.loads(path.read_text())[0]
        self.assertEqual(record["versioned_id"], "2607.12345v1")
        self.assertEqual(record["screening_status"], "not_checked")
        self.assertEqual(client.query, "submittedDate:[202607010000 TO 202611282359]")

    def test_bad_dates_fail_before_request(self):
        with self.assertRaises(ValueError):
            create_manifest(Path("unused.json"), dt.date(2026, 11, 28), dt.date(2026, 7, 1))
