from contextlib import closing, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from arxiv_figures.common import read_records, write_records
from arxiv_figures.curation import initialize
from arxiv_figures.labels import update_labels
from arxiv_figures.sample import select, download_sample
from arxiv_figures.recovery import retry_delay, wait_for_retry, recover


def candidates():
    return [{'pixel_sha256': f'{i:064x}', 'versioned_id': f'2607.{i:05d}v1',
             'storage_status': 'archived', 'archive': {
                 'batch_id': f'batch-{1 + i // 4:03d}', 'repo_id': 'user/private',
                 'revision': 'a' * 40, 'path_in_repo': f'images/{i:064x}.png'}}
            for i in range(8)]


class CurationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sample = self.root / 'sample.jsonl'
        write_records(self.sample, candidates())

    def test_freeze_is_metadata_only_and_does_not_overwrite(self):
        with closing(sqlite3.connect(self.root / 'collection.sqlite3')) as db, db:
            db.execute('CREATE TABLE images(hash TEXT PRIMARY KEY,record TEXT)')
            for record in candidates():
                db.execute('INSERT INTO images VALUES (?,?)', (record['pixel_sha256'], json.dumps(record)))
        output = self.root / 'curation/candidates.jsonl'
        self.assertEqual(initialize(self.root, output), 8)
        self.assertEqual(read_records(output)[0]['curation']['decision'], 'pending')
        self.assertFalse(list(self.root.rglob('*.png')))
        with self.assertRaises(FileExistsError):
            initialize(self.root, output)
        with closing(sqlite3.connect(self.root / 'collection.sqlite3')) as db:
            self.assertNotIn('curation', json.loads(db.execute('SELECT record FROM images LIMIT 1').fetchone()[0]))

    def test_freeze_rejects_unarchived_candidates(self):
        with closing(sqlite3.connect(self.root / 'collection.sqlite3')) as db, db:
            db.execute('CREATE TABLE images(hash TEXT PRIMARY KEY,record TEXT)')
            db.execute('INSERT INTO images VALUES (?,?)', ('id', json.dumps({'storage_status': 'local'})))
        with self.assertRaises(ValueError):
            initialize(self.root, self.root / 'output.jsonl')
        self.assertFalse((self.root / 'output.jsonl').exists())

    def test_labels_merge_without_losing_flags_or_other_decisions(self):
        labels = self.root / 'labels.jsonl'
        update_labels(self.sample, labels, {'1': {'decision': 'keep', 'flags': ['challenging_3d_plot']}})
        update_labels(self.sample, labels, {'2': {'decision': 'exclude', 'reasons': ['photograph']}})
        result = update_labels(self.sample, labels, {'1': {'decision': 'keep'}})
        self.assertEqual(result, {'keep': 1, 'exclude': 1, 'needs_review': 0})
        self.assertEqual(read_records(labels)[0]['flags'], ['challenging_3d_plot'])

    def test_changed_numbering_or_invalid_input_never_overwrites_labels(self):
        labels = self.root / 'labels.jsonl'
        update_labels(self.sample, labels, {'1': {'decision': 'keep'}})
        before = labels.read_bytes()
        with self.assertRaises(ValueError):
            update_labels(self.sample, labels, {'99': {'decision': 'keep'}})
        self.assertEqual(labels.read_bytes(), before)
        write_records(self.sample, list(reversed(candidates())))
        with self.assertRaises(ValueError):
            update_labels(self.sample, labels, {'1': {'decision': 'exclude'}})
        self.assertEqual(labels.read_bytes(), before)

    def test_sampling_balances_batches_and_is_input_order_independent(self):
        first = select(candidates(), per_batch=2)
        second = select(list(reversed(candidates())), per_batch=2)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertEqual(len({r['versioned_id'] for r in first}), 4)
        with self.assertRaises(ValueError):
            select(candidates(), per_batch=5)

    def test_downloads_are_revision_pinned_and_existing_sample_is_reused(self):
        calls = []
        with patch('arxiv_figures.sample.preview', return_value='gallery'), redirect_stdout(io.StringIO()):
            output = self.root / 'review'
            download_sample(self.sample, output, per_batch=1, downloader=lambda **kwargs: calls.append(kwargs))
            initial = read_records(output / 'selection.jsonl')
            download_sample(self.sample, output, per_batch=2, seed=99, downloader=lambda **kwargs: calls.append(kwargs))
        self.assertEqual(read_records(output / 'selection.jsonl'), initial)
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(call['revision'] == 'a' * 40 for call in calls))

    def test_retry_deadlines_use_server_date_and_retry_after(self):
        self.assertEqual(retry_delay({'date': 'Tue, 01 Dec 2026 00:00:00 GMT',
                                     'retry-after': '60'}, now=1796083230), 40)
        self.assertEqual(retry_delay({'retry-after': '60'}, now=100), 70)
        self.assertEqual(retry_delay({'Retry-After': 'Tue, 01 Dec 2026 00:01:00 GMT'}, now=1796083230), 40)

    def test_sleep_intervals_never_exceed_thirty_seconds(self):
        calls = []
        wait_for_retry(65, sleep=calls.append)
        self.assertEqual(calls, [30, 30, 5])

    def test_recovery_records_success_after_loader_checks(self):
        receipt = {'repo_id': 'user/private', 'revision': 'a' * 40, 'image_count': 8}
        with patch('arxiv_figures.recovery.apply', return_value=receipt), patch('arxiv_figures.recovery.check_loader', return_value={'loader_rows_verified': 8, 'unique_image_ids': 8}), redirect_stdout(io.StringIO()):
            recover(self.root)
        self.assertEqual(json.loads((self.root / 'background-status.json').read_text())['status'], 'complete')
        self.assertTrue((self.root / 'dataset-loader-verification.json').exists())

    def test_bad_loader_count_never_reports_success(self):
        receipt = {'repo_id': 'user/private', 'revision': 'a' * 40, 'image_count': 8}
        with patch('arxiv_figures.recovery.apply', return_value=receipt), patch('arxiv_figures.recovery.check_loader', return_value={'loader_rows_verified': 7, 'unique_image_ids': 7}), redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                recover(self.root)
        self.assertEqual(json.loads((self.root / 'background-status.json').read_text())['status'], 'failed')
        self.assertFalse((self.root / 'dataset-loader-verification.json').exists())
