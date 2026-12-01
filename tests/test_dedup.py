from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
from arxiv_figures.common import read_records, write_records
from arxiv_figures.dedup import fingerprint, run, select_pilot, similar_pairs


class DedupPilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.records, self.payloads = [], {}
        for batch in range(2):
            for paper in range(2):
                for variant in range(2):
                    number = batch * 4 + paper * 2 + variant
                    image = Image.new('RGB', (400, 300), 'white')
                    ImageDraw.Draw(image).line((20, 20 + number * 10, 350, 240), fill=(20 * number, 40, 100), width=4)
                    digest = hashlib.sha256(b'400x300:RGB:' + image.tobytes()).hexdigest()
                    stream = io.BytesIO()
                    image.save(stream, format='PNG')
                    self.payloads[digest] = stream.getvalue()
                    self.records.append({'pixel_sha256': digest, 'versioned_id': f'2607.{batch * 2 + paper:05d}v1',
                                         'caption_tex': '<script>fixture</script>', 'archive': {
                                             'repo_id': 'user/private', 'revision': 'a' * 40,
                                             'batch_id': f'batch-{batch + 1:03d}',
                                             'path_in_repo': f'images/{digest}.png'}})
        self.manifest = self.root / 'candidates.jsonl'
        write_records(self.manifest, self.records)
        self.calls = []

    def downloader(self, **kwargs):
        self.calls.append(kwargs)
        path = Path(kwargs['local_dir']) / kwargs['filename']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.payloads[path.stem])
        return str(path)

    def test_selection_retains_review_seeds_and_paper_variants(self):
        seeds = [self.records[0]]
        selected = select_pilot(self.records, seeds, per_batch=2, max_per_paper=2)
        self.assertIn(self.records[0], selected)
        self.assertIn(self.records[1], selected)
        self.assertEqual(len(selected), 4)
        self.assertEqual(selected, select_pilot(list(reversed(self.records)), seeds, 2, 2))

    def test_selection_refuses_impossible_quotas(self):
        with self.assertRaises(ValueError):
            select_pilot(self.records, per_batch=5, max_per_paper=2)

    def test_hamming_candidates_are_not_exclusion_labels(self):
        features = [{'image_id': 'one', 'phash': '0000000000000000', 'dhash': '0', 'width': 10, 'height': 10},
                    {'image_id': 'two', 'phash': '0000000000000001', 'dhash': '3', 'width': 20, 'height': 10}]
        pair = similar_pairs(features, max_distance=1)[0]
        self.assertEqual(pair['phash_distance'], 1)
        self.assertEqual(pair['dhash_distance'], 2)
        self.assertNotIn('decision', pair)
        self.assertEqual(similar_pairs(features, max_distance=0), [])

    def test_fingerprints_verify_pixels_and_generate_only_thumbnail(self):
        record = self.records[0]
        original = self.root / 'input.png'
        original.write_bytes(self.payloads[record['pixel_sha256']])
        thumbnail = self.root / 'thumbnail.jpg'
        result = fingerprint(original, record['pixel_sha256'], thumbnail)
        self.assertEqual(len(result['phash']), 16)
        self.assertEqual(len(result['dhash']), 16)
        with Image.open(thumbnail) as image:
            self.assertLessEqual(max(image.size), 600)
        with self.assertRaises(ValueError):
            fingerprint(original, '0' * 64, thumbnail)

    def test_pilot_cleans_temporary_originals_and_resumes_without_downloads(self):
        output = self.root / 'pilot'
        before = self.manifest.read_bytes()
        with redirect_stdout(io.StringIO()):
            summary = run(self.manifest, output, per_batch=2, max_per_paper=2, downloader=self.downloader)
            self.assertEqual(len(self.calls), 4)
            run(self.manifest, output, per_batch=2, max_per_paper=2, max_distance=16, downloader=self.downloader)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(summary['fingerprinted_images'], 4)
        self.assertEqual(summary['automatic_exclusions'], 0)
        self.assertFalse(list(output.rglob('*.png')))
        self.assertFalse(list(output.glob('single-image-*')))
        self.assertEqual(self.manifest.read_bytes(), before)
        self.assertTrue(all(call['revision'] == 'a' * 40 for call in self.calls))
        self.assertIn('similarity candidates', (output / 'pairs.html').read_text())
        self.assertNotIn('<script>fixture</script>', (output / 'pairs.html').read_text())
        with self.assertRaises(ValueError):
            run(self.manifest, output, per_batch=3, downloader=self.downloader)

    def test_existing_review_original_is_reused_and_preserved(self):
        review = self.root / 'review'
        review.mkdir()
        record = self.records[0]
        path = review / 'seed.png'
        path.write_bytes(self.payloads[record['pixel_sha256']])
        write_records(review / 'images.jsonl', [{**record, 'image_file': 'seed.png'}])
        before = path.read_bytes()
        with redirect_stdout(io.StringIO()):
            run(self.manifest, self.root / 'pilot', review_sample=review, per_batch=2,
                max_per_paper=2, downloader=self.downloader)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(path.read_bytes(), before)

    def test_corrupt_download_is_not_fingerprinted_or_auto_excluded(self):
        def corrupt(**kwargs):
            path = Path(kwargs['local_dir']) / kwargs['filename']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'not an image')
            return str(path)
        with redirect_stdout(io.StringIO()):
            summary = run(self.manifest, self.root / 'pilot', per_batch=1, downloader=corrupt)
        self.assertEqual(summary['fingerprinted_images'], 0)
        self.assertEqual(summary['failed_images'], 2)
        self.assertEqual(summary['automatic_exclusions'], 0)
        self.assertFalse(list((self.root / 'pilot').glob('single-image-*')))
