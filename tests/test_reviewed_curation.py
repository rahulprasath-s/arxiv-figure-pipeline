import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

from PIL import Image

SPEC = importlib.util.spec_from_file_location('reviewed_curation', Path(__file__).parents[1] / 'scripts/apply_reviewed_curation.py')
curation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(curation)


class ReviewedCurationTests(unittest.TestCase):
    def fixture(self, root):
        raw = root / 'raw'; raw.mkdir()
        crop = root / 'crops'; crop.mkdir()
        metadata = []
        for ident in ('a', 'b', 'c'):
            Image.new('RGB', (8, 8), 'white').save(raw / f'{ident}.png')
            metadata.append(dict(image_id=ident, file_name=f'{ident}.png'))
        proposals = [dict(r, decision='keep_candidate') for r in metadata]
        return raw, crop, metadata, proposals

    def test_suitability_keep_does_not_override_reviewed_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, crops, metadata, proposals = self.fixture(Path(tmp))
            before = (raw / 'a.png').read_bytes()
            rows = curation.combine(proposals, metadata, [{'image_id': 'a', 'decision': 'keep'}],
                [{'image_id': 'a', 'file_name': 'a.png', 'reason': 'reviewed_duplicate', 'keep_image_id': 'b'}],
                [], [], raw, crops)
            self.assertEqual(rows[0]['decision'], 'exclude_candidate')
            self.assertEqual(rows[0]['model_decision'], 'keep_candidate')
            self.assertEqual(rows[0]['manual_label']['decision'], 'keep')
            self.assertEqual((raw / 'a.png').read_bytes(), before)
            self.assertNotIn('model_decision', proposals[0])

    def test_conflicting_manual_suitability_decisions_require_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, crops, metadata, proposals = self.fixture(Path(tmp))
            rows = curation.combine(proposals, metadata, [{'image_id': 'a', 'decision': 'keep'}],
                [{'image_id': 'a', 'file_name': 'a.png', 'reason': 'reviewed_unsuitable'}],
                [], [], raw, crops)
            self.assertEqual(rows[0]['decision'], 'needs_review')
            self.assertEqual(rows[0]['decision_source'], 'review_conflict')

    def test_crop_replaces_parent_and_corrupt_derivative_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, crops, metadata, proposals = self.fixture(Path(tmp))
            image = Image.new('RGB', (4, 8), 'white')
            ident = hashlib.sha256(b'4x8:RGB:' + image.tobytes()).hexdigest()
            image.save(crops / 'chart.png')
            dispositions = [dict(parent_image_id='a', derived_image_id=ident,
                                 parent_training_disposition='replace_with_crop', recipe_id='reviewed')]
            crop_rows = [dict(image_id=ident, file_name='chart.png', parent_image_id='a',
                             recipe_id='reviewed', width=4, height=8,
                             review_status='user_selected_chart_crop', caption=None, tikz_code=None)]
            rows = curation.combine(proposals, metadata, [], [], dispositions, crop_rows, raw, crops)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]['decision'], 'exclude_candidate')
            self.assertEqual(rows[-1]['decision'], 'keep_candidate')
            self.assertIsNone(rows[-1]['caption'])
            Image.new('RGB', (4, 8), 'black').save(crops / 'chart.png')
            with self.assertRaises(ValueError):
                curation.combine(proposals, metadata, [], [], dispositions, crop_rows, raw, crops)


if __name__ == '__main__':
    unittest.main()
