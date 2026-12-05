import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image

SPEC = importlib.util.spec_from_file_location('editikz_curated', Path(__file__).parents[1] / 'scripts/run_editikz_curated.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class EditikzCuratedTests(unittest.TestCase):
    def candidates(self, count=150):
        return [dict(image_id=f'{i:064x}', file_name=f'{i}.png', paper_id=f'paper-{i}',
                     image_origin='raw', decision='keep_candidate',
                     source_metadata=dict(width=10, height=8)) for i in range(count)]

    def test_selects_100_distinct_papers_and_components_outside_old_pilot(self):
        rows = self.candidates()
        rows[1]['paper_id'] = rows[0]['paper_id']
        pairs = [{'image_id_a': rows[2]['image_id'], 'image_id_b': 'bridge'},
                 {'image_id_a': 'bridge', 'image_id_b': rows[3]['image_id']}]
        excluded = [dict(image_id='old', paper_id=rows[4]['paper_id'])]
        selected = runner.select_sample(rows, pairs, excluded)
        self.assertEqual(len(selected), 100)
        self.assertEqual(len({r['paper_id'] for r in selected}), 100)
        self.assertNotIn(rows[4]['paper_id'], {r['paper_id'] for r in selected})
        ids = {r['image_id'] for r in selected}
        self.assertFalse({rows[2]['image_id'], rows[3]['image_id']}.issubset(ids))
        self.assertEqual(selected, runner.select_sample(list(reversed(rows)), pairs, excluded))
        self.assertTrue(all(r['selection_status'] == 'curated_candidate_sample' for r in selected))
        self.assertIn('<TASK_RECONSTRUCTION>', runner.PROMPT)

    def test_derived_crop_uses_separate_root_and_checks_pixel_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); raw = root / 'raw'; derived = root / 'derived'
            (derived / 'images').mkdir(parents=True)
            image = Image.new('RGB', (10, 8), 'red')
            ident = hashlib.sha256(b'10x8:RGB:' + image.tobytes()).hexdigest()
            image.save(derived / 'images/crop.png')
            row = dict(image_id=ident, image_origin='derived_crop', file_name='crop.png',
                       width=10, height=8, pilot_number=1)
            before = (derived / 'images/crop.png').read_bytes()
            self.assertEqual(runner.load_original(raw, row, derived).size, (448, 448))
            self.assertEqual((derived / 'images/crop.png').read_bytes(), before)
            with self.assertRaises(ValueError):
                runner.source_path(raw, row)
            row['image_id'] = 'f' * 64
            with self.assertRaises(ValueError):
                runner.load_original(raw, row, derived)
            row['file_name'] = '../escape.png'
            with self.assertRaises(ValueError):
                runner.source_path(raw, row, derived)

    def test_corrupt_checkpoint_artifacts_are_not_counted_as_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp); row = dict(image_id='a' * 64, pilot_number=1)
            record = dict(row, tex_file='code.tex', raw_text_file='raw.txt',
                          tex_sha256=runner.sha256(b'tex'), raw_text_sha256=runner.sha256(b'raw'),
                          token_limit_reached=False, complete_document_markers=True)
            (output / 'code.tex').write_text('tex'); (output / 'raw.txt').write_text('raw')
            path = output / ('01-' + row['image_id'] + '.json')
            path.write_text(json.dumps(record))
            self.assertIsNotNone(runner.verified_record(output, row))
            (output / 'code.tex').write_text('tampered')
            with contextlib.redirect_stdout(io.StringIO()):
                summary = runner.export_results([row], output)
            self.assertEqual(summary['saved_generations'], 0)
            self.assertFalse(summary['complete'])
            path.write_text('broken JSON')
            self.assertIsNone(runner.verified_record(output, row))

    def test_select_only_is_idempotent_and_records_input_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidates = root / 'candidates.jsonl'; pairs = root / 'pairs.jsonl'; old = root / 'old.jsonl'
            candidates.write_text(''.join(json.dumps(r) + '\n' for r in self.candidates()))
            pairs.write_text(''); old.write_text('')
            args = SimpleNamespace(candidates=candidates, duplicate_pairs=pairs, exclude_manifest=old,
                                   sample_size=100, seed=42, manifest=root/'pilot/manifest.jsonl',
                                   raw=root/'raw', model=root/'model', derived=None, select_only=True)
            with contextlib.redirect_stdout(io.StringIO()):
                runner.run(args)
                before = args.manifest.read_bytes()
                runner.run(args)
            self.assertEqual(args.manifest.read_bytes(), before)
            rows, digest = runner.load_manifest(args.manifest)
            self.assertEqual(len(rows), 100)
            self.assertEqual(rows[0]['selection_inputs']['candidates']['sha256'], runner.sha256(candidates.read_bytes()))
            self.assertEqual(digest, runner.sha256(before))
            rows[0]['selection_status'] = 'accepted_training_pair'
            args.manifest.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            with self.assertRaises(ValueError):
                runner.load_manifest(args.manifest)

    def test_non_keep_and_insufficient_samples_are_rejected(self):
        rows = self.candidates(3)
        with self.assertRaises(ValueError):
            runner.select_sample(rows, [], [], count=100)
        rows[0]['decision'] = 'exclude_candidate'
        with self.assertRaises(ValueError):
            runner.select_sample(rows, [], [], count=3)


if __name__ == '__main__':
    unittest.main()
