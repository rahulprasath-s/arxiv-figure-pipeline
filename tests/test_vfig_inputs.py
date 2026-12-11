import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import vfig_inputs as v


class VfigInputTests(unittest.TestCase):
    def test_exact_cases_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'manifest.jsonl'
            rows = [{'pilot_number': n, 'image_id': f'{n:064x}', 'image_origin': 'raw'} for n in v.CASES]
            path.write_text('\n'.join(json.dumps(r) for r in rows))
            self.assertEqual(len(v.load_cases(path)[0]), 5)
            path.write_text('\n'.join(json.dumps(r) for r in rows + rows[:1]))
            with self.assertRaises(ValueError):
                v.load_cases(path)

    def test_model_requires_complete_safe_shard_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / 'download_revision.txt').write_text('a' * 40)
            (model / 'config.json').write_text(json.dumps({'model_type': 'qwen3_vl', 'architectures': ['Qwen3VLForConditionalGeneration']}))
            index = model / 'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map': {'a': 'weights.safetensors'}}))
            with self.assertRaises(ValueError):
                v.verify_model(model)
            (model / 'weights.safetensors').write_bytes(b'fixture')
            self.assertEqual(v.verify_model(model)['shards_present'], 1)
            index.write_text(json.dumps({'weight_map': {'a': '../weights.safetensors'}}))
            with self.assertRaises(ValueError):
                v.verify_model(model)

    def test_pixel_hash_and_path_escape(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            (raw / 'images').mkdir()
            im = Image.new('RGB', (3, 2), 'red')
            im.save(raw / 'images/fixture.png')
            row = {'file_name': 'fixture.png', 'width': 3, 'height': 2,
                   'image_id': v.sha256(b'3x2:RGB:' + im.tobytes())}
            self.assertEqual(v.original_image(raw, row).size, (3, 2))
            row['image_id'] = '0' * 64
            with self.assertRaises(ValueError):
                v.original_image(raw, row)
            row['file_name'] = '../outside.png'
            with self.assertRaises(ValueError):
                v.original_image(raw, row)

    def test_generated_artifacts_stay_outside_repository(self):
        with self.assertRaises(ValueError):
            v.outside_repository(Path(__file__).resolve().parents[1] / 'models')
