import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import generate_image65_qwen27b as runner


class QwenGenerationTests(unittest.TestCase):
    def fixture(self,root):
        (root/'inputs').mkdir();(root/'run-001').mkdir()
        package={'row':{'pilot_number':65,'image_id':'image','width':998,'height':347},
                 'image_id':'image','description':'Three bars: 28.9%, 44.1%, 60.0%.',
                 'description_sha256':runner.base.sha256(b'Three bars: 28.9%, 44.1%, 60.0%.')}
        path=root/'inputs/image65-description.json';path.write_text(json.dumps(package))
        (root/'run-001/run_config.json').write_text(json.dumps({'description_package_sha256':runner.base.sha256(path.read_bytes())}))
        return package,path

    def test_reuses_description_without_previous_code_or_model_task_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);package,_=self.fixture(root);before=runner.snapshot(root)
            actual=runner.load_package(root);self.assertEqual(actual,package)
            prompt=runner.make_prompt(actual)
            self.assertIn(package['description'],prompt);self.assertIn('998 x 347',prompt)
            self.assertNotIn('<TASK_RECONSTRUCTION>',prompt);self.assertNotIn('\\addplot',prompt)
            self.assertEqual(before,runner.snapshot(root))

    def test_changed_description_cannot_silently_change_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);package,path=self.fixture(root)
            package['description']='changed';path.write_text(json.dumps(package))
            with self.assertRaisesRegex(ValueError,'Description hash'):runner.load_package(root)
            package['description_sha256']=runner.base.sha256(b'changed');path.write_text(json.dumps(package))
            with self.assertRaisesRegex(ValueError,'differs from EdiTikZ'):runner.load_package(root)

    def test_memory_guard_rejects_small_or_busy_gpus(self):
        for total,free in [(40,39),(48,47),(80,60)]:
            with self.assertRaises(RuntimeError):runner.require_gpu_memory(total*2**30,free*2**30)
        runner.require_gpu_memory(80*2**30,70*2**30)
        runner.require_gpu_memory(96*2**30,90*2**30)

    def test_pin_and_all_shards_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'Qwen3.5-27B';model.mkdir()
            pin=root/'Qwen3.5-27B.revision.json'
            pin.write_text(json.dumps({'model_id':runner.MODEL_ID,'revision':runner.REVISION}))
            (model/'config.json').write_text(json.dumps({'architectures':['Qwen3_5ForConditionalGeneration']}))
            weights={str(n):f'model-{n}.safetensors' for n in range(11)}
            (model/'model.safetensors.index.json').write_text(json.dumps({'weight_map':weights}))
            for name in weights.values():(model/name).write_bytes(b'test')
            runner.verify_model(model)
            (model/'model-0.safetensors').unlink()
            with self.assertRaisesRegex(ValueError,'Missing'):runner.verify_model(model)
            pin.write_text(json.dumps({'model_id':runner.MODEL_ID,'revision':'a'*40}))
            with self.assertRaisesRegex(ValueError,'pin'):runner.verify_model(model)


if __name__=='__main__':unittest.main()
