import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).parents[1] / 'scripts'
sys.path.insert(0,str(SCRIPTS))
try:
    SPEC = importlib.util.spec_from_file_location('editikz_vllm_benchmark', SCRIPTS/'benchmark_editikz_vllm.py')
    benchmark = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


class EditikzVllmTests(unittest.TestCase):
    def test_selects_verified_balanced_cases_without_modifying_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp); rows = []
            for i in range(10):
                row = dict(image_id=f'{i:064x}',pilot_number=i+1)
                rows.append(row)
                name = f'{i+1:02d}-{row["image_id"]}'
                record = dict(row,tex_file=name+'.tex',raw_text_file=name+'.txt',
                              tex_sha256=benchmark.baseline.sha256(b'tex'),
                              raw_text_sha256=benchmark.baseline.sha256(b'raw'),token_limit_reached=i<5)
                (reference/record['tex_file']).write_text('tex')
                (reference/record['raw_text_file']).write_text('raw')
                (reference/(name+'.json')).write_text(json.dumps(record))
            before = {p.name:p.read_bytes() for p in reference.iterdir()}
            cases = benchmark.select_cases(rows,reference,8)
            self.assertEqual(len(cases),8)
            self.assertEqual(sum(r['token_limit_reached'] for _,r in cases),4)
            self.assertEqual(cases,benchmark.select_cases(list(reversed(rows)),reference,8))
            self.assertEqual(before,{p.name:p.read_bytes() for p in reference.iterdir()})
            (reference/cases[0][1]['tex_file']).write_text('corrupted')
            with self.assertRaises(ValueError):
                benchmark.select_cases(rows,reference,10)

    def test_different_task_revision_or_budget_rejected(self):
        config = dict(model_id=benchmark.baseline.EXPECTED_MODEL_ID, model_revision='a'*40,
                      manifest_sha256='manifest',prompt=benchmark.baseline.PROMPT,image_size=[448,448],
                      image_resize='bicubic',base_seed=42,
                      generation=dict(max_new_tokens=4096,do_sample=True,temperature=.2,top_p=.9,
                                      top_k=50,repetition_penalty=1.,use_cache=True))
        benchmark.validate_reference(config,'a'*40,'manifest')
        with self.assertRaises(ValueError):
            benchmark.validate_reference(config,'b'*40,'manifest')
        with self.assertRaises(ValueError):
            benchmark.validate_reference(dict(config,prompt='<TASK_EDITING>'),'a'*40,'manifest')
        changed = dict(config,generation=dict(config['generation'],max_new_tokens=8192))
        with self.assertRaises(ValueError):
            benchmark.validate_reference(changed,'a'*40,'manifest')


if __name__ == '__main__':
    unittest.main()
