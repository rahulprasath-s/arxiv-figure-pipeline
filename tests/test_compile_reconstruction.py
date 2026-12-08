import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).parents[1] / 'scripts'
sys.path.insert(0,str(SCRIPTS))
try:
    SPEC=importlib.util.spec_from_file_location('compile_batch',SCRIPTS/'compile_reconstruction_batch.py')
    compiler=importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(compiler)
finally:
    sys.path.pop(0)


class CompileReconstructionTests(unittest.TestCase):
    def fixture(self,root):
        rows=[]
        for n in (1,2):
            name=f'{n}.tex';(root/name).write_text('unchanged source')
            rows.append(dict(image_id=str(n),pilot_number=n,tex_file=name,
                             tex_sha256=compiler.sha256(b'unchanged source')))
        (root/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return rows

    def test_requires_exact_coverage_and_original_code_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            self.assertEqual(len(compiler.load_records(root,2)[0]),2)
            with self.assertRaises(ValueError):compiler.load_records(root,100)
            (root/'1.tex').write_text('silently repaired source')
            with self.assertRaises(ValueError):compiler.load_records(root,2)

    def test_rejects_repeated_ids_and_external_source_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=self.fixture(root)
            rows[1]['image_id']=rows[0]['image_id']
            (root/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):compiler.load_records(root,2)
            rows[1]['image_id']='2';rows[1]['tex_file']='../outside.tex'
            (root/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):compiler.load_records(root,2)


if __name__=='__main__':unittest.main()
