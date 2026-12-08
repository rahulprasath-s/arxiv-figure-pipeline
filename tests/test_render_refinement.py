import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import refine_image65_render as runner


class RenderRefinementTests(unittest.TestCase):
    def fixture(self, root):
        trial=root/'trial';inputs=root/'inputs';inputs.mkdir()
        parent=trial/'run-001/image_plus_description';parent.mkdir(parents=True)
        (trial/'inputs').mkdir()
        code='\\begin{document}old\\end{document}'
        (parent/'old.tex').write_text(code);(parent/'old.txt').write_text(code)
        row={'pilot_number':65,'image_id':'example'}
        record=dict(row,tex_file='old.tex',raw_text_file='old.txt',
                    tex_sha256=runner.base.sha256(code.encode()),
                    raw_text_sha256=runner.base.sha256(code.encode()))
        (parent/'65-example.json').write_text(json.dumps(record))
        (trial/'run-001/run_config.json').write_text('{}')
        (trial/'inputs/image65-description.json').write_text(json.dumps({'description':'A: 28.9%','image_id':'example'}))
        (inputs/'previous-render.png').write_bytes(b'render fixture')
        package={'row':row,'parent_tex_sha256':record['tex_sha256'],
                 'parent_config_sha256':runner.base.sha256(b'{}'),
                 'render_sha256':runner.base.sha256(b'render fixture'),
                 'description':'A: 28.9%','feedback':['Remove duplicate bars.']}
        (inputs/'feedback.json').write_text(json.dumps(package))
        return trial,inputs,package,code

    def test_valid_inputs_and_prompt_keep_target_separate_from_erroneous_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial,inputs,package,code=self.fixture(Path(tmp))
            before=runner.snapshot(trial)|runner.snapshot(inputs)
            actual,text,render=runner.load_inputs(inputs,trial)
            self.assertEqual(actual,package);self.assertEqual(text,code)
            prompt=runner.build_prompt(actual,text)
            for required in ['Image 1 is the ORIGINAL','Image 2 is the','Remove duplicate bars.',code,'A: 28.9%']:
                self.assertIn(required,prompt)
            self.assertEqual(before,runner.snapshot(trial)|runner.snapshot(inputs))

    def test_tampered_render_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial,inputs,_,_=self.fixture(Path(tmp))
            (inputs/'previous-render.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Render hash'):runner.load_inputs(inputs,trial)

    def test_changed_parent_program_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial,inputs,_,_=self.fixture(Path(tmp))
            (trial/'run-001/image_plus_description/old.tex').write_text('changed')
            with self.assertRaisesRegex(ValueError,'generation identity'):runner.load_inputs(inputs,trial)

    def test_changed_description_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial,inputs,_,_=self.fixture(Path(tmp))
            (trial/'inputs/image65-description.json').write_text(json.dumps({'image_id':'example','description':'A: 99%'}))
            with self.assertRaisesRegex(ValueError,'Description differs'):runner.load_inputs(inputs,trial)

    def test_check_only_refuses_existing_output_before_loading_processor(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);trial,inputs,_,_=self.fixture(root)
            out=root/'out';out.mkdir();(out/'keep').write_text('preserve')
            args=SimpleNamespace(trial=trial,inputs=inputs,raw=root/'raw',model=root/'model',
                                 output=out,derived=None,check_only=True,max_new_tokens=4096)
            with self.assertRaisesRegex(ValueError,'NEW output'):runner.run(args)
            self.assertEqual((out/'keep').read_text(),'preserve')


if __name__=='__main__':unittest.main()
