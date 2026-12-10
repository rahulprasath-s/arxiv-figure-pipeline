import json
from pathlib import Path
import tempfile
import unittest
from qwen_feedback_fixture import fixture,simulate,generator
import refine_qwen27b_render as runner


class QwenRenderFeedbackTests(unittest.TestCase):
    def test_two_views_are_passed_in_order_with_native_aspect_ratios(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=fixture(Path(tmp),visual=True);case.args.check_only=False
            captured=simulate(runner,case.args)
            self.assertTrue(captured['engine']['enforce_eager'])
            self.assertEqual(captured['engine']['limit_mm_per_prompt'],{'image':2})
            self.assertEqual([im.size for im in captured['processor_images']],[(2,2),(4,3)])
            self.assertEqual([im.size for im in captured['requests'][0]['multi_modal_data']['image']],[(2,2),(4,3)])
            content=captured['messages'][0]['content']
            self.assertEqual(content[0]['text'],'Image 1: original target.')
            self.assertEqual(content[2]['text'],'Image 2: previous erroneous render.')
            record=json.loads((case.args.output/'results.jsonl').read_text())
            self.assertEqual(record['render_sha256'],case.feedback['render_sha256'])
            self.assertFalse(record['training_pair_accepted'])
            for path,digest in case.before.items():self.assertEqual(generator.base.sha256(Path(path).read_bytes()),digest)

    def test_tampered_render_or_wrong_parent_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=fixture(Path(tmp),visual=True);a=case.args
            for field,value in [('source_sha256','bad'),('reference_config_sha256','bad'),('render_sha256','bad'),('status','compilation_failed')]:
                a.feedback.write_text(json.dumps(dict(case.feedback,**{field:value})))
                with self.assertRaises(ValueError):runner.load_feedback(a.trial,a.reference,a.feedback,a.render)
            a.feedback.write_text(json.dumps(case.feedback));a.render.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'render hash'):runner.load_feedback(a.trial,a.reference,a.feedback,a.render)

    def test_preflight_preserves_inputs_and_never_initializes_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=fixture(Path(tmp),visual=True);captured=simulate(runner,case.args)
            self.assertNotIn('engine',captured);self.assertFalse(case.args.output.exists())
            for path,digest in case.before.items():self.assertEqual(generator.base.sha256(Path(path).read_bytes()),digest)

    def test_render_dimensions_and_protected_folder_checked_before_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=fixture(Path(tmp),visual=True);case.args.protect=[Path(tmp)/'missing']
            with self.assertRaisesRegex(ValueError,'protected'):runner.run(case.args)
            case.args.protect=[]
            case.args.feedback.write_text(json.dumps(dict(case.feedback,render_dimensions=[99,99])))
            with self.assertRaisesRegex(ValueError,'dimensions'):simulate(runner,case.args)
            self.assertFalse(case.args.output.exists())

    def test_prompt_retains_description_code_and_reviewed_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=fixture(Path(tmp),visual=True);a=case.args
            package,old,feedback,code=runner.load_feedback(a.trial,a.reference,a.feedback,a.render)
            prompt=runner.make_prompt(package,code,feedback)
            for item in [package['description'],code,*feedback['feedback']]:self.assertIn(item,prompt)
            self.assertIn('IMAGE 1 is the ORIGINAL TARGET',prompt)


if __name__=='__main__':unittest.main()
