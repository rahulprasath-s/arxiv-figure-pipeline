import json
from pathlib import Path
import tempfile
import unittest
from qwen_feedback_fixture import fixture,simulate,generator
import repair_qwen27b_compile as original
import repair_qwen27b_compile_eager as eager


class CompilerFeedbackTests(unittest.TestCase):
    def test_parent_program_config_and_description_are_bound_to_feedback(self):
        for runner in [original,eager]:
            with self.subTest(runner=runner.__name__),tempfile.TemporaryDirectory() as tmp:
                case=fixture(Path(tmp));a=case.args
                package,old,feedback,code=runner.load_feedback(a.trial,a.reference,a.feedback)
                self.assertIn(code,runner.make_prompt(package,code,feedback))
                for field,value in [('source_sha256','bad'),('reference_config_sha256','bad'),('image_id','wrong'),('status','compiled')]:
                    a.feedback.write_text(json.dumps(dict(case.feedback,**{field:value})))
                    with self.assertRaises(ValueError):runner.load_feedback(a.trial,a.reference,a.feedback)
                a.feedback.write_text(json.dumps(case.feedback))
                (a.reference/old['tex_file']).write_text('tampered')
                with self.assertRaises(ValueError):runner.load_feedback(a.trial,a.reference,a.feedback)

    def test_preflight_has_no_output_or_engine_and_preserves_every_input(self):
        for runner in [original,eager]:
            with self.subTest(runner=runner.__name__),tempfile.TemporaryDirectory() as tmp:
                case=fixture(Path(tmp));captured=simulate(runner,case.args)
                self.assertNotIn('engine',captured);self.assertFalse(case.args.output.exists())
                for path,digest in case.before.items():self.assertEqual(generator.base.sha256(Path(path).read_bytes()),digest)

    def test_completed_fake_generation_records_provenance_without_accepting_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=fixture(Path(tmp));case.args.check_only=False
            captured=simulate(eager,case.args)
            self.assertTrue(captured['engine']['enforce_eager'])
            self.assertEqual(captured['engine']['limit_mm_per_prompt'],{'image':1})
            self.assertFalse(captured['template_kwargs']['enable_thinking'])
            record=json.loads((case.args.output/'results.jsonl').read_text())
            self.assertEqual(record['parent_tex_sha256'],case.old['tex_sha256'])
            self.assertFalse(record['training_pair_accepted']);self.assertEqual(record['compilation_status'],'not_run')
            for path,digest in case.before.items():self.assertEqual(generator.base.sha256(Path(path).read_bytes()),digest)

    def test_existing_or_overlapping_outputs_are_never_overwritten(self):
        for runner in [original,eager]:
            with self.subTest(runner=runner.__name__),tempfile.TemporaryDirectory() as tmp:
                case=fixture(Path(tmp));a=case.args
                for output in [a.reference,a.reference/'new-child',a.trial.parent]:
                    a.output=output
                    with self.assertRaisesRegex(ValueError,'NEW output'):runner.run(a)
                for path,digest in case.before.items():self.assertEqual(generator.base.sha256(Path(path).read_bytes()),digest)

    def test_eager_runner_refuses_small_or_busy_gpu(self):
        for total,free in [(40,39),(48,47),(80,60)]:
            with self.assertRaises(RuntimeError):eager.require_memory(total*2**30,free*2**30)
        eager.require_memory(80*2**30,70*2**30)


if __name__=='__main__':unittest.main()
