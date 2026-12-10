import json
from pathlib import Path
import tempfile
import unittest
from qwen_feedback_fixture import DOCUMENT,fixture,simulate,generator
import repair_qwen27b_visual_compile as runner


class VisualCompilerRepairTests(unittest.TestCase):
    def test_document_extraction_preserves_code_with_or_without_prose_and_fences(self):
        for response in [DOCUMENT,'Explanation\n'+DOCUMENT+'\nTail',
                         'Explanation\n```latex\n'+DOCUMENT+'\n```\nTail']:
            self.assertEqual(runner.extract_document(response),DOCUMENT)

    def test_multiple_or_incomplete_documents_are_rejected(self):
        for response in ['incomplete',DOCUMENT+'\n'+DOCUMENT,
                         '```latex\n'+DOCUMENT+'\n```\n```tex\n'+DOCUMENT+'\n```',
                         '\\documentclass{standalone}\n\\begin{document}']:
            with self.assertRaises(ValueError):runner.extract_document(response)

    def test_compiler_repair_keeps_original_visual_requirements_in_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=fixture(Path(tmp));a=case.args
            package,old,feedback,code=runner.load_feedback(a.trial,a.reference,a.feedback)
            prompt=runner.make_prompt(package,code,feedback)
            for item in [package['description'],code,*feedback['visual_requirements'],*feedback['compiler_errors']]:
                self.assertIn(item,prompt)
            a.feedback.write_text(json.dumps(dict(case.feedback,visual_requirements=[])))
            with self.assertRaisesRegex(ValueError,'visual requirements'):runner.load_feedback(a.trial,a.reference,a.feedback)

    def test_successful_extraction_retains_raw_response_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=fixture(Path(tmp));case.args.check_only=False
            response='Explanation\n```latex\n'+DOCUMENT+'\n```'
            captured=simulate(runner,case.args,text=response)
            self.assertTrue(captured['engine']['enforce_eager'])
            record=json.loads((case.args.output/'results.jsonl').read_text())
            self.assertEqual((case.args.output/record['tex_file']).read_text(),DOCUMENT)
            self.assertEqual((case.args.output/record['raw_text_file']).read_text(),response)
            self.assertFalse(record['training_pair_accepted'])
            self.assertEqual(record['manual_code_repairs_applied'],0)
            for path,digest in case.before.items():self.assertEqual(generator.base.sha256(Path(path).read_bytes()),digest)

    def test_ambiguous_generation_is_retained_raw_without_a_false_success_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=fixture(Path(tmp));case.args.check_only=False
            response=DOCUMENT+'\n'+DOCUMENT
            with self.assertRaises(ValueError):simulate(runner,case.args,text=response)
            raw=list(case.args.output.glob('*.txt'))
            self.assertEqual(len(raw),1);self.assertEqual(raw[0].read_text(),response)
            self.assertFalse((case.args.output/'results.jsonl').exists())
            self.assertFalse((case.args.output/'summary.json').exists())


if __name__=='__main__':unittest.main()
