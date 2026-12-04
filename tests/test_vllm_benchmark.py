"""CPU-only checks for benchmark isolation, schema and agreement reporting."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

SCRIPTS=Path(__file__).parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
try:
    SPEC=importlib.util.spec_from_file_location('vllm_benchmark',SCRIPTS/'benchmark_screening_vllm.py')
    benchmark=importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


class BenchmarkTests(unittest.TestCase):
    def test_output_must_be_separate_from_running_checkpoints(self):
        raw=Path('/work/raw');model=Path('/work/model');reference=Path('/work/current')
        for output in (raw,raw/'child',model/'child',reference,reference/'benchmark'):
            with self.assertRaises(ValueError):benchmark.ensure_separate(output,raw,model,reference)
        benchmark.ensure_separate(Path('/work/benchmark'),raw,model,reference)

    def test_response_schema_has_every_required_screening_field(self):
        schema=benchmark.response_schema()
        expected={'category','has_photograph','has_human_photograph','has_screenshot',
                  'has_rendered_scene','panel_layout','text_readability','content_summary'}
        self.assertEqual(set(schema['properties']),expected)
        self.assertEqual(set(schema['required']),expected)
        self.assertFalse(schema['additionalProperties'])
        self.assertEqual(set(schema['properties']['category']['enum']),benchmark.screening.CATEGORIES)

    def test_reference_input_policy_and_model_must_match(self):
        config={'model_id':benchmark.screening.MODEL_ID,'revision':'a'*40,
                'manifest_sha256':'metadata','calibration_labels_sha256':'labels',
                'prompt':benchmark.screening.PROMPT,'policy_version':benchmark.screening.POLICY_VERSION,
                'min_pixels':256*28*28,'max_pixels':1024*28*28,
                'generation':{'do_sample':False,'max_new_tokens':384}}
        before=copy.deepcopy(config)
        benchmark.validate_reference(config,'metadata','labels','a'*40)
        self.assertEqual(config,before)
        for field in ('revision','prompt','max_pixels','manifest_sha256','policy_version'):
            wrong=copy.deepcopy(config);wrong[field]='changed'
            with self.assertRaises(ValueError):benchmark.validate_reference(wrong,'metadata','labels','a'*40)

    def test_agreement_and_manual_comparison_are_not_overrides(self):
        records=[{'image_id':'a','decision':'keep_candidate','reference_decision':'keep_candidate',
                  'flags':[],'finish_reason':'stop'},
                 {'image_id':'b','decision':'needs_review','reference_decision':'exclude_candidate',
                  'flags':['invalid_model_response'],'finish_reason':'length'},
                 {'image_id':'c','decision':'exclude_candidate','reference_decision':None,
                  'flags':[],'finish_reason':'stop'}]
        before=copy.deepcopy(records)
        result=benchmark.summarize_records(records,{'a':'exclude','b':'keep'})
        self.assertEqual(result['reference_compared'],2)
        self.assertEqual(result['reference_decision_agreement'],0.5)
        self.assertEqual(result['invalid_responses'],1)
        self.assertEqual(result['token_limit_reached'],1)
        self.assertEqual(result['manual_label_comparison'],{'exclude->keep_candidate':1,'keep->needs_review':1})
        self.assertEqual(records,before)

    def test_no_missing_reference_denominator(self):
        result=benchmark.summarize_records([], {})
        self.assertIsNone(result['reference_decision_agreement'])
        self.assertEqual(result['reference_compared'],0)


if __name__=='__main__':
    unittest.main()
