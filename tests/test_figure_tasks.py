import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import extract_figure_tasks as runner


class FigureTaskTests(unittest.TestCase):
    def tasks(self):
        return runner.tasks_for([dict(pilot_number=n,image_id=str(n)) for n in (17,30,62,65,91)])

    def test_sixteen_unique_tasks_are_small_and_keep_original_ids(self):
        tasks=self.tasks()
        self.assertEqual(len(tasks),16)
        self.assertEqual(len({t['key'] for t in tasks}),16)
        self.assertEqual({t['row']['pilot_number'] for t in tasks},{17,30,62,65,91})
        self.assertTrue(all(256<=t['max_tokens']<=1280 for t in tasks))
        self.assertTrue(all(0<=t['box'][0]<t['box'][2]<=1 and 0<=t['box'][1]<t['box'][3]<=1 for t in tasks))

    def test_bar_schema_does_not_request_trends_or_unnecessary_samples(self):
        fields=runner.schema('bars')['properties']
        self.assertEqual(set(fields),{'title','y_label','rows','orientation','uncertain'})
        runner.validate(dict(title='Example',y_label='%',rows=[dict(category='A',printed_value='28.9%',colour='grey')],orientation='vertical',uncertain=[]),runner.schema('bars'))

    def test_every_curve_is_a_separate_selector_with_limited_rows(self):
        tasks=[t for t in self.tasks() if t['kind']=='curve']
        self.assertEqual(len(tasks),4)
        self.assertEqual({t['name'] for t in tasks},{'blue_solid','blue_dashed','red_solid','red_dashed'})
        self.assertTrue(all(t['schema']['properties']['samples']['maxItems']==6 for t in tasks))

    def test_schema_rejects_extra_fields_bad_types_and_excess_entries(self):
        definition=runner.schema('layout')
        runner.validate(dict(panel_count=None,arrangement='unknown',uncertain=[]),definition)
        for value in [dict(panel_count=True,arrangement='one',uncertain=[]),
                      dict(panel_count=31,arrangement='one',uncertain=[]),
                      dict(panel_count=1,arrangement='one',uncertain=[],extra='invented'),
                      dict(panel_count=1,arrangement='one',uncertain=['x']*5)]:
            with self.assertRaises(ValueError):runner.validate(value,definition)

    def test_checkpoint_detects_tampered_content_and_configuration(self):
        task=self.tasks()[0]
        value=dict(panel_count=1,arrangement='one axes',uncertain=[]);text=json.dumps(value)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'records').mkdir()
            record=dict(task_key=task['key'],image_id=task['row']['image_id'],run_config_sha256='config',
                        raw_response=text,response_sha256=runner.base.sha256(text.encode()),parse_status='valid',observation=value)
            path=output/'records'/(task['key']+'.json');path.write_text(json.dumps(record))
            self.assertEqual(runner.checkpoint(output,task,'config'),record)
            with self.assertRaises(ValueError):runner.checkpoint(output,task,'changed')
            record['raw_response']='tampered';path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):runner.checkpoint(output,task,'config')

    def test_complete_run_with_truncation_is_not_ready_for_review(self):
        task=self.tasks()[0]
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'records').mkdir();raw='unfinished'
            record=dict(task_key=task['key'],image_id=task['row']['image_id'],run_config_sha256='config',
                        raw_response=raw,response_sha256=runner.base.sha256(raw.encode()),parse_status='invalid',
                        observation=None,finish_reason='length')
            path=output/'records'/(task['key']+'.json');path.write_text(json.dumps(record));before=path.read_bytes()
            report=runner.export(output,[task],'config')
            self.assertTrue(report['complete'])
            self.assertFalse(report['ready_for_factual_review'])
            self.assertEqual(report['training_pairs_accepted'],0)
            self.assertEqual(before,path.read_bytes())


if __name__=='__main__':unittest.main()
