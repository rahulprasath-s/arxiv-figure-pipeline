"""Checkpoint migration must preserve sources, provenance and resume state."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS=Path(__file__).parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
try:
    SPEC=importlib.util.spec_from_file_location('vllm_screen',SCRIPTS/'screen_scientific_figures_vllm.py')
    runner=importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(runner)
finally:sys.path.pop(0)


class VllmScreenTests(unittest.TestCase):
    def test_ranges_partition_original_order_without_overlap_or_omissions(self):
        rows=[{'image_id':str(i)} for i in range(20)]
        labels={'3':'keep','7':'exclude'}
        whole=runner.screening.select_rows(rows,0,42,labels)
        first=runner.select_range(rows,0,42,labels,0,12)
        last=runner.select_range(rows,0,42,labels,12,20)
        self.assertEqual(first+last,whole)
        self.assertFalse({r['image_id'] for r in first}&{r['image_id'] for r in last})
        self.assertEqual(runner.select_range(rows,0,42,labels),whole)

    def test_invalid_or_ambiguous_ranges_are_rejected(self):
        rows=[{'image_id':str(i)} for i in range(20)]
        for start,end,limit in ((-1,10,0),(10,10,0),(0,21,0),(20,None,0),(5,10,10)):
            with self.subTest(start=start,end=end,limit=limit),self.assertRaises(ValueError):
                runner.select_range(rows,limit,42,{},start,end)

    def record(self,letter='a'):
        value=dict(category='plot',has_photograph=False,has_human_photograph=False,
                   has_screenshot=False,has_rendered_scene=False,panel_layout='single',
                   text_readability='readable',content_summary='A labelled line chart.')
        return dict(image_id=letter*64,file_name=letter+'.png',paper_id='paper',
                    raw_response=json.dumps(value),assessment=value,decision='keep_candidate',flags=[],
                    screening_model_revision='f'*40,policy_version=runner.screening.POLICY_VERSION)

    def setup_dirs(self,root):
        reference=root/'reference';target=root/'target'
        (reference/'records').mkdir(parents=True);(target/'records').mkdir(parents=True)
        return reference,target

    def test_import_preserves_sources_and_records_backend_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference,target=self.setup_dirs(Path(tmp));record=self.record()
            src=reference/'records'/('a'*64+'.json');src.write_text(json.dumps(record))
            original=src.read_bytes()
            receipt=runner.copy_valid_checkpoints(reference,target,{'a'*64:record},'config-hash','f'*40)
            saved=json.loads((target/'records'/src.name).read_text())
            self.assertEqual(receipt['imported'],1)
            self.assertEqual(saved['backend'],'transformers')
            self.assertEqual(saved['imported_from']['record_sha256'],runner.screening.sha256(original))
            self.assertEqual(saved['decision'],record['decision'])
            self.assertEqual(src.read_bytes(),original)

    def test_existing_target_is_never_overwritten_and_invalid_source_is_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference,target=self.setup_dirs(Path(tmp));a=self.record();b=self.record('b');b['raw_response']='broken'
            for record in (a,b):
                (reference/'records'/(record['image_id']+'.json')).write_text(json.dumps(record))
            existing=target/'records'/('a'*64+'.json');existing.write_text('existing target')
            receipt=runner.copy_valid_checkpoints(reference,target,{r['image_id']:r for r in (a,b)},'hash','f'*40)
            self.assertEqual(existing.read_text(),'existing target')
            self.assertEqual(receipt['skipped_invalid_responses'],1)
            self.assertFalse((target/'records'/('b'*64+'.json')).exists())

    def test_mismatched_model_revision_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference,target=self.setup_dirs(Path(tmp));record=self.record()
            (reference/'records'/('a'*64+'.json')).write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                runner.copy_valid_checkpoints(reference,target,{'a'*64:record},'hash','e'*40)

    def test_partial_export_includes_each_backend_without_claiming_cleanliness(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,target=self.setup_dirs(Path(tmp));a=self.record();b=self.record('b');c=self.record('c')
            a['backend']='transformers';b['backend']='vllm'
            b['decision']='needs_review';b['flags']=['invalid_model_response']
            for record in (a,b):
                (target/'records'/(record['image_id']+'.json')).write_text(json.dumps(record))
            summary=runner.export_results(target,[a,b,c],{'a'*64:'keep'})
            self.assertEqual(summary['screened_images'],2)
            self.assertEqual(summary['remaining_images'],1)
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['backend_counts'],{'transformers':1,'vllm':1})
            self.assertEqual(summary['source_checkpoints_modified'],0)
            self.assertEqual(summary['invalid_model_responses'],1)


if __name__=='__main__':unittest.main()
