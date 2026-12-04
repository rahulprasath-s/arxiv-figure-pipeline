"""Conservative merge regressions with separate model and manual decisions."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS=Path(__file__).parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
try:
    SPEC=importlib.util.spec_from_file_location('reconcile_screening',SCRIPTS/'reconcile_suitability.py')
    reconcile=importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(reconcile)
finally:
    sys.path.pop(0)


class ReconcileTests(unittest.TestCase):
    def fixtures(self,first_status='keep_candidate',category='plot',**presence):
        value=dict(category=category,has_photograph=False,has_human_photograph=False,
                   has_screenshot=False,has_rendered_scene=False,panel_layout='single',
                   text_readability='readable',content_summary='A scientific figure.')
        first={'image_id':'a'*64,'file_name':'aa/'+('a'*64)+'.png','paper_id':'paper',
               'decision':first_status,'raw_response':json.dumps(value),'screening_model_revision':'b'*40}
        zoom={field:'absent' for field in ('photograph','human_photograph','ui_screenshot','map_background','rendered_scene')}
        zoom.update(presence)
        zoom['evidence']=[{'view':'full','description':'Scientific linework.'}]
        record=dict(first,first_pass_decision=first_status,decision='exclude_candidate',zoom_status='checked',
                    zoom_views=[{'view':'full','box':[0,0,10,10]}],
                    zoom_response_attempts=[{'text':json.dumps(zoom)}])
        return [first],[record]

    def test_scientific_plot_survives_rendered_scene_false_positive_without_manual_override(self):
        first,zoom=self.fixtures(rendered_scene='present')
        out=reconcile.reconcile(first,zoom,[])[0]
        self.assertEqual(out['model_decision'],'keep_candidate')
        self.assertEqual(out['decision_source'],'model_proposal')

    def test_schematic_screenshot_conflict_is_reviewed_not_excluded(self):
        first,zoom=self.fixtures(category='diagram',ui_screenshot='present')
        out=reconcile.reconcile(first,zoom,[])[0]
        self.assertEqual(out['model_decision'],'needs_review')

    def test_photo_conflict_is_quarantined_not_blindly_kept(self):
        first,zoom=self.fixtures(category='diagram',photograph='present')
        self.assertEqual(reconcile.reconcile(first,zoom,[])[0]['decision'],'needs_review')

    def test_manual_keep_has_precedence_but_model_decision_is_still_reported(self):
        first,zoom=self.fixtures(category='diagram',ui_screenshot='present')
        rows=reconcile.reconcile(first,zoom,[{'image_id':'a'*64,'decision':'keep'}])
        self.assertEqual(rows[0]['decision'],'keep_candidate')
        self.assertEqual(rows[0]['model_decision'],'needs_review')
        summary=reconcile.summarize(rows)
        self.assertEqual(summary['manual_label_comparison_before_overrides'],{'keep->needs_review':1})
        self.assertEqual(summary['previous_false_exclusions_rescued'],1)

    def test_manual_exclusion_is_not_overridden(self):
        first,zoom=self.fixtures()
        row=reconcile.reconcile(first,zoom,[{'image_id':'a'*64,'decision':'exclude'}])[0]
        self.assertEqual(row['decision'],'exclude_candidate')
        self.assertEqual(row['model_decision'],'keep_candidate')

    def test_alias_normalization_recovers_scatter_plot_without_guessing_missing_flags(self):
        first,zoom=self.fixtures(first_status='needs_review',category='scatter_plot')
        self.assertEqual(reconcile.reconcile(first,zoom,[])[0]['model_decision'],'keep_candidate')
        value=json.loads(first[0]['raw_response']);del value['has_photograph']
        first[0]['raw_response']=json.dumps(value)
        self.assertEqual(reconcile.reconcile(first,zoom,[])[0]['model_decision'],'needs_review')

    def test_inputs_are_immutable_and_mismatched_zoom_records_are_rejected(self):
        first,zoom=self.fixtures(rendered_scene='present')
        original=copy.deepcopy((first,zoom))
        reconcile.reconcile(first,zoom,[])
        self.assertEqual((first,zoom),original)
        zoom[0]['file_name']='wrong.png'
        with self.assertRaises(ValueError):reconcile.reconcile(first,zoom,[])

    def test_build_writes_separate_files_and_will_not_overwrite_results(self):
        first,zoom=self.fixtures(rendered_scene='present')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'first').mkdir();(root/'zoom').mkdir()
            f=root/'first/screening.jsonl';z=root/'zoom/screening.jsonl';labels=root/'labels.jsonl'
            f.write_text(json.dumps(first[0])+'\n');z.write_text(json.dumps(zoom[0])+'\n');labels.write_text('')
            before=[p.read_bytes() for p in (f,z,labels)]
            reconcile.build(f,z,labels,root/'new')
            self.assertEqual([p.read_bytes() for p in (f,z,labels)],before)
            self.assertTrue((root/'new/keep_candidate.jsonl').is_file())
            with self.assertRaises(FileExistsError):reconcile.build(f,z,labels,root/'new')
            with self.assertRaises(ValueError):reconcile.build(f,z,labels,root/'first/nested')


if __name__=='__main__':
    unittest.main()
