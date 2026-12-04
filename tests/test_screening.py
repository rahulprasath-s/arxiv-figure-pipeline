"""Offline screening policy, sampling and checkpoint export tests."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('screening', Path(__file__).parents[1]/'scripts/screen_scientific_figures.py')
screening = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(screening)


class ScreeningTests(unittest.TestCase):
    def assessment(self, **changes):
        value = dict(category='plot',has_photograph=False,has_human_photograph=False,
                     has_screenshot=False,has_rendered_scene=False,
                     panel_layout='single',text_readability='readable',content_summary='A labelled line chart.')
        value.update(changes)
        return value

    def test_scientific_plots_and_diagrams_are_candidates(self):
        for kind in ('plot','diagram'):
            self.assertEqual(screening.decision(self.assessment(category=kind))[0],'keep_candidate')

    def test_multiple_panels_are_flagged_and_kept(self):
        label,flags=screening.decision(self.assessment(panel_layout='multiple'))
        self.assertEqual(label,'keep_candidate')
        self.assertIn('multiple_panels',flags)

    def test_embedded_human_photo_excluded_even_if_category_plot(self):
        label,flags=screening.decision(self.assessment(has_photograph=True,has_human_photograph=True))
        self.assertEqual(label,'exclude_candidate')
        self.assertIn('human_photograph',flags)

    def test_photographs_and_documents_are_not_candidates(self):
        for kind in ('photo','document','table','logo','blank'):
            self.assertEqual(screening.decision(self.assessment(category=kind))[0],'exclude_candidate')

    def test_ui_screenshots_and_rendered_scenes_are_not_diagrams(self):
        for field in ('has_screenshot','has_rendered_scene'):
            self.assertEqual(screening.decision(self.assessment(category='diagram',**{field:True}))[0],'exclude_candidate')

    def test_missing_flags_are_never_assumed_false(self):
        value=self.assessment()
        del value['has_human_photograph']
        with self.assertRaises(ValueError):screening.parse_response(json.dumps(value))

    def test_exact_plot_aliases_do_not_send_valid_plots_to_review(self):
        for alias in screening.CATEGORY_ALIASES:
            parsed=screening.parse_response(json.dumps(self.assessment(category=alias)))
            self.assertEqual(parsed['category'],'plot')
            self.assertEqual(screening.decision(parsed)[0],'keep_candidate')
        # Ambiguous scientific images are not guessed to be plots.
        value=screening.parse_response(json.dumps(self.assessment(category='scientific_image')))
        self.assertEqual(screening.decision(value)[0],'needs_review')

    def test_only_malformed_responses_retry_and_preserve_both_attempts(self):
        value=self.assessment()
        incomplete=dict(value);del incomplete['has_human_photograph']
        calls=[]
        def generate(rows,previous):
            calls.append([row['image_id'] for row in rows])
            if previous is None:return [json.dumps(value),json.dumps(incomplete)]
            self.assertIn('error',previous[0])
            return [json.dumps(value)]
        result=screening.assess_batch([{'image_id':'a'},{'image_id':'b'}],generate,2)
        self.assertEqual(calls,[['a','b'],['b']])
        self.assertEqual(len(result['a']),1)
        self.assertEqual(len(result['b']),2)
        self.assertIn('assessment',result['b'][-1])

    def test_persistent_malformed_response_stops_at_attempt_limit(self):
        result=screening.assess_batch([{'image_id':'a'}],lambda rows,previous:['not JSON'],2)
        self.assertEqual(len(result['a']),2)
        self.assertIn('error',result['a'][-1])

    def test_uncertainty_is_not_accepted(self):
        for changes in ({'category':'scientific_image'},{'category':'other'},{'panel_layout':'uncertain'},
                        {'text_readability':'partly_readable'},{'text_readability':'unreadable'}):
            self.assertEqual(screening.decision(self.assessment(**changes))[0],'needs_review')

    def test_strict_json(self):
        value=self.assessment()
        self.assertEqual(screening.parse_response('```json\n'+json.dumps(value)+'\n```'),value)
        for bad in (dict(value,has_photograph='false'),dict(value,has_human_photograph=True),
                    dict(value,category='garbage'),dict(value,extra=1),[]):
            with self.assertRaises((ValueError,TypeError)):
                screening.parse_response(json.dumps(bad))
        with self.assertRaises(ValueError):
            screening.parse_response('Here is JSON: '+json.dumps(value))

    def test_sampling_includes_calibration_and_extends_to_all(self):
        rows=[{'image_id':str(i)} for i in range(20)]
        calibration={'3':'exclude','7':'keep'}
        subset=screening.select_rows(rows,8,42,calibration)
        full=screening.select_rows(rows,0,42,calibration)
        self.assertEqual(subset,full[:8])
        self.assertEqual(len(full),20)
        self.assertTrue(set(calibration).issubset({r['image_id'] for r in subset}))
        with self.assertRaises(ValueError):screening.select_rows(rows,1,42,calibration)
        with self.assertRaises(ValueError):screening.select_rows(rows,8,42,{'missing':'keep'})

    def test_no_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('../escape','/absolute'):
                with self.assertRaises(ValueError):screening.image_path(Path(tmp),{'file_name':name})

    def test_export_reports_partial_checkpoints_and_label_disagreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'records').mkdir()
            screening.atomic_json(output/'records/a.json',{'image_id':'a','decision':'exclude_candidate','flags':[]})
            result=screening.export(output,[{'image_id':'a'},{'image_id':'b'}],{'a':'keep'})
            self.assertFalse(result['complete'])
            self.assertEqual(result['raw_images_modified'],0)
            self.assertEqual(result['invalid_model_responses'],0)
            self.assertEqual(result['manual_label_comparison'],{'keep->exclude_candidate':1})
            self.assertEqual(len((output/'screening.jsonl').read_text().splitlines()),1)

    def test_invalid_responses_are_separate_from_visual_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'records').mkdir()
            screening.atomic_json(output/'records/a.json',{'image_id':'a','decision':'needs_review','flags':['invalid_model_response']})
            screening.atomic_json(output/'records/b.json',{'image_id':'b','decision':'needs_review','flags':['layout_or_readability_uncertain']})
            result=screening.export(output,[{'image_id':'a'},{'image_id':'b'}],{})
            self.assertEqual(result['invalid_model_responses'],1)
            self.assertEqual(result['visual_needs_review'],1)


if __name__ == '__main__':
    unittest.main()
