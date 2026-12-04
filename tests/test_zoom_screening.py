"""Offline tests for crop coverage, routing, conservative merging and retries."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

SCRIPTS = Path(__file__).parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
try:
    SPEC = importlib.util.spec_from_file_location('zoom_screening',SCRIPTS/'check_zoomed_suitability.py')
    zoom = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(zoom)
finally:
    sys.path.pop(0)


class ZoomScreeningTests(unittest.TestCase):
    def clear(self,**changes):
        value = {field:'absent' for field in zoom.FIELDS}
        value['evidence'] = [{'view':'full','description':'Scientific linework and text.'}]
        value.update(changes)
        return value

    def test_crops_cover_every_pixel_with_overlap_and_do_not_change_original(self):
        image=Image.new('RGB',(101,77),'red');before=image.tobytes()
        views=zoom.make_views(image)
        self.assertEqual(len(views),5)
        self.assertEqual([v[0] for v in views],list(zoom.VIEW_NAMES))
        for x in range(image.width):
            for y in range(image.height):
                self.assertTrue(any(l<=x<r and t<=y<b for name,(l,t,r,b),im in views[1:]))
        self.assertGreater(views[1][1][2],views[2][1][0])
        self.assertEqual(image.tobytes(),before)

    def test_tiny_image_does_not_make_empty_crops(self):
        self.assertEqual(len(zoom.make_views(Image.new('RGB',(1,1)))),1)

    def test_route_diagrams_panels_and_review_but_not_existing_exclusions(self):
        for category,panel,status,want in [('diagram','single','keep_candidate',True),
                ('plot','multiple','keep_candidate',True),('plot','single','keep_candidate',False),
                ('plot','single','needs_review',True),('photo','single','exclude_candidate',False)]:
            row={'decision':status,'assessment':{'category':category,'panel_layout':panel}}
            self.assertEqual(zoom.select_for_zoom(row),want)

    def test_zoom_only_flags_cannot_exclude_scientific_candidates(self):
        for field in zoom.FIELDS:
            value=self.clear(**{field:'present'})
            if field=='human_photograph':value['photograph']='present'
            parsed=zoom.parse_response(json.dumps(value))
            expected='keep_candidate' if field=='rendered_scene' else 'needs_review'
            self.assertEqual(zoom.combine_decision('keep_candidate',parsed)[0],expected)

    def test_rendered_scene_does_not_exclude_plots_and_diagrams(self):
        value=self.clear(rendered_scene='present')
        label,flags=zoom.combine_decision('keep_candidate',value)
        self.assertEqual(label,'keep_candidate')
        self.assertIn('zoom_rendered_scene_advisory',flags)
        self.assertEqual(zoom.combine_decision('needs_review',value)[0],'needs_review')

    def test_flowchart_screenshot_conflict_is_review_not_exclusion(self):
        value=self.clear(ui_screenshot='present')
        self.assertEqual(zoom.combine_decision('keep_candidate',value)[0],'needs_review')

    def test_uncertain_invalid_and_prior_review_are_not_promoted(self):
        self.assertEqual(zoom.combine_decision('keep_candidate',self.clear(photograph='uncertain'))[0],'needs_review')
        self.assertEqual(zoom.combine_decision('keep_candidate',None)[0],'needs_review')
        self.assertEqual(zoom.combine_decision('needs_review',self.clear())[0],'needs_review')
        self.assertEqual(zoom.combine_decision('exclude_candidate',self.clear())[0],'exclude_candidate')
        self.assertEqual(zoom.combine_decision('keep_candidate',self.clear())[0],'keep_candidate')

    def test_strict_schema_and_evidence_view_names(self):
        self.assertEqual(zoom.parse_response('```json\n'+json.dumps(self.clear())+'\n```'),self.clear())
        missing=self.clear();del missing['photograph']
        for value in (missing,self.clear(photograph=False),self.clear(evidence=[]),
                      self.clear(evidence=[{'view':'invented','description':'A photo.'}]),
                      self.clear(human_photograph='present')):
            with self.assertRaises((ValueError,TypeError)):zoom.parse_response(json.dumps(value))

    def test_retry_uses_previous_error_and_stops_after_success(self):
        calls=[]
        def generate(views,previous):
            calls.append(previous)
            return 'invalid JSON' if previous is None else json.dumps(self.clear())
        result=zoom.assess([('full',(0,0,1,1),None)],generate,2)
        self.assertEqual(len(result),2)
        self.assertIn('error',calls[-1])
        self.assertIn('assessment',result[-1])

    def test_persistent_malformed_response_is_not_accepted(self):
        result=zoom.assess([('full',(0,0,1,1),None)],lambda views,previous:'{}',2)
        self.assertEqual(len(result),2)
        self.assertIn('error',result[-1])

    def test_partial_export_preserves_original_records_and_manual_labels(self):
        first=[{'image_id':'a','decision':'keep_candidate'},{'image_id':'b','decision':'needs_review'}]
        labels={'a':'exclude'};original=json.dumps(first)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'records').mkdir()
            zoom.atomic_json(output/'records/a.json',{'image_id':'a','decision':'exclude_candidate',
                'first_pass_decision':'keep_candidate','zoom_status':'checked','zoom_flags':['zoom_photograph']})
            summary=zoom.export(output,first,labels,{'a','b'})
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['zoom_checked'],1)
            self.assertEqual(summary['manual_label_comparison'],{'exclude->exclude_candidate':1})
            self.assertEqual(summary['raw_images_modified'],0)
        self.assertEqual(json.dumps(first),original)
        self.assertEqual(labels,{'a':'exclude'})


if __name__=='__main__':
    unittest.main()
