import json
from pathlib import Path
import sys
import tempfile
import unittest
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import retry_descriptions_crops as r


class CropDescriptionTests(unittest.TestCase):
    def observation(self):
        return dict(scope_summary='Visible diagram',layout='one panel',text_items=[],plot_tables=[],
                    diagram_nodes=[dict(id='n1',label='A',shape='box',position_in_focus='left')],
                    connections=[],has_photograph_or_3d_rendering=False,uncertain_details=[])

    def test_connections_require_observed_node_ids(self):
        obj=self.observation();obj['connections']=[dict(source='n1',target='invented',style='solid',
                                                     direction='source_to_target',certainty='clear')]
        with self.assertRaisesRegex(ValueError,'undefined node'):r.validate_observation(json.dumps(obj))
        obj['connections']=[]
        self.assertEqual(r.validate_observation(json.dumps(obj)),obj)

    def test_crop_rounding_covers_requested_pixels_without_resizing(self):
        image=Image.new('RGB',(101,77),'red');before=image.tobytes()
        box=r.crop_box(image,[.1,.2,.9,.8])
        self.assertEqual(box,(10,15,91,62))
        self.assertEqual(image.crop(box).size,(81,47))
        self.assertEqual(before,image.tobytes())
        with self.assertRaises(ValueError):r.crop_box(Image.new('RGB',(2,2)),[0,0,.1,.1])

    def test_recipes_reject_wrong_identity_and_out_of_bounds_boxes(self):
        cases=[dict(pilot_number=n,image_id=str(n),regions=[dict(name='part',box=[0,0,1,1])]) for n in range(5)]
        rows=[dict(pilot_number=n,image_id=str(n)) for n in range(5)]
        value=dict(status='review_guided_development_crops',cases=cases)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'recipes.json';path.write_text(json.dumps(value))
            self.assertEqual(len(r.load_recipes(path,rows)['cases']),5)
            cases[0]['image_id']='different';path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):r.load_recipes(path,rows)
            cases[0]['image_id']='0';cases[0]['regions'][0]['box']=[0,0,1.1,1]
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):r.load_recipes(path,rows)

    def test_prompt_supplies_true_dimensions_without_previous_caption(self):
        prompt=r.prompt_for(dict(width=504,height=258),'left',(0,0,257,258))
        self.assertIn('504 x 258',prompt)
        self.assertIn('1.95349',prompt)
        self.assertIn('Do not manufacture evenly spaced intermediate samples',prompt)
        self.assertIn('Pixel bounds refer to the full original',prompt)

    def test_partial_json_is_not_accepted_as_valid_evidence(self):
        with self.assertRaises(ValueError):r.validate_observation('{"scope_summary":')
        with self.assertRaises(ValueError):r.validate_observation('{}')

    def test_export_rejects_truncation_and_preserves_input_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);(out/'records').mkdir();job=dict(row=dict(image_id='a'),name='overview',box=(0,0,10,10),key='001-overview')
            raw='unfinished';record=dict(image_id='a',view='overview',crop_box_pixels=[0,0,10,10],
              run_config_sha256='hash',raw_response=raw,response_sha256=r.base.sha256(raw.encode()),
              finish_reason='length',parse_status='invalid',observation=None)
            path=out/'records/001-overview.json';path.write_text(json.dumps(record));before=path.read_bytes()
            summary=r.export(out,[job],'hash')
            self.assertTrue(summary['complete'])
            self.assertFalse(summary['ready_for_factual_review'])
            self.assertEqual(summary['truncated_observations'],1)
            self.assertEqual(before,path.read_bytes())
            record['raw_response']='tampered';path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):r.saved_record(out,job,'hash')


if __name__=='__main__':unittest.main()
