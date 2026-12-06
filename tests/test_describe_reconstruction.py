import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import describe_reconstruction_figures as runner


class DescriptionExperimentTests(unittest.TestCase):
    def rows(self):
        return [dict(image_id=f'{n:064x}', pilot_number=n, paper_id=f'paper-{n}',
                     figure_type='plot' if n<30 else 'diagram', curation_decision='keep_candidate',
                     baseline_tex_sha256='a'*64) for n in range(1,51)]

    def test_selection_is_order_independent_and_not_conditioned_on_audit_success(self):
        rows=self.rows(); selected=runner.select_development(rows)
        self.assertEqual(selected,runner.select_development(list(reversed(rows))))
        self.assertEqual(len(selected),20)
        self.assertEqual(sum(r['figure_type']=='plot' for r in selected),10)
        for r in rows:r['audit_verdict']='arbitrary'
        self.assertEqual([r['image_id'] for r in selected],
                         [r['image_id'] for r in runner.select_development(rows)])

    def test_original_keeps_aspect_ratio_and_detects_changed_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw=Path(tmp);(raw/'images').mkdir()
            im=Image.new('RGB',(90,30),'red');im.save(raw/'images/example.png')
            row=dict(file_name='example.png',width=90,height=30,
                     image_id=runner.baseline.sha256(b'90x30:RGB:'+im.tobytes()))
            self.assertEqual(runner.original_image(raw,row).size,(90,30))
            Image.new('RGB',(90,30),'blue').save(raw/'images/example.png')
            with self.assertRaisesRegex(ValueError,'pixel hash'):runner.original_image(raw,row)

    def test_manifest_rejects_repeated_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows=runner.select_development(self.rows());rows[-1]['image_id']=rows[0]['image_id']
            path=Path(tmp)/'manifest.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):runner.load_cases(path)

    def test_truncated_description_is_saved_but_not_ready_for_next_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'records').mkdir();row=self.rows()[0]
            value=dict(row,description='Partial description',description_sha256=runner.baseline.sha256(b'Partial description'),finish_reason='length')
            file=output/'records'/(row['image_id']+'.json');file.write_text(json.dumps(value))
            report=runner.export(output,[row])
            self.assertTrue(report['complete'])
            self.assertFalse(report['ready_for_description_review'])
            self.assertEqual(report['training_pairs_accepted'],0)
            value['description']='tampered';file.write_text(json.dumps(value))
            with self.assertRaises(ValueError):runner.cached_record(output,row)

    def test_output_must_not_overlap_any_protected_tree(self):
        root=Path('/tmp/description-test').resolve()
        for output in (root,root/'raw/out',root/'raw'):
            with self.assertRaises(ValueError):runner.protect_output(output,[root/'raw'])
        runner.protect_output(root/'new-output',[root/'raw'])

    def test_changed_run_settings_cannot_reuse_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'records').mkdir();row=self.rows()[0]
            (output/'run_config.json').write_text('{}')
            value=dict(row,description='Description',description_sha256=runner.baseline.sha256(b'Description'),
                       finish_reason='stop',run_config_sha256='f'*64)
            (output/'records'/(row['image_id']+'.json')).write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'configuration hash'):runner.cached_record(output,row)


if __name__=='__main__':unittest.main()
