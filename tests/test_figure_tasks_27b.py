import json
from pathlib import Path
import sys
import tempfile
import unittest
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import extract_figure_tasks_27b as runner


class StrongExtractionTests(unittest.TestCase):
    def test_memory_guard_rejects_40gb_before_weight_loading(self):
        with self.assertRaises(RuntimeError):runner.require_gpu_memory(40*2**30,39*2**30)
        with self.assertRaises(RuntimeError):runner.require_gpu_memory(80*2**30,60*2**30)
        runner.require_gpu_memory(79*2**30,78*2**30)
        runner.require_gpu_memory(96*2**30,95*2**30)

    def make_model(self,root):
        model=root/'Qwen3.5-27B';model.mkdir()
        (root/'Qwen3.5-27B.revision.json').write_text(json.dumps({'model_id':runner.MODEL_ID,'revision':runner.REVISION}))
        (model/'config.json').write_text(json.dumps({'architectures':['Qwen3_5ForConditionalGeneration']}))
        mapping={str(n):f'model-{n}.safetensors' for n in range(11)}
        (model/'model.safetensors.index.json').write_text(json.dumps({'weight_map':mapping}))
        for name in mapping.values():(model/name).write_bytes(b'fixture')
        return model

    def test_exact_revision_and_weight_completeness_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=self.make_model(root)
            self.assertEqual(runner.verify_model(model)['revision'],runner.REVISION)
            pin=root/'Qwen3.5-27B.revision.json';pin.write_text(json.dumps({'model_id':runner.MODEL_ID,'revision':'f'*40}))
            with self.assertRaisesRegex(ValueError,'pinned'):runner.verify_model(model)
            pin.write_text(json.dumps({'model_id':runner.MODEL_ID,'revision':runner.REVISION}))
            (model/'model-5.safetensors').unlink()
            with self.assertRaisesRegex(ValueError,'Missing'):runner.verify_model(model)

    def reference_fixture(self,root):
        task={'key':'017-layout','row':{'image_id':'example'},'schema':runner.tasks7.schema('layout')}
        config={'model_id':runner.tasks7.previous.MODEL_ID,'manifest_sha256':'manifest',
                'common_prompt':runner.tasks7.COMMON,'tasks':[task]}
        (root/'run_config.json').write_text(json.dumps(config))
        digest=runner.base.sha256((root/'run_config.json').read_bytes())
        value={'panel_count':1,'arrangement':'single','uncertain':[]};text=json.dumps(value)
        record={'task_key':task['key'],'image_id':'example','run_config_sha256':digest,
                'response_sha256':runner.base.sha256(text.encode()),'raw_response':text,
                'observation':value,'parse_status':'valid','finish_reason':'stop'}
        (root/'records').mkdir();(root/'records/017-layout.json').write_text(json.dumps(record))
        return task,record

    def test_reference_hashes_checked_without_modifying_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);task,record=self.reference_fixture(root)
            path=root/'records/017-layout.json';before=path.read_bytes()
            hashes=runner.verify_reference(root,[task],'manifest')
            self.assertEqual(hashes[task['key']],record['response_sha256'])
            self.assertEqual(before,path.read_bytes())
            record['raw_response']='tampered';path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):runner.verify_reference(root,[task],'manifest')

    def test_changed_task_cannot_be_compared_as_the_same_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);task,record=self.reference_fixture(root)
            task['instruction']='different task'
            with self.assertRaisesRegex(ValueError,'task definitions'):runner.verify_reference(root,[task],'manifest')

    def test_non_thinking_prompt_preserves_task_and_original(self):
        class Processor:
            def apply_chat_template(self,messages,**kwargs):
                self.messages=messages;self.kwargs=kwargs;return 'prompt'
        processor=Processor();im=Image.new('RGB',(100,40),'red');before=im.tobytes()
        task={'row':{'image_id':'a'},'box':[0,0,.5,1],'instruction':'Read labels only.'}
        prompt,crop,box=runner.make_request(processor,im,task)
        self.assertEqual(crop.size,(50,40));self.assertEqual(box,(0,0,50,40))
        self.assertFalse(processor.kwargs['enable_thinking'])
        text=processor.messages[0]['content'][1]['text']
        self.assertIn('Read labels only.',text);self.assertIn('100 x 40',text)
        self.assertEqual(im.tobytes(),before)

    def test_precise_same_sixteen_tasks_are_reused(self):
        rows=[{'pilot_number':n,'image_id':str(n)} for n in [17,30,62,65,91]]
        tasks=runner.tasks7.tasks_for(rows)
        self.assertEqual(len(tasks),16)
        self.assertEqual(sum(t['kind']=='curve' for t in tasks),4)
        self.assertTrue(all(256<=t['max_tokens']<=1280 for t in tasks))
        self.assertEqual(runner.SAMPLING['temperature'],.7)


if __name__=='__main__':unittest.main()
