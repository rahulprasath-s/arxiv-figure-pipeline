"""Temporary provenance fixtures and fake GPU engine for feedback-runner tests."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import generate_image65_qwen27b as generator

DOCUMENT='\\documentclass{standalone}\n\\begin{document}fixture\\end{document}'


def fixture(root, visual=False):
    trial=root/'trial';reference=root/'reference';inputs=root/'inputs';raw=root/'raw'
    for folder in [trial/'inputs',trial/'run-001',reference,inputs,raw/'images']:
        folder.mkdir(parents=True,exist_ok=True)
    image=Image.new('RGB',(2,2),'white');image.save(raw/'images/original.png')
    ident=generator.base.sha256(b'2x2:RGB:'+image.tobytes())
    row={'image_id':ident,'pilot_number':65,'file_name':'original.png',
         'width':2,'height':2,'image_origin':'raw'}
    description='A: 28.9%; B: 44.1%; C: 60.0%'
    package={'row':row,'image_id':ident,'description':description,
             'description_sha256':generator.base.sha256(description.encode())}
    path=trial/'inputs/image65-description.json';path.write_text(json.dumps(package))
    (trial/'run-001/run_config.json').write_text(json.dumps({'description_package_sha256':generator.base.sha256(path.read_bytes())}))
    (reference/'run_config.json').write_text('{}')
    name='65-'+ident
    (reference/(name+'.tex')).write_text(DOCUMENT);(reference/(name+'.txt')).write_text(DOCUMENT)
    old=dict(row,tex_file=name+'.tex',raw_text_file=name+'.txt',
             tex_sha256=generator.base.sha256(DOCUMENT.encode()),raw_text_sha256=generator.base.sha256(DOCUMENT.encode()),
             model_revision=generator.REVISION,description_sha256=package['description_sha256'])
    (reference/(name+'.json')).write_text(json.dumps(old))
    render=inputs/'render.png';Image.new('RGB',(4,3),'gray').save(render)
    feedback={'image_id':ident,'pilot_number':65,'source_sha256':old['tex_sha256'],
              'reference_config_sha256':generator.base.sha256(b'{}'),
              'status':'compiled' if visual else 'compilation_failed',
              'compiler_errors':['Undefined symbolic coordinate Qwen'],
              'compiler_context':'at the generated table',
              'visual_requirements':['Show all three categories.','Do not clip bars.'],
              'feedback':['Show all three categories.','Do not clip bars.'],
              'render_sha256':generator.base.sha256(render.read_bytes()),'render_dimensions':[4,3]}
    feedback_path=inputs/'feedback.json';feedback_path.write_text(json.dumps(feedback))
    protected=root/'interrupted-run';protected.mkdir();(protected/'run_config.json').write_text('{"old":true}')
    args=SimpleNamespace(trial=trial,reference=reference,feedback=feedback_path,render=render,
                         raw=raw,model=root/'model',output=root/'output',derived=None,
                         protect=[protected],check_only=True,max_new_tokens=8192)
    return SimpleNamespace(args=args,package=package,feedback=feedback,old=old,
                           before=generator.snapshot(trial)|generator.snapshot(reference)|generator.snapshot(inputs)|generator.snapshot(protected))


def simulate(runner,args,text=DOCUMENT):
    captured={}
    class Processor:
        tokenizer=SimpleNamespace(eos_token_id=1)
        def apply_chat_template(self,messages,**kwargs):
            captured['messages']=messages;captured['template_kwargs']=kwargs
            return 'test prompt'
        def __call__(self,**kwargs):
            captured['processor_images']=kwargs['images']
            return {'input_ids':SimpleNamespace(shape=(1,100))}
    class Engine:
        def __init__(self,**kwargs):captured['engine']=kwargs
        def generate(self,requests,sampling,**kwargs):
            captured['requests']=requests
            completion=SimpleNamespace(text=text,token_ids=[1,2],finish_reason='stop')
            return [SimpleNamespace(outputs=[completion])]
    processor=Processor()
    transformers=SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda *a,**k:processor))
    torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,is_bf16_supported=lambda:True,
                         device_count=lambda:1,mem_get_info=lambda _: (90*2**30,96*2**30)))
    vllm=SimpleNamespace(LLM=Engine,SamplingParams=lambda **kwargs:SimpleNamespace(**kwargs))
    with patch.object(runner.generator,'verify_model'),patch.object(runner,'version',return_value='fixture'),\
         patch.dict(sys.modules,{'transformers':transformers,'torch':torch,'vllm':vllm}),patch.dict(__import__('os').environ):
        runner.run(args)
    return captured
