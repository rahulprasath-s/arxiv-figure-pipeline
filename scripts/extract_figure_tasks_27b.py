#!/usr/bin/env python3
"""Pinned Qwen3.5-27B comparison on the original five-image, 16-task sample.

Reuses task definitions without supplying earlier answers. Previous runs are
read-only. Non-thinking mode and model-card sampling are explicit: this is a
practical configuration comparison, not a model-size-only causal experiment.
"""
import argparse
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import extract_figure_tasks as tasks7

base = tasks7.base
MODEL_ID = 'Qwen/Qwen3.5-27B'
REVISION = '81a287ca484a5e71148f5beb7f367bb5286d70f9'
SAMPLING = {'temperature':0.7,'top_p':0.8,'top_k':20,'min_p':0.0,
            'presence_penalty':1.5,'repetition_penalty':1.0,'seed':20261206}
PIXELS = {'min_pixels':128*28*28,'max_pixels':1024*28*28}


def verify_model(model):
    pin=json.loads((model.parent/'Qwen3.5-27B.revision.json').read_text())
    if pin.get('model_id')!=MODEL_ID or pin.get('revision')!=REVISION:
        raise ValueError('Expected the pinned Qwen3.5-27B model, not another revision')
    config=json.loads((model/'config.json').read_text())
    if config.get('architectures')!=['Qwen3_5ForConditionalGeneration']:
        raise ValueError('Unexpected model architecture')
    index=json.loads((model/'model.safetensors.index.json').read_text())
    shards=sorted(set(index['weight_map'].values()))
    if len(shards)!=11:raise ValueError('Expected the 11 downloaded weight shards')
    for name in shards:
        if Path(name).name!=name or not (model/name).is_file() or (model/name).stat().st_size==0:
            raise ValueError('Missing, empty or unsafe weight shard')
    return pin


def verify_reference(reference, tasks, manifest_hash):
    config=json.loads((reference/'run_config.json').read_text())
    if (config.get('model_id')!=tasks7.previous.MODEL_ID or config.get('manifest_sha256')!=manifest_hash
            or config.get('common_prompt')!=tasks7.COMMON or config.get('tasks')!=tasks):
        raise ValueError('Reference model, manifest, instructions or task definitions differ')
    digest=base.sha256((reference/'run_config.json').read_bytes())
    records={}
    for task in tasks:
        record=tasks7.checkpoint(reference,task,digest)
        if record is None or record['parse_status']!='valid' or record['finish_reason']=='length':
            raise ValueError('Expected all 16 completed and structurally valid 7B references')
        records[task['key']]=record['response_sha256']
    return records


def require_gpu_memory(total, free):
    # 27B BF16 weights alone occupy approximately 52 GiB. Keep inference headroom.
    if total < 75*2**30 or free < 65*2**30:
        raise RuntimeError('Use one GPU with >=75 GiB total and >=65 GiB free memory '
                           '(80 GB A100 or 96 GB RTX PRO 6000). A 40 GB GPU is too small for this BF16 run.')


def make_request(processor, image, task):
    row=task['row'];box=tasks7.crops.crop_box(image,task['box'])
    crop=image.crop(box)
    text=(tasks7.COMMON+f'\nOriginal canvas: {image.width} x {image.height}; aspect={image.width/image.height:.5f}. '
          f'This is ONE focus image, original pixel bounds={box}.\nTASK: '+task['instruction'])
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':text}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return prompt,crop,box


def run(args):
    from transformers import AutoProcessor
    raw,model,reference,output=(p.resolve() for p in (args.raw,args.model,args.reference,args.output))
    protected=[raw,model,reference,args.manifest.resolve()]+[p.resolve() for p in args.protect]
    if args.derived:protected.append(args.derived.resolve())
    tasks7.previous.protect_output(output,protected)
    if args.max_runtime_minutes<=0:raise ValueError('Expected positive runtime')
    verify_model(model)
    rows,manifest_hash=tasks7.previous.load_cases(args.manifest);tasks=tasks7.tasks_for(rows)
    reference_hashes=verify_reference(reference,tasks,manifest_hash)
    images={}
    for task in tasks:
        row=task['row']
        if row['image_id'] not in images:
            images[row['image_id']]=tasks7.previous.original_image(raw,row,args.derived)
    protected_hashes={}
    for folder in [reference]+[p.resolve() for p in args.protect]:
        if not folder.is_dir():raise ValueError('A protected previous-version directory is missing')
        for path in folder.rglob('*'):
            if path.is_file():protected_hashes[str(path)]=base.sha256(path.read_bytes())
    processor=AutoProcessor.from_pretrained(model,backend='torchvision',local_files_only=True,
                                           trust_remote_code=False,**PIXELS)
    max_input=0
    for task in tasks:
        prompt,image,box=make_request(processor,images[task['row']['image_id']],task)
        inputs=processor(text=[prompt],images=[image],padding=False,return_tensors='pt')
        length=int(inputs['input_ids'].shape[-1]);max_input=max(max_input,length)
        if length+task['max_tokens']>8192:raise ValueError('Input/output context budget exceeded')
    print(f'Verified pinned 27B model, 11 shard files, 5 originals and all 16 reference checkpoints.',flush=True)
    print(f'Same 16 tasks and output budgets; max input tokens: {max_input}. Mode: non-thinking.',flush=True)
    print('Sampling uses model-card non-thinking settings, rather than the previous greedy decoder.')
    if args.check_only:
        print('Preflight passed. No weights loaded, GPU required, outputs written or previous versions changed.');return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Use a BF16 GPU allocation')
    if torch.cuda.device_count()!=1:raise RuntimeError('Request exactly one large GPU for this runner')
    free,total=torch.cuda.mem_get_info(0);require_gpu_memory(total,free)
    print(f'GPU: {torch.cuda.get_device_name(0)}; total={total/2**30:.1f} GiB; free={free/2**30:.1f} GiB',flush=True)
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn');os.environ.setdefault('HF_HUB_OFFLINE','1')
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    engine_args={'model':str(model),'tokenizer':str(model),'dtype':'bfloat16','trust_remote_code':False,
                 'tensor_parallel_size':1,'max_model_len':8192,'max_num_seqs':1,'max_num_batched_tokens':8192,
                 'gpu_memory_utilization':.85,'limit_mm_per_prompt':{'image':1},'enable_prefix_caching':False,
                 'mm_processor_cache_gb':0,'generation_config':'vllm','seed':20261206,
                 'mm_processor_kwargs':dict(PIXELS,backend='torchvision')}
    config={'stage':'small_task_extraction_27b','model_id':MODEL_ID,'model_revision':REVISION,
            'manifest_sha256':manifest_hash,'reference_run_config_sha256':base.sha256((reference/'run_config.json').read_bytes()),
            'reference_response_hashes':reference_hashes,'protected_input_hashes':protected_hashes,
            'common_prompt':tasks7.COMMON,'tasks':tasks,'sampling':SAMPLING,'enable_thinking':False,
            'engine_args':engine_args,'packages':{n:version(n) for n in ('vllm','torch','transformers','Pillow')},
            'comparison_note':'Same cases/tasks/schemas/budgets; native vision processing and sampling differ. Not a model-size-only ablation.'}
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);config_path=output/'run_config.json'
        if config_path.exists() and json.loads(config_path.read_text())!=config:raise ValueError('Run settings changed: use new output directory')
        base.atomic_text(config_path,json.dumps(config,indent=2));config_hash=base.sha256(config_path.read_bytes())
        (output/'records').mkdir(exist_ok=True)
        pending=[t for t in tasks if tasks7.checkpoint(output,t,config_hash) is None]
        if not pending:print(json.dumps(tasks7.export(output,tasks,config_hash),indent=2));return
        started=time.monotonic();engine=LLM(**engine_args)
        for task in pending:
            if time.monotonic()-started>=args.max_runtime_minutes*60:
                print('Time budget reached. Rerun the same command to resume.');break
            prompt,image,box=make_request(processor,images[task['row']['image_id']],task);start=time.monotonic()
            sampling=SamplingParams(**SAMPLING,max_tokens=task['max_tokens'],
                                    structured_outputs=StructuredOutputsParams(json=task['schema']))
            completion=engine.generate([{'prompt':prompt,'multi_modal_data':{'image':image}}],sampling,use_tqdm=False)[0].outputs[0]
            text=completion.text.strip();value=None;error=None
            try:value=json.loads(text);tasks7.validate(value,task['schema'])
            except (ValueError,TypeError,KeyError) as exc:error=str(exc);value=None
            record={'task_key':task['key'],'kind':task['kind'],'pilot_number':task['row']['pilot_number'],
                    'image_id':task['row']['image_id'],'crop_box_pixels':list(box),'raw_response':text,
                    'response_sha256':base.sha256(text.encode()),'observation':value,
                    'parse_status':'valid' if error is None else 'invalid','parse_error':error,
                    'finish_reason':completion.finish_reason,'generated_tokens':len(completion.token_ids),
                    'generation_seconds':round(time.monotonic()-start,3),'run_config_sha256':config_hash,
                    'model_id':MODEL_ID,'model_revision':REVISION,'enable_thinking':False,
                    'reference_response_sha256':reference_hashes[task['key']],
                    'factual_review_status':'pending','training_pair_accepted':False}
            base.atomic_text(output/'records'/(task['key']+'.json'),json.dumps(record,indent=2))
            report=tasks7.export(output,tasks,config_hash)
            print(f'Extracted {report["saved_tasks"]}/16: {task["key"]}; parse={record["parse_status"]}; finish={completion.finish_reason}',flush=True)
        for name,digest in protected_hashes.items():
            if base.sha256(Path(name).read_bytes())!=digest:raise ValueError('A protected previous file changed during inference')
        print(json.dumps(tasks7.export(output,tasks,config_hash),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','raw','model','reference','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--protect',type=Path,action='append',default=[])
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--max-runtime-minutes',type=float,default=45)
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
