#!/usr/bin/env python3
"""Fresh image+description TikZ generation with pinned Qwen3.5-27B.

No earlier program, render, or repair feedback is supplied to the model.
Native aspect ratio and non-thinking sampling differ from EdiTikZ's setup;
this is a practical generator comparison, not a controlled model-only ablation.
"""
import argparse
import json
import os
from pathlib import Path
import time
from importlib.metadata import version
import run_editikz_curated as base

MODEL_ID = 'Qwen/Qwen3.5-27B'
REVISION = '81a287ca484a5e71148f5beb7f367bb5286d70f9'
PIXELS = {'min_pixels':128*28*28,'max_pixels':1024*28*28}
SAMPLING = dict(temperature=.7,top_p=.8,top_k=20,min_p=0.,presence_penalty=1.5,
                repetition_penalty=1.,seed=20261208)


def verify_model(model):
    pin=json.loads((model.parent/'Qwen3.5-27B.revision.json').read_text())
    if pin.get('model_id')!=MODEL_ID or pin.get('revision')!=REVISION:
        raise ValueError('Unexpected model pin')
    config=json.loads((model/'config.json').read_text())
    if config.get('architectures')!=['Qwen3_5ForConditionalGeneration']:
        raise ValueError('Unexpected architecture')
    index=json.loads((model/'model.safetensors.index.json').read_text())
    names=set(index['weight_map'].values())
    if len(names)!=11:raise ValueError('Expected 11 weight shards')
    for name in names:
        if Path(name).name!=name or not (model/name).is_file() or not (model/name).stat().st_size:
            raise ValueError('Missing or unsafe shard')


def load_package(trial):
    package=json.loads((trial/'inputs/image65-description.json').read_text())
    row=package['row']
    if row['pilot_number']!=65 or package['image_id']!=row['image_id']:
        raise ValueError('Expected image 65')
    if base.sha256(package['description'].encode())!=package['description_sha256']:
        raise ValueError('Description hash differs')
    config=json.loads((trial/'run-001/run_config.json').read_text())
    if config['description_package_sha256']!=base.sha256((trial/'inputs/image65-description.json').read_bytes()):
        raise ValueError('Description differs from EdiTikZ trial')
    return package


def make_prompt(package):
    row=package['row']
    return ('Reconstruct the supplied scientific figure as a complete self-contained '
            'LaTeX standalone TikZ/PGFPlots document. Output only LaTeX. Include '
            'all required packages and definitions. Draw vector objects only: do not '
            'embed images, load external data or execute shell commands. '
            f'Original canvas: {row["width"]} x {row["height"]} pixels. '
            'Match the original layout, aspect ratio, text, axes, ticks, numerical '
            'annotations and colors. Keep code compact. Use the original image '
            'for information not specified in the following reviewed description.\n\n'
            +package['description'])


def snapshot(folder):
    return {str(p):base.sha256(p.read_bytes()) for p in folder.rglob('*') if p.is_file()}


def require_gpu_memory(total, free):
    if total < 75*2**30 or free < 65*2**30:
        raise RuntimeError('Use an 80 GB A100 or 96 GB RTX PRO 6000; 40/48 GB cards are too small')


def run(args):
    trial,model,raw,output=(p.resolve() for p in (args.trial,args.model,args.raw,args.output))
    protected=[trial,model,raw]
    if args.derived:protected.append(args.derived.resolve())
    if output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError('Choose a NEW output folder outside all protected input folders')
    verify_model(model);package=load_package(trial);row=package['row']
    from PIL import Image
    from transformers import AutoProcessor
    with Image.open(base.source_path(raw,row,args.derived)) as im:
        im.load();image=im.convert('RGB')
    if image.size!=(row['width'],row['height']):raise ValueError('Original dimensions differ')
    if base.sha256(f'{image.width}x{image.height}:RGB:'.encode()+image.tobytes())!=row['image_id']:
        raise ValueError('Original pixel hash differs')
    processor=AutoProcessor.from_pretrained(model,backend='torchvision',local_files_only=True,
                                           trust_remote_code=False,**PIXELS)
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':make_prompt(package)}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    tensors=processor(text=[prompt],images=[image],return_tensors='pt')
    tokens=int(tensors['input_ids'].shape[-1])
    if tokens+args.max_new_tokens>16384:raise ValueError('Context budget exceeded')
    print(f'Verified model pin, 11 shards, original image 65 and identical description; input tokens: {tokens}; output budget: {args.max_new_tokens}',flush=True)
    print('Fresh generation; no previous TikZ or feedback supplied. Native aspect ratio; non-thinking mode.',flush=True)
    if args.check_only:
        print('Preflight passed. No weights loaded, outputs written or previous versions changed.');return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.device_count()!=1:
        raise RuntimeError('Request one BF16 GPU with at least 75 GiB total memory')
    free,total=torch.cuda.mem_get_info(0)
    require_gpu_memory(total,free)
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    from vllm import LLM,SamplingParams
    hashes=snapshot(trial)
    config={'model_id':MODEL_ID,'model_revision':REVISION,'prompt':prompt,'sampling':SAMPLING,
            'enable_thinking':False,'max_new_tokens':args.max_new_tokens,'vision_pixels':PIXELS,
            'image_id':row['image_id'],'image_size':list(image.size),
            'description_sha256':package['description_sha256'],'protected_hashes':hashes,
            'packages':{n:version(n) for n in ('vllm','torch','transformers','Pillow')},
            'comparison_note':'Same original and description; native preprocessing, prompt and sampling differ from EdiTikZ.'}
    output.mkdir(parents=True,exist_ok=False)
    base.atomic_text(output/'run_config.json',json.dumps(config,indent=2))
    engine=LLM(model=str(model),tokenizer=str(model),dtype='bfloat16',trust_remote_code=False,
               tensor_parallel_size=1,max_model_len=16384,max_num_seqs=1,max_num_batched_tokens=8192,
               gpu_memory_utilization=.85,limit_mm_per_prompt={'image':1},enable_prefix_caching=False,
               mm_processor_cache_gb=0,generation_config='vllm',seed=20261208,
               mm_processor_kwargs=dict(PIXELS,backend='torchvision'))
    eos=processor.tokenizer.eos_token_id
    if eos is None:raise ValueError('Missing EOS token')
    start=time.monotonic()
    completion=engine.generate([{'prompt':prompt,'multi_modal_data':{'image':image}}],
                              SamplingParams(**SAMPLING,max_tokens=args.max_new_tokens,stop_token_ids=[eos]),use_tqdm=False)[0].outputs[0]
    text=completion.text.strip();tex=base.extract_tex(text);name='65-'+row['image_id']
    record=dict(row,backend='vllm',model_id=MODEL_ID,model_revision=REVISION,task='image_plus_description_to_tikz',
                generated_tokens=len(completion.token_ids),generation_seconds=round(time.monotonic()-start,3),
                finish_reason=completion.finish_reason,token_limit_reached=completion.finish_reason=='length',
                complete_document_markers='\\begin{document}' in tex and '\\end{document}' in tex,
                tex_file=name+'.tex',raw_text_file=name+'.txt',tex_sha256=base.sha256(tex.encode()),
                raw_text_sha256=base.sha256(text.encode()),description_sha256=package['description_sha256'],
                compilation_status='not_run',visual_review_status='pending',training_pair_accepted=False)
    base.atomic_text(output/record['tex_file'],tex);base.atomic_text(output/record['raw_text_file'],text)
    base.atomic_text(output/(name+'.json'),json.dumps(record,indent=2))
    base.atomic_text(output/'results.jsonl',json.dumps(record)+'\n')
    for p,h in hashes.items():
        if base.sha256(Path(p).read_bytes())!=h:raise RuntimeError('Previous source changed: '+p)
    summary={'saved_generations':1,'token_limit_reached':record['token_limit_reached'],
             'compilation_status':'not_run','visual_review_status':'pending',
             'previous_files_verified_unchanged':len(hashes),'accepted_training_pairs':0}
    base.atomic_text(output/'summary.json',json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('trial','model','raw','output'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--max-new-tokens',type=int,default=8192,choices=range(1,8193))
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
