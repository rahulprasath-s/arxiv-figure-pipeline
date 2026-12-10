#!/usr/bin/env python3
"""Eager-mode Qwen27B original/render/code feedback; previous versions are read-only."""
import argparse
import json
import os
from pathlib import Path
import time
from importlib.metadata import version
import generate_image65_qwen27b as generator

base=generator.base


def load_feedback(trial, reference, path, render_path):
    package=generator.load_package(trial)
    row=package['row']
    feedback=json.loads(path.read_text())
    old=base.verified_record(reference,row)
    if old is None or old.get('model_revision')!=generator.REVISION:
        raise ValueError('Previous Qwen generation missing, altered or wrong revision')
    if feedback.get('image_id')!=row['image_id'] or feedback.get('pilot_number')!=65:
        raise ValueError('Render feedback image identity mismatch')
    if (feedback.get('source_sha256')!=old['tex_sha256'] or
        feedback.get('reference_config_sha256')!=base.sha256((reference/'run_config.json').read_bytes())):
        raise ValueError('Render feedback does not match previous code/configuration')
    if feedback.get('status')!='compiled' or not feedback.get('feedback'):
        raise ValueError('Expected compiled-program visual feedback')
    if base.sha256(render_path.read_bytes())!=feedback.get('render_sha256'):
        raise ValueError('Previous render hash differs')
    if old.get('description_sha256')!=package['description_sha256']:
        raise ValueError('Previous generation used a different description')
    return package,old,feedback,(reference/old['tex_file']).read_text()


def make_prompt(package, code, feedback):
    return (generator.make_prompt(package)+'\n\n'
            'Refine the previous program using the two supplied images. '
            'IMAGE 1 is the ORIGINAL TARGET and is authoritative. '
            'IMAGE 2 is the PREVIOUS RENDER and contains known errors. '
            'Preserve all correct data, labels and scientific meaning. '
            'Fix the listed visual errors without deleting a category, bar or panel. '
            'The program already compiles: preserve standalone compilability. '
            'Output only the full corrected LaTeX document, not a patch. '
            'Draw vectors only; do not embed images or access external files.\n\n'
            'Reviewed visual feedback:\n'+'\n'.join('- '+item for item in feedback['feedback'])+
            '\n\nPrevious program that produced image 2:\n```latex\n'+code+'\n```')


def require_memory(total,free):
    if total<75*2**30 or free<65*2**30:
        raise RuntimeError('Use one 80 GB A100 or 96 GB RTX PRO 6000 for this BF16 repair')


def run(args):
    trial,reference,feedback_path,render_path,raw,model,output=(p.resolve() for p in
        (args.trial,args.reference,args.feedback,args.render,args.raw,args.model,args.output))
    protected=[trial,reference,feedback_path,render_path,raw,model]+[p.resolve() for p in args.protect]
    if args.derived:protected.append(args.derived.resolve())
    if output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError('Use a NEW output folder outside all protected input paths')
    for folder in args.protect:
        if not folder.is_dir():raise ValueError('Missing protected previous-run folder')
    generator.verify_model(model)
    package,old,feedback,code=load_feedback(trial,reference,feedback_path,render_path)
    row=package['row']
    from PIL import Image
    from transformers import AutoProcessor
    with Image.open(base.source_path(raw,row,args.derived)) as im:
        im.load();image=im.convert('RGB')
    if image.size!=(row['width'],row['height']):raise ValueError('Original dimensions differ')
    if base.sha256(f'{image.width}x{image.height}:RGB:'.encode()+image.tobytes())!=row['image_id']:
        raise ValueError('Original pixel identity differs')
    with Image.open(render_path) as im:
        im.load();rendered=im.convert('RGB')
    if list(rendered.size)!=feedback['render_dimensions']:
        raise ValueError('Previous render dimensions differ')
    images=[image,rendered]
    processor=AutoProcessor.from_pretrained(model,backend='torchvision',local_files_only=True,
                                           trust_remote_code=False,**generator.PIXELS)
    messages=[{'role':'user','content':[{'type':'text','text':'Image 1: original target.'},{'type':'image'},
                {'type':'text','text':'Image 2: previous erroneous render.'},{'type':'image'},
                {'type':'text','text':make_prompt(package,code,feedback)}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    tensors=processor(text=[prompt],images=images,return_tensors='pt')
    tokens=int(tensors['input_ids'].shape[-1])
    if tokens+args.max_new_tokens>16384:raise ValueError('Input/output context budget exceeded')
    print(f'Verified original image 65, same description, pinned 27B and previous render/visual feedback tied to parent code. Input tokens: {tokens}; output budget: {args.max_new_tokens}',flush=True)
    print(f'Image order: original target {image.size}, previous render {rendered.size}.',flush=True)
    print('Automatic two-image visual refinement; eager mode, native aspect ratios. No hand-edited TikZ supplied.',flush=True)
    if args.check_only:
        print('Preflight passed. No weights loaded, outputs written or previous versions changed.');return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.device_count()!=1:
        raise RuntimeError('Request exactly one BF16 GPU with at least 75 GiB total memory')
    free,total=torch.cuda.mem_get_info(0);require_memory(total,free)
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    from vllm import LLM,SamplingParams
    hashes=generator.snapshot(trial)|generator.snapshot(reference)
    for folder in args.protect:
        if not folder.is_dir():raise ValueError('Missing protected previous-run folder')
        hashes.update(generator.snapshot(folder.resolve()))
    hashes[str(feedback_path)]=base.sha256(feedback_path.read_bytes())
    hashes[str(render_path)]=base.sha256(render_path.read_bytes())
    sampling=dict(generator.SAMPLING,seed=110)
    config={'model_id':generator.MODEL_ID,'model_revision':generator.REVISION,
            'task':'original_render_description_code_visual_feedback','parent_tex_sha256':old['tex_sha256'],
            'feedback_sha256':hashes[str(feedback_path)],'render_sha256':hashes[str(render_path)],
            'image_order':['original_target','previous_render'],'description_sha256':package['description_sha256'],
            'prompt':prompt,'sampling':sampling,'enable_thinking':False,'max_new_tokens':args.max_new_tokens,'enforce_eager':True,
            'protected_hashes':hashes,'packages':{n:version(n) for n in ('vllm','torch','transformers','Pillow')}}
    output.mkdir(parents=True,exist_ok=False)
    base.atomic_text(output/'run_config.json',json.dumps(config,indent=2))
    engine=LLM(model=str(model),tokenizer=str(model),dtype='bfloat16',trust_remote_code=False,
               tensor_parallel_size=1,max_model_len=16384,max_num_seqs=1,max_num_batched_tokens=8192,
               gpu_memory_utilization=.85,limit_mm_per_prompt={'image':2},enable_prefix_caching=False,
               mm_processor_cache_gb=0,generation_config='vllm',seed=110,enforce_eager=True,
               mm_processor_kwargs=dict(generator.PIXELS,backend='torchvision'))
    eos=processor.tokenizer.eos_token_id
    if eos is None:raise ValueError('Missing EOS token')
    start=time.monotonic()
    completion=engine.generate([{'prompt':prompt,'multi_modal_data':{'image':images}}],
                              SamplingParams(**sampling,max_tokens=args.max_new_tokens,stop_token_ids=[eos]),use_tqdm=False)[0].outputs[0]
    text=completion.text.strip();tex=base.extract_tex(text);name='65-'+row['image_id']
    record=dict(row,backend='vllm',model_id=generator.MODEL_ID,model_revision=generator.REVISION,
                task='automatic_render_feedback_refinement',parent_tex_sha256=old['tex_sha256'],
                feedback_sha256=config['feedback_sha256'],render_sha256=config['render_sha256'],
                description_sha256=package['description_sha256'],
                generated_tokens=len(completion.token_ids),generation_seconds=round(time.monotonic()-start,3),
                finish_reason=completion.finish_reason,token_limit_reached=completion.finish_reason=='length',
                complete_document_markers='\\begin{document}' in tex and '\\end{document}' in tex,
                tex_file=name+'.tex',raw_text_file=name+'.txt',tex_sha256=base.sha256(tex.encode()),
                raw_text_sha256=base.sha256(text.encode()),compilation_status='not_run',
                visual_review_status='pending',training_pair_accepted=False,manual_code_repairs_applied=0)
    base.atomic_text(output/record['tex_file'],tex);base.atomic_text(output/record['raw_text_file'],text)
    base.atomic_text(output/(name+'.json'),json.dumps(record,indent=2))
    base.atomic_text(output/'results.jsonl',json.dumps(record)+'\n')
    for path,digest in hashes.items():
        if base.sha256(Path(path).read_bytes())!=digest:raise RuntimeError('Previous input changed: '+path)
    summary={'saved_generations':1,'token_limit_reached':record['token_limit_reached'],
             'compilation_status':'not_run','visual_review_status':'pending',
             'previous_files_verified_unchanged':len(hashes),'manual_code_repairs_applied':0,'accepted_training_pairs':0}
    base.atomic_text(output/'summary.json',json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('trial','reference','feedback','render','raw','model','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--protect',type=Path,action='append',default=[])
    parser.add_argument('--max-new-tokens',type=int,default=8192,choices=range(1,8193))
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
