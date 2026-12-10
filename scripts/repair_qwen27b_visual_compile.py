#!/usr/bin/env python3
"""Eager-mode compiler repair of visual refinement; retain all previous versions."""
import argparse
import json
import os
import re
from pathlib import Path
import time
from importlib.metadata import version
import generate_image65_qwen27b as generator

base=generator.base


def load_feedback(trial, reference, path):
    package=generator.load_package(trial)
    row=package['row']
    feedback=json.loads(path.read_text())
    old=base.verified_record(reference,row)
    if old is None or old.get('model_revision')!=generator.REVISION:
        raise ValueError('Previous Qwen generation missing, altered or wrong revision')
    if feedback.get('image_id')!=row['image_id'] or feedback.get('pilot_number')!=65:
        raise ValueError('Compiler feedback image identity mismatch')
    if (feedback.get('source_sha256')!=old['tex_sha256'] or
        feedback.get('reference_config_sha256')!=base.sha256((reference/'run_config.json').read_bytes())):
        raise ValueError('Compiler feedback does not match previous code/configuration')
    if feedback.get('status')!='compilation_failed' or not feedback.get('compiler_errors'):
        raise ValueError('Expected saved compiler failure evidence')
    if not isinstance(feedback.get('visual_requirements'),list) or not feedback['visual_requirements']:
        raise ValueError('Missing reviewed visual requirements')
    if old.get('description_sha256')!=package['description_sha256']:
        raise ValueError('Previous generation used a different description')
    return package,old,feedback,(reference/old['tex_file']).read_text()


def extract_document(text):
    """Extract one complete document verbatim, rejecting ambiguous alternatives."""
    blocks=re.findall(r'```(?:latex|tex)\s*\n(.*?)\n```',text,re.S|re.I)
    if len(blocks)>1:raise ValueError('Multiple code blocks: no document selected')
    candidate=blocks[0] if blocks else text
    starts=list(re.finditer(r'\\documentclass(?:\[|\{)',candidate))
    ends=list(re.finditer(r'\\end\{document\}',candidate))
    if len(starts)!=1 or len(ends)!=1 or ends[0].end()<=starts[0].start():
        raise ValueError('Expected exactly one complete standalone document')
    return candidate[starts[0].start():ends[0].end()]


def make_prompt(package, code, feedback):
    return (generator.make_prompt(package)+'\n\n'
            'Repair the previous program below so that it compiles as a complete '
            'standalone document. The compiler diagnostics are supplied as evidence. '
            'Preserve the target data, labels and scientific meaning; do not remove '
            'the figure or skip a panel to suppress errors. Use the original image '
            'and reviewed description to resolve intent. Check coordinate syntax '
            'and definitions throughout the document. Remove abandoned alternative plotting attempts; return one coherent implementation with exactly three bars per panel. Output only the full corrected '
            'LaTeX, without explanations or diff markers. Do not execute external '
            'commands or embed images.\n\nKeep these reviewed visual requirements while fixing compilation:\n'+
            '\n'.join('- '+x for x in feedback['visual_requirements'])+'\n\nCompiler errors:\n'+
            '\n'.join(feedback['compiler_errors'])+'\n\nCompiler error context:\n'+
            feedback.get('compiler_context','')+'\n\nPrevious generated program:\n```latex\n'+code+'\n```')


def require_memory(total,free):
    if total<75*2**30 or free<65*2**30:
        raise RuntimeError('Use one 80 GB A100 or 96 GB RTX PRO 6000 for this BF16 repair')


def run(args):
    trial,reference,feedback_path,raw,model,output=(p.resolve() for p in
        (args.trial,args.reference,args.feedback,args.raw,args.model,args.output))
    protected=[trial,reference,feedback_path,raw,model]+[p.resolve() for p in args.protect]
    if args.derived:protected.append(args.derived.resolve())
    if output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError('Use a NEW output folder outside all protected input paths')
    for folder in args.protect:
        if not folder.is_dir():raise ValueError('Missing protected previous-run folder')
    generator.verify_model(model)
    package,old,feedback,code=load_feedback(trial,reference,feedback_path)
    row=package['row']
    from PIL import Image
    from transformers import AutoProcessor
    with Image.open(base.source_path(raw,row,args.derived)) as im:
        im.load();image=im.convert('RGB')
    if image.size!=(row['width'],row['height']):raise ValueError('Original dimensions differ')
    if base.sha256(f'{image.width}x{image.height}:RGB:'.encode()+image.tobytes())!=row['image_id']:
        raise ValueError('Original pixel identity differs')
    processor=AutoProcessor.from_pretrained(model,backend='torchvision',local_files_only=True,
                                           trust_remote_code=False,**generator.PIXELS)
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':make_prompt(package,code,feedback)}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    tensors=processor(text=[prompt],images=[image],return_tensors='pt')
    tokens=int(tensors['input_ids'].shape[-1])
    if tokens+args.max_new_tokens>16384:raise ValueError('Input/output context budget exceeded')
    print(f'Verified original image 65, same description, pinned 27B and compiler evidence tied to previous code. Input tokens: {tokens}; output budget: {args.max_new_tokens}',flush=True)
    print('Automatic compiler-feedback repair; eager mode disables torch.compile and CUDA graphs. No hand-edited TikZ supplied.',flush=True)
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
    sampling=dict(generator.SAMPLING,seed=111)
    config={'model_id':generator.MODEL_ID,'model_revision':generator.REVISION,
            'task':'compiler_repair_of_visual_refinement','parent_tex_sha256':old['tex_sha256'],
            'feedback_sha256':hashes[str(feedback_path)],'description_sha256':package['description_sha256'],
            'prompt':prompt,'sampling':sampling,'enable_thinking':False,'max_new_tokens':args.max_new_tokens,'enforce_eager':True,
            'protected_hashes':hashes,'packages':{n:version(n) for n in ('vllm','torch','transformers','Pillow')}}
    output.mkdir(parents=True,exist_ok=False)
    base.atomic_text(output/'run_config.json',json.dumps(config,indent=2))
    engine=LLM(model=str(model),tokenizer=str(model),dtype='bfloat16',trust_remote_code=False,
               tensor_parallel_size=1,max_model_len=16384,max_num_seqs=1,max_num_batched_tokens=8192,
               gpu_memory_utilization=.85,limit_mm_per_prompt={'image':1},enable_prefix_caching=False,
               mm_processor_cache_gb=0,generation_config='vllm',seed=111,enforce_eager=True,
               mm_processor_kwargs=dict(generator.PIXELS,backend='torchvision'))
    eos=processor.tokenizer.eos_token_id
    if eos is None:raise ValueError('Missing EOS token')
    start=time.monotonic()
    completion=engine.generate([{'prompt':prompt,'multi_modal_data':{'image':image}}],
                              SamplingParams(**sampling,max_tokens=args.max_new_tokens,stop_token_ids=[eos]),use_tqdm=False)[0].outputs[0]
    text=completion.text.strip();name='65-'+row['image_id']
    base.atomic_text(output/(name+'.txt'),text)
    tex=extract_document(text)
    record=dict(row,backend='vllm',model_id=generator.MODEL_ID,model_revision=generator.REVISION,
                task='automatic_compiler_repair_of_visual_refinement',parent_tex_sha256=old['tex_sha256'],
                feedback_sha256=config['feedback_sha256'],description_sha256=package['description_sha256'],
                generated_tokens=len(completion.token_ids),generation_seconds=round(time.monotonic()-start,3),
                finish_reason=completion.finish_reason,token_limit_reached=completion.finish_reason=='length',
                complete_document_markers='\\begin{document}' in tex and '\\end{document}' in tex,
                tex_file=name+'.tex',raw_text_file=name+'.txt',tex_sha256=base.sha256(tex.encode()),
                raw_text_sha256=base.sha256(text.encode()),compilation_status='not_run',
                visual_review_status='pending',training_pair_accepted=False,manual_code_repairs_applied=0,
                document_extraction='Single complete document copied verbatim; prose and fences outside it omitted')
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
    for key in ('trial','reference','feedback','raw','model','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--protect',type=Path,action='append',default=[])
    parser.add_argument('--max-new-tokens',type=int,default=8192,choices=range(1,8193))
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
