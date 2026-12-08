#!/usr/bin/env python3
"""One versioned EdiTikZ correction using original + previous render + code.

Two-image feedback conditioning is experimental; compilation and visual review
are required before accepting any generated pair. No previous artifact is edited.
"""
import argparse
import json
import os
from pathlib import Path
import time

import run_editikz_curated as base

REVISION = '3068aa294b354af4c589a7f5067d3ea5368baa8e'


def build_prompt(package, code):
    return (base.PROMPT + '\nCorrect the supplied program using two images. '
            'Image 1 is the ORIGINAL target and is authoritative. Image 2 is the '
            'PREVIOUS RENDER and contains errors; do not copy those errors. '
            'Preserve the target data and labels. Return only a complete compact '
            'standalone vector TikZ/PGFPlots document with required packages. '
            'No external files, raster embedding or shell commands.\n'
            'Reviewed description:\n' + package['description'] + '\n'
            'Render-review feedback:\n' + '\n'.join('- ' + x for x in package['feedback']) +
            '\nPrevious program to correct:\n```latex\n' + code + '\n```')


def load_inputs(inputs, trial):
    package = json.loads((inputs / 'feedback.json').read_text())
    row = package['row']
    if row['pilot_number'] != 65:
        raise ValueError('This experiment is restricted to image 65')
    parent = trial / 'run-001' / 'image_plus_description'
    record = base.verified_record(parent, row)
    if record is None or record['tex_sha256'] != package['parent_tex_sha256']:
        raise ValueError('Previous generation identity/hash mismatch')
    if base.sha256((trial/'run-001'/'run_config.json').read_bytes()) != package['parent_config_sha256']:
        raise ValueError('Previous run configuration changed')
    description = json.loads((trial/'inputs'/'image65-description.json').read_text())
    if description['description'] != package['description'] or description['image_id'] != row['image_id']:
        raise ValueError('Description differs from original trial input')
    render = inputs / 'previous-render.png'
    if base.sha256(render.read_bytes()) != package['render_sha256']:
        raise ValueError('Render hash mismatch')
    return package, (parent / record['tex_file']).read_text(), render


def snapshot(folder):
    return {str(p): base.sha256(p.read_bytes()) for p in folder.rglob('*') if p.is_file()}


def run(args):
    trial, inputs, output = (p.resolve() for p in (args.trial, args.inputs, args.output))
    protected = [trial, inputs, args.raw.resolve(), args.model.resolve()]
    if args.derived:
        protected.append(args.derived.resolve())
    if output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError('Use a NEW output folder outside all protected input folders')
    if base.load_model_revision(args.model)['revision'] != REVISION:
        raise ValueError('Unexpected EdiTikZ model revision')
    package, code, render = load_inputs(inputs, trial)
    from PIL import Image
    from transformers import AutoProcessor
    original = base.load_original(args.raw, package['row'], args.derived)
    with Image.open(render) as im:
        im.load()
        rendered = im.convert('RGB').resize((448, 448), Image.Resampling.BICUBIC)
    processor = base.load_processor(args.model, AutoProcessor)
    messages = [{'role':'user','content':[
        {'type':'text','text':'Image 1: original target.'}, {'type':'image'},
        {'type':'text','text':'Image 2: previous erroneous render.'}, {'type':'image'},
        {'type':'text','text':build_prompt(package, code)}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    images = [original, rendered]
    tensors = processor(text=[prompt], images=images, return_tensors='pt')
    tokens = int(tensors['input_ids'].shape[-1])
    if tokens + args.max_new_tokens > 16384:
        raise ValueError('Input and output exceed context budget')
    print(f'Original, previous render/code and description verified; input tokens: {tokens}; output budget: {args.max_new_tokens}', flush=True)
    print('Experimental two-image feedback conditioning; outputs require compilation and factual review.', flush=True)
    if args.check_only:
        print('Preflight passed. No weights loaded, outputs written or previous versions changed.')
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 GPU allocation required')
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    from vllm import LLM, SamplingParams
    hashes = snapshot(trial) | snapshot(inputs)
    config = {'experiment':'image65_original_render_code_feedback', 'model_revision':REVISION,
              'feedback_sha256':base.sha256((inputs/'feedback.json').read_bytes()),
              'prompt':prompt, 'image_order':['original','previous_render'],
              'image_preprocessing':'Both square-resized to 448x448 bicubic',
              'max_new_tokens':args.max_new_tokens, 'seed':108, 'temperature':.2,
              'top_p':.9,'top_k':50,'protected_hashes':hashes}
    output.mkdir(parents=True, exist_ok=False)
    base.atomic_text(output/'run_config.json', json.dumps(config,indent=2))
    engine = LLM(model=str(args.model), tokenizer=str(args.model), dtype='bfloat16',
                 trust_remote_code=False, tensor_parallel_size=1, max_model_len=16384,
                 max_num_seqs=1, max_num_batched_tokens=8192, gpu_memory_utilization=.85,
                 limit_mm_per_prompt={'image':2}, enable_prefix_caching=False,
                 mm_processor_cache_gb=0, generation_config='vllm', seed=108,
                 mm_processor_kwargs={'min_pixels':448*448,'max_pixels':448*448,'use_fast':False})
    eos = processor.tokenizer.eos_token_id
    if eos is None:
        raise ValueError('Missing EOS token')
    params = SamplingParams(temperature=.2, top_p=.9, top_k=50, repetition_penalty=1.,
                            seed=108, max_tokens=args.max_new_tokens, stop_token_ids=[eos])
    start = time.monotonic()
    completion = engine.generate([{'prompt':prompt,'multi_modal_data':{'image':images}}],
                                 params, use_tqdm=False)[0].outputs[0]
    text = completion.text.strip(); tex = base.extract_tex(text)
    name = '65-' + package['row']['image_id']
    record = dict(package['row'], backend='vllm', task='reconstruction_with_render_feedback',
                  model_revision=REVISION, parent_tex_sha256=package['parent_tex_sha256'],
                  render_sha256=package['render_sha256'], generated_tokens=len(completion.token_ids),
                  generation_seconds=round(time.monotonic()-start,3), finish_reason=completion.finish_reason,
                  token_limit_reached=completion.finish_reason=='length',
                  complete_document_markers='\\begin{document}' in tex and '\\end{document}' in tex,
                  tex_file=name+'.tex', raw_text_file=name+'.txt', tex_sha256=base.sha256(tex.encode()),
                  raw_text_sha256=base.sha256(text.encode()), compilation_status='not_run',
                  visual_review_status='pending', training_pair_accepted=False)
    base.atomic_text(output/record['tex_file'],tex)
    base.atomic_text(output/record['raw_text_file'],text)
    base.atomic_text(output/(name+'.json'),json.dumps(record,indent=2))
    base.atomic_text(output/'results.jsonl',json.dumps(record)+'\n')
    for path, digest in hashes.items():
        if base.sha256(Path(path).read_bytes()) != digest:
            raise RuntimeError('Previous version changed: '+path)
    summary = {'saved_generations':1,'token_limit_reached':record['token_limit_reached'],
               'compilation_status':'not_run','visual_review_status':'pending',
               'previous_files_verified_unchanged':len(hashes),'accepted_training_pairs':0}
    base.atomic_text(output/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('trial','inputs','raw','model','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--max-new-tokens',type=int,default=4096,choices=range(1,8193))
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
