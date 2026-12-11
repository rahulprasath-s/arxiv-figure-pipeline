#!/usr/bin/env python3
"""Image-grounded, versioned EdiTikZ retries; never modifies prior generations."""
import argparse
import json
import os
from pathlib import Path
import time
import run_editikz_curated as base


def select_cases(rows, feedback):
    lookup = {r['pilot_number']: r for r in rows}
    if not feedback or len({f['pilot_number'] for f in feedback}) != len(feedback):
        raise ValueError('Feedback must contain unique pilot numbers')
    cases = []
    for item in feedback:
        row = lookup[item['pilot_number']]
        if row['image_id'] != item['image_id'] or not item['feedback'].strip():
            raise ValueError('Feedback image identity mismatch or empty feedback')
        cases.append((row, item))
    return sorted(cases, key=lambda x: x[0]['pilot_number'])


def feedback_prompt(item):
    return (base.PROMPT + '\n\nReview feedback for this new reconstruction:\n' + item['feedback'] +
            '\nUse the supplied original image as the reference. Produce a complete, self-contained '
            'TikZ/PGFPlots document. Include required packages and libraries. Use vector drawing only; '
            'do not embed external raster images or access files. Keep code compact and avoid repeated '
            'overlapping objects. Match visible labels, ranges, colors and geometry. Visible curves may '
            'be approximated; do not invent claims about exact underlying data. Output only LaTeX.')


def run(args):
    rows, manifest_hash = base.load_manifest(args.manifest, 100)
    payload = args.feedback.read_bytes()
    cases = select_cases(rows, [json.loads(l) for l in payload.splitlines() if l.strip()])
    revision = base.load_model_revision(args.model)
    protected = [args.raw.resolve(), args.model.resolve(), args.reference.resolve()]
    if args.derived:
        protected.append(args.derived.resolve())
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError('Use a NEW output directory separate from all source inputs')
    for row, item in cases:
        old = base.verified_record(args.reference, row)
        if old is None or old['tex_sha256'] != item['baseline_tex_sha256']:
            raise ValueError('Baseline artifact or feedback parent hash mismatch')
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model, use_fast=False, min_pixels=448*448,
                                              max_pixels=448*448, local_files_only=True, trust_remote_code=False)
    images = [base.load_original(args.raw, row, args.derived) for row, _ in cases]
    prompts = []
    for (row, item), image in zip(cases, images):
        messages = [{'role':'user','content':[{'type':'image'},{'type':'text','text':feedback_prompt(item)}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = processor(text=[prompt], images=[image], return_tensors='pt')
        tokens = inputs['input_ids'].shape[-1]
        if tokens + args.max_new_tokens > 16384:
            raise ValueError('Prompt plus output budget exceeds context')
        prompts.append(prompt)
        print(f'Pilot {row["pilot_number"]}: original pixels verified; prompt {tokens}; output budget {args.max_new_tokens}', flush=True)
    if args.check_only:
        print('Preflight passed: reconstruction task, pinned model, original images and baseline hashes verified. No outputs written.')
        return
    import torch
    from vllm import LLM, SamplingParams
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 GPU allocation required')
    engine_args = dict(model=str(args.model), tokenizer=str(args.model), dtype='bfloat16', trust_remote_code=False,
                       tensor_parallel_size=1, max_model_len=16384, max_num_seqs=4, max_num_batched_tokens=8192,
                       gpu_memory_utilization=0.85, limit_mm_per_prompt={'image':1},
                       mm_processor_kwargs={'min_pixels':448*448,'max_pixels':448*448,'use_fast':False},
                       enable_prefix_caching=False, mm_processor_cache_gb=0, generation_config='vllm', seed=1042,
                       disable_log_stats=True)
    output.mkdir(parents=True, exist_ok=False)
    config = dict(task='reconstruction_with_review_feedback', model_revision=revision['revision'],
                  manifest_sha256=manifest_hash, feedback_sha256=base.sha256(payload), engine_args=engine_args,
                  max_new_tokens=args.max_new_tokens, gpu=torch.cuda.get_device_name(0),
                  seed_policy='1042 + pilot_number', previous_versions_modified=0)
    base.atomic_text(output/'run_config.json', json.dumps(config, indent=2))
    base.atomic_text(output/'feedback.jsonl', payload.decode())
    base.atomic_text(output/'prompts.jsonl', ''.join(json.dumps(dict(image_id=r['image_id'],pilot_number=r['pilot_number'],prompt=p))+'\n' for (r,_),p in zip(cases,prompts)))
    print('Loading pinned local EdiTikZ-9B with vLLM...', flush=True)
    started=time.monotonic(); engine=LLM(**engine_args)
    requests=[{'prompt':p,'multi_modal_data':{'image':im}} for p,im in zip(prompts,images)]
    sampling=[SamplingParams(temperature=0.2,top_p=0.9,top_k=50,max_tokens=args.max_new_tokens,
                             repetition_penalty=1.0,seed=1042+r['pilot_number'],
                             stop_token_ids=[processor.tokenizer.eos_token_id]) for r,_ in cases]
    results=engine.generate(requests,sampling,use_tqdm=True)
    if len(results)!=len(cases):
        raise ValueError('Unexpected output count')
    records=[]
    for (row,item),result in zip(cases,results):
        completion=result.outputs[0]; text=completion.text.strip(); tex=base.extract_tex(text)
        name=f'{row["pilot_number"]:03d}-{row["image_id"]}'
        record=dict(row, backend='vllm',task='reconstruction',model_revision=revision['revision'],
                    baseline_tex_sha256=item['baseline_tex_sha256'],feedback=item['feedback'],
                    feedback_sha256=config['feedback_sha256'],numeric_fidelity=item.get('numeric_fidelity'),
                    generated_tokens=len(completion.token_ids),finish_reason=completion.finish_reason,
                    token_limit_reached=completion.finish_reason=='length',
                    complete_document_markers='\\begin{document}' in tex and '\\end{document}' in tex,
                    tex_file=name+'.tex',raw_text_file=name+'.txt',tex_sha256=base.sha256(tex.encode()),
                    raw_text_sha256=base.sha256(text.encode()),compilation_status='not_run',visual_review_status='pending')
        base.atomic_text(output/record['tex_file'],tex)
        base.atomic_text(output/record['raw_text_file'],text)
        base.atomic_text(output/(name+'.json'),json.dumps(record,indent=2))
        records.append(record)
        print(f'Saved pilot {row["pilot_number"]}: {record["generated_tokens"]} tokens; truncated={record["token_limit_reached"]}',flush=True)
    base.atomic_text(output/'results.jsonl',''.join(json.dumps(r)+'\n' for r in records))
    summary=dict(images=len(records),complete=True,token_limit_reached=sum(r['token_limit_reached'] for r in records),
                 complete_document_markers=sum(r['complete_document_markers'] for r in records),
                 elapsed_seconds=round(time.monotonic()-started,2),previous_versions_modified=0,accepted_training_pairs=0)
    base.atomic_text(output/'summary.json',json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
    for row,item in cases:
        if base.verified_record(args.reference,row)['tex_sha256']!=item['baseline_tex_sha256']:
            raise RuntimeError('Baseline changed during retry')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','raw','model','reference','feedback','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--max-new-tokens',type=int,default=8192,choices=range(1,12289))
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
