#!/usr/bin/env python3
"""Isolated EdiTikZ-9B reconstruction benchmark; never edits baseline outputs.

Measures sequential and batched vLLM on identical images on the same allocation.
Baseline Transformers timings are context, not a hardware-controlled comparison.
"""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import time

import run_editikz_curated as baseline


def select_cases(rows, reference, samples=16, seed=42):
    if samples < 2 or samples > len(rows):
        raise ValueError('Sample count must be between two and manifest size')
    groups = {True: [], False: []}
    for row in rows:
        saved = baseline.verified_record(reference, row)
        if saved is not None:
            groups[bool(saved['token_limit_reached'])].append((row, saved))
    rng = random.Random(seed)
    for key in groups:
        groups[key].sort(key=lambda pair: pair[0]['image_id'])
        rng.shuffle(groups[key])
    selected = groups[True][:samples // 2] + groups[False][:samples - samples // 2]
    chosen = {row['image_id'] for row, _ in selected}
    for pair in groups[True] + groups[False]:
        if len(selected) == samples:
            break
        if pair[0]['image_id'] not in chosen:
            selected.append(pair); chosen.add(pair[0]['image_id'])
    if len(selected) != samples:
        raise ValueError('Not enough verified baseline generations to benchmark')
    return sorted(selected, key=lambda pair: pair[0]['pilot_number'])


def validate_reference(config, revision, manifest_hash):
    required = {'model_id': baseline.EXPECTED_MODEL_ID, 'model_revision': revision,
                'manifest_sha256': manifest_hash, 'prompt': baseline.PROMPT,
                'image_size': [448, 448], 'image_resize': 'bicubic', 'base_seed': 42,
                'generation': {'max_new_tokens': 4096, 'do_sample': True, 'temperature': 0.2,
                               'top_p': 0.9, 'top_k': 50, 'repetition_penalty': 1.0, 'use_cache': True}}
    different = [key for key, value in required.items() if config.get(key) != value]
    if different:
        raise ValueError('Unexpected baseline configuration: ' + ', '.join(different))


def run(args):
    from transformers import AutoProcessor
    raw, model, reference, output = (p.resolve() for p in (args.raw, args.model, args.reference, args.output))
    protected = [raw, model, reference]
    if args.derived:
        protected.append(args.derived.resolve())
    if any(output.is_relative_to(path) for path in protected) or output.exists():
        raise ValueError('Use a new benchmark directory outside raw/model/baseline outputs')
    if (args.batch_size < 2 or args.max_num_seqs < args.batch_size or
            not 0 < args.gpu_memory_utilization < 1 or args.max_runtime_minutes <= 0):
        raise ValueError('Invalid batch size, sequence limit, memory fraction or time budget')
    rows, manifest_hash = baseline.load_manifest(args.manifest, args.expected_count)
    revision = baseline.load_model_revision(model)
    config_bytes = (reference / 'run_config.json').read_bytes()
    config = json.loads(config_bytes)
    validate_reference(config, revision['revision'], manifest_hash)
    architecture = json.loads((model / 'config.json').read_text()).get('architectures')
    if architecture != ['Qwen3_5ForConditionalGeneration']:
        raise ValueError('Unexpected local EdiTikZ architecture')
    cases = select_cases(rows, reference, args.samples)
    processor = AutoProcessor.from_pretrained(model, use_fast=False, min_pixels=448*448,
                                             max_pixels=448*448, local_files_only=True, trust_remote_code=False)
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': baseline.PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    images = [baseline.load_original(raw, row, args.derived) for row, _ in cases]
    inputs = processor(text=[prompt], images=[images[0]], padding=False, return_tensors='pt')
    packages = {name: version(name) for name in ('vllm', 'torch', 'transformers', 'Pillow')}
    if args.check_only:
        print('Packages:', packages)
        print('Architecture:', architecture)
        print('Benchmark figures:', len(cases), '; formerly truncated:', sum(r['token_limit_reached'] for _, r in cases))
        print('Input shapes:', {key: tuple(value.shape) for key, value in inputs.items()})
        print('Mode: <TASK_RECONSTRUCTION>; all selected image hashes verified.')
        print('Preflight passed. No weights loaded, outputs written or baseline checkpoints modified.')
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Run in a BF16 GPU allocation')
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    from vllm import LLM, SamplingParams
    started = time.monotonic()
    engine_args = {'model': str(model), 'tokenizer': str(model), 'dtype': 'bfloat16',
                   'trust_remote_code': False, 'tensor_parallel_size': 1,
                   'max_model_len': 8192, 'max_num_seqs': args.max_num_seqs,
                   'max_num_batched_tokens': 8192, 'gpu_memory_utilization': args.gpu_memory_utilization,
                   'limit_mm_per_prompt': {'image': 1},
                   'mm_processor_kwargs': {'min_pixels': 448*448, 'max_pixels': 448*448, 'use_fast': False},
                   'enable_prefix_caching': False, 'mm_processor_cache_gb': 0,
                   'generation_config': 'vllm', 'seed': 42, 'disable_log_stats': True}
    run_config = {'task': 'reconstruction', 'model_revision': revision['revision'],
                  'manifest_sha256': manifest_hash, 'reference_config_sha256': baseline.sha256(config_bytes),
                  'prompt': baseline.PROMPT, 'packages': packages, 'engine_args': engine_args,
                  'gpu': torch.cuda.get_device_name(0), 'batch_size': args.batch_size,
                  'sampling': {'max_tokens': 4096, 'temperature': 0.2, 'top_p': 0.9, 'top_k': 50,
                               'repetition_penalty': 1.0, 'seed': '42 + pilot_number'},
                  'note': 'Per-image seeds/settings match baseline, but kernels and library changes may change outputs.'}
    output.mkdir(parents=True, exist_ok=False)
    baseline.atomic_text(output / 'run_config.json', json.dumps(run_config, indent=2))
    baseline.atomic_text(output / 'reference_snapshot.jsonl', ''.join(json.dumps(record)+'\n' for _, record in cases))
    baseline.atomic_text(output / 'sample_manifest.jsonl', ''.join(json.dumps(row)+'\n' for row, _ in cases))
    summary = {'gpu': run_config['gpu'], 'model_revision': revision['revision'], 'modes': {},
               'reference_transformers_generation_seconds': round(sum(r['generation_seconds'] for _, r in cases), 3),
               'baseline_checkpoints_modified': 0,
               'note': 'Compare sequential and batched modes on this GPU. Baseline timings may come from different GPUs. '
                       'Successful compilation and scientific-content review remain required.'}
    try:
        print('Loading pinned EdiTikZ-9B into isolated vLLM engine...', flush=True)
        init = time.monotonic(); engine = LLM(**engine_args)
        summary['engine_initialization_seconds'] = round(time.monotonic()-init, 3)
        eos = processor.tokenizer.eos_token_id
        if eos is None:
            raise ValueError('Tokenizer lacks EOS')
        def params(row, max_tokens=4096):
            return SamplingParams(temperature=0.2, top_p=0.9, top_k=50, max_tokens=max_tokens,
                                  repetition_penalty=1.0, seed=42+row['pilot_number'], stop_token_ids=[eos])
        requests = [{'prompt': prompt, 'multi_modal_data': {'image': image}} for image in images]
        # Images/preflight are outside measured inference. Warm-up is also separate.
        for mode, step in (('sequential', 1), ('batched', args.batch_size)):
            if time.monotonic()-started >= args.max_runtime_minutes*60:
                summary['stop_reason'] = 'time_budget_reached'; break
            folder = output / mode; folder.mkdir()
            warm = time.monotonic()
            engine.generate(requests[:step], [params(row, 128) for row, _ in cases[:step]], use_tqdm=False)
            warm = time.monotonic()-warm
            records = []; measured = time.monotonic(); generation_seconds = 0.0
            for start in range(0, len(cases), step):
                if time.monotonic()-started >= args.max_runtime_minutes*60:
                    summary['stop_reason'] = 'time_budget_reached'; break
                group = cases[start:start+step]
                before = time.monotonic()
                results = engine.generate(requests[start:start+step], [params(row) for row, _ in group], use_tqdm=False)
                generation_seconds += time.monotonic()-before
                if len(results) != len(group):
                    raise ValueError('Unexpected generation result count')
                for (row, old), result in zip(group, results):
                    completion = result.outputs[0]; text = completion.text.strip(); tex = baseline.extract_tex(text)
                    name = f'{row["pilot_number"]:03d}-{row["image_id"]}'
                    record = dict(row, backend='vllm', task='reconstruction', mode=mode,
                                  model_revision=revision['revision'], generated_tokens=len(completion.token_ids),
                                  finish_reason=completion.finish_reason, token_limit_reached=completion.finish_reason=='length',
                                  complete_document_markers='\\begin{document}' in tex and '\\end{document}' in tex,
                                  tex_file=name+'.tex', raw_text_file=name+'.txt',
                                  tex_sha256=baseline.sha256(tex.encode()), raw_text_sha256=baseline.sha256(text.encode()),
                                  baseline_tex_sha256=old['tex_sha256'], compilation_status='not_run',
                                  visual_review_status='pending')
                    baseline.atomic_text(folder / record['tex_file'], tex)
                    baseline.atomic_text(folder / record['raw_text_file'], text)
                    baseline.atomic_text(folder / (name+'.json'), json.dumps(record, indent=2))
                    records.append(record)
                elapsed = time.monotonic()-measured
                baseline.atomic_text(folder / 'results.jsonl', ''.join(json.dumps(r)+'\n' for r in records))
                report = {'images': len(records), 'complete': len(records)==len(cases),
                          'warmup_seconds': round(warm,3), 'inference_and_save_seconds': round(elapsed,3),
                          'generation_call_seconds': round(generation_seconds,3),
                          'images_per_minute': round(len(records)*60/elapsed,3),
                          'output_tokens_per_second': round(sum(r['generated_tokens'] for r in records)/generation_seconds,3),
                          'token_limit_reached': sum(r['token_limit_reached'] for r in records),
                          'complete_document_markers': sum(r['complete_document_markers'] for r in records)}
                summary['modes'][mode] = report
                baseline.atomic_text(output / 'summary.json', json.dumps(summary,indent=2))
                print(f'{mode}: {len(records)}/{len(cases)}; {report["images_per_minute"]} images/min; '
                      f'{report["output_tokens_per_second"]} output tokens/s', flush=True)
        summary['complete'] = all(summary['modes'].get(mode,{}).get('complete',False) for mode in ('sequential','batched'))
        if summary['complete']:
            summary['measured_batch_speedup'] = round(summary['modes']['sequential']['inference_and_save_seconds'] /
                                                       summary['modes']['batched']['inference_and_save_seconds'],3)
    finally:
        summary['elapsed_seconds'] = round(time.monotonic()-started,3)
        baseline.atomic_text(output / 'summary.json', json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','raw','model','reference','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--samples',type=int,default=16)
    parser.add_argument('--expected-count',type=int,default=100)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--max-num-seqs',type=int,default=8)
    parser.add_argument('--gpu-memory-utilization',type=float,default=0.85)
    parser.add_argument('--max-runtime-minutes',type=float,default=105)
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
