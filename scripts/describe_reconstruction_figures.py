#!/usr/bin/env python3
"""Stage one of a description-first experiment; no TikZ generation or acceptance.

Uses full RGB originals with bounded dynamic resolution, not the EdiTikZ square
resize. Stores separate, resumable VLM descriptions with input/model provenance.
Run --check-only on a login node; inference requires a GPU allocation.
"""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re
import time

import run_editikz_curated as baseline

MODEL_ID = 'Qwen/Qwen2.5-VL-7B-Instruct'
PROMPT = '''Describe the visible scientific figure so another model can reconstruct it in TikZ.
Do not generate code. Use these sections:
1. Canvas and panels: aspect ratio, number of panels, arrangement and panel labels.
2. Exact visible text: transcribe titles, labels, units, subscripts, superscripts,
   legends and annotations. Distinguish uppercase/lowercase and Greek symbols.
3. Geometry and layout: objects, shapes, relative positions, borders, fills,
   line styles, colours and layering. Give approximate normalized positions.
4. Scientific content:
   For plots: axis limits, linear/log scales, tick values, every series and its
   legend mapping, visible sampled values, trends, peaks, error bars and bands.
   For diagrams: nodes and their labels, directed edges with explicit source and
   destination, arrowheads, groups, equations and mathematical factors.
5. Uncertainty: list illegible text and details that cannot be recovered reliably.
Use only this image. Do not invent underlying data, hidden connections, labels or
scientific explanations. Mark pixel-estimated values as approximate; do not claim
they are exact measurements. Preserve factors such as rho and powers of ten.
Distinguish observed content from uncertain inference. Keep the description
within about 900 words. This is a reconstruction specification, not a short caption.'''


def select_development(rows, per_type=10, seed=20261206):
    if len({r['image_id'] for r in rows}) != len(rows):
        raise ValueError('Repeated input identity')
    selected = []
    rng = random.Random(seed)
    for kind in ('plot', 'diagram'):
        group = sorted((r for r in rows if r['figure_type'] == kind), key=lambda r: r['image_id'])
        if len(group) < per_type:
            raise ValueError('Not enough cases for ' + kind)
        rng.shuffle(group)
        selected.extend(group[:per_type])
    if len({r['paper_id'] for r in selected}) != len(selected):
        raise ValueError('Expected distinct papers')
    return sorted(selected, key=lambda r: r['pilot_number'])


def load_cases(path):
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if len(rows) != 20 or len({r['image_id'] for r in rows}) != 20:
        raise ValueError('Expected exactly 20 unique development images')
    if len({r['pilot_number'] for r in rows}) != 20 or len({r['paper_id'] for r in rows}) != 20:
        raise ValueError('Repeated pilot number or paper')
    if Counter(r['figure_type'] for r in rows) != {'plot': 10, 'diagram': 10}:
        raise ValueError('Expected 10 plots and 10 diagrams')
    for row in rows:
        if (row.get('curation_decision') != 'keep_candidate' or
                not re.fullmatch(r'[0-9a-f]{64}', row['image_id']) or
                not re.fullmatch(r'[0-9a-f]{64}', row['baseline_tex_sha256'])):
            raise ValueError('Unexpected candidate identity or baseline provenance')
    return rows, baseline.sha256(payload)


def original_image(raw, row, derived=None):
    from PIL import Image
    path = baseline.source_path(raw, row, derived)
    with Image.open(path) as source:
        source.load()
        im = source.convert('RGB')
    if im.size != (row['width'], row['height']):
        raise ValueError('Source dimensions changed')
    digest = baseline.sha256(f'{im.width}x{im.height}:RGB:'.encode() + im.tobytes())
    if digest != row['image_id']:
        raise ValueError('Source pixel hash mismatch: ' + row['image_id'])
    return im


def protect_output(output, protected):
    for path in protected:
        path = path.resolve()
        if output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError('Output overlaps a protected input directory')


def cached_record(output, row):
    path = output / 'records' / (row['image_id'] + '.json')
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if (record['image_id'] != row['image_id'] or
            record['pilot_number'] != row['pilot_number'] or
            record['baseline_tex_sha256'] != row['baseline_tex_sha256'] or
            record['description_sha256'] != baseline.sha256(record['description'].encode()) or
            not record['description'].strip()):
        raise ValueError('Checkpoint corrupt or identity changed: ' + str(path))
    config = output / 'run_config.json'
    if config.exists() and record['run_config_sha256'] != baseline.sha256(config.read_bytes()):
        raise ValueError('Checkpoint configuration hash mismatch')
    return record


def export(output, rows):
    records = [r for row in rows if (r := cached_record(output, row)) is not None]
    baseline.atomic_text(output / 'descriptions.jsonl', ''.join(json.dumps(r) + '\n' for r in records))
    truncated = sum(r['finish_reason'] == 'length' for r in records)
    summary = {'selected': len(rows), 'saved': len(records), 'remaining': len(rows)-len(records),
               'truncated_descriptions': truncated, 'complete': len(rows)==len(records),
               'ready_for_description_review': len(rows)==len(records) and truncated==0,
               'tikz_generated': 0, 'training_pairs_accepted': 0, 'raw_images_modified': 0,
               'status': 'unverified_model_descriptions_require_review'}
    baseline.atomic_text(output / 'summary.json', json.dumps(summary, indent=2))
    return summary


def run(args):
    from transformers import AutoProcessor
    raw, model, reference, output = (p.resolve() for p in (args.raw, args.model, args.reference, args.output))
    protected = [raw, model, reference, args.manifest.resolve()]
    if args.derived:
        protected.append(args.derived.resolve())
    protect_output(output, protected)
    if args.batch_size < 1 or args.batch_size > 8 or args.max_runtime_minutes <= 0:
        raise ValueError('Expected batch size 1-8 and positive runtime')
    rows, manifest_hash = load_cases(args.manifest)
    revision = json.loads((model.parent / 'Qwen2.5-VL-7B-Instruct.revision.json').read_text())
    if revision.get('model_id') != MODEL_ID or not re.fullmatch(r'[0-9a-f]{40}', str(revision.get('revision', ''))):
        raise ValueError('Expected pinned Qwen captioner revision')
    # Verify original baseline artifacts and all original images before GPU loading.
    images = []
    for row in rows:
        old = baseline.verified_record(reference, row)
        if old is None or old['tex_sha256'] != row['baseline_tex_sha256']:
            raise ValueError('Original baseline checkpoint is missing or changed')
        images.append(original_image(raw, row, args.derived))
    processor = AutoProcessor.from_pretrained(model, backend='torchvision', local_files_only=True,
                                             trust_remote_code=False, min_pixels=256*28*28,
                                             max_pixels=1024*28*28)
    messages = [{'role':'user','content':[{'type':'image'},{'type':'text','text':PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt]*2, images=images[:2], padding=True, return_tensors='pt')
    if args.check_only:
        print('Verified 20 original images and 20 untouched baseline checkpoints.')
        print('Input shapes:', {key: tuple(value.shape) for key,value in inputs.items()})
        print('Stage: describe only; full originals, dynamic resolution; no TikZ generation.')
        print('Preflight passed. No weights loaded, outputs written or source files modified.')
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Inference requires a BF16 GPU allocation')
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from vllm import LLM, SamplingParams
    config = {'stage':'describe','model_id':MODEL_ID,'model_revision':revision['revision'],
              'manifest_sha256':manifest_hash,'prompt':PROMPT,'raw':str(raw),'reference':str(reference),
              'pixels':{'min':256*28*28,'max':1024*28*28},
              'sampling':{'temperature':0.0,'max_tokens':2048,'seed':20261206},
              'batch_size':args.batch_size,
              'packages':{name:version(name) for name in ('vllm','torch','transformers','Pillow')}}
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = output / 'run_config.json'
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError('Settings changed: use a new output directory')
        baseline.atomic_text(config_path, json.dumps(config, indent=2))
        (output / 'records').mkdir(exist_ok=True)
        pending = [(row,im) for row,im in zip(rows,images) if cached_record(output,row) is None]
        print(f'Selected 20; cached {20-len(pending)}; remaining {len(pending)}', flush=True)
        if not pending:
            print(json.dumps(export(output,rows),indent=2)); return
        started = time.monotonic()
        engine = LLM(model=str(model), tokenizer=str(model), dtype='bfloat16', trust_remote_code=False,
                     max_model_len=8192, max_num_seqs=args.batch_size, max_num_batched_tokens=8192,
                     gpu_memory_utilization=0.85, tensor_parallel_size=1,
                     limit_mm_per_prompt={'image':1}, enable_prefix_caching=False,
                     mm_processor_cache_gb=0, generation_config='vllm', seed=20261206,
                     mm_processor_kwargs={'min_pixels':256*28*28,'max_pixels':1024*28*28,
                                          'backend':'torchvision'})
        sampling = SamplingParams(temperature=0, max_tokens=2048, seed=20261206)
        for start in range(0,len(pending),args.batch_size):
            if time.monotonic()-started >= args.max_runtime_minutes*60:
                print('Time budget reached. Rerun the same command to resume.'); break
            group = pending[start:start+args.batch_size]
            requests = [{'prompt':prompt,'multi_modal_data':{'image':im}} for row,im in group]
            before = time.monotonic()
            results = engine.generate(requests,sampling,use_tqdm=False)
            elapsed = time.monotonic()-before
            if len(results) != len(group):
                raise ValueError('Unexpected result count')
            for (row,im), result in zip(group,results):
                completion = result.outputs[0]; description = completion.text.strip()
                if not description:
                    raise ValueError('Empty description; resume will retry unsaved cases')
                record = dict(row, description=description,
                              description_sha256=baseline.sha256(description.encode()),
                              captioner_model_id=MODEL_ID, captioner_revision=revision['revision'],
                              generated_tokens=len(completion.token_ids), finish_reason=completion.finish_reason,
                              batch_generation_seconds=round(elapsed,3), batch_size=len(group),
                              description_review_status='pending', training_pair_accepted=False,
                              run_config_sha256=baseline.sha256(config_path.read_bytes()))
                baseline.atomic_text(output/'records'/(row['image_id']+'.json'),json.dumps(record,indent=2))
            report = export(output,rows)
            print(f'Described {report["saved"]}/20; truncated {report["truncated_descriptions"]}',flush=True)
        print(json.dumps(export(output,rows),indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','raw','model','reference','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--max-runtime-minutes',type=float,default=45)
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
