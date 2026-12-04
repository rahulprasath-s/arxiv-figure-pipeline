#!/usr/bin/env python3
"""Offline, one-GPU EdiTikZ reconstruction. Saves code; does not compile it.

Follows the EdiTikZ-9B model-card prompt and 448x448 image preprocessing.
Only JSON records written after all artifacts are saved count as checkpoints.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path, PurePosixPath
import re
import time

PROMPT = (
    '<TASK_RECONSTRUCTION>\n'
    'This is an image of a scientific figure. Reconstruct it in TikZ.\n'
    'Wrap your code using \\documentclass[tikz]{standalone}, and include '
    '\\begin{document} ... \\end{document}. Only output valid LaTeX code '
    'with no extra text.'
)
EXPECTED_MODEL_ID = 'nllg/EdiTikZ-9B'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def extract_tex(text):
    text = text.strip()
    match = re.fullmatch(r'```(?:latex|tex)?\s*\n(.*?)\n```', text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def source_path(raw, row):
    relative = PurePosixPath(row['file_name'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe source path')
    base = (raw / 'images').resolve()
    path = base / relative
    if path.is_symlink() or not path.resolve().is_relative_to(base):
        raise ValueError('Source path escapes raw images')
    return path


def load_manifest(path):
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if len(rows) != 20 or len({r['image_id'] for r in rows}) != 20:
        raise ValueError('Expected exactly 20 unique pilot images')
    if len({r['pilot_number'] for r in rows}) != 20:
        raise ValueError('Pilot numbers must be unique')
    for row in rows:
        if row['selection_status'] != 'user_confirmed':
            raise ValueError('Pilot selection is not confirmed')
        if not re.fullmatch(r'[0-9a-f]{64}', row['image_id']):
            raise ValueError('Expected a SHA256 image ID')
    return sorted(rows, key=lambda row: row['pilot_number']), sha256(payload)


def load_original(raw, row):
    from PIL import Image
    path = source_path(raw, row)
    with Image.open(path) as original:
        original.load()
        image = original.convert('RGB')
    if image.size != (row['width'], row['height']):
        raise ValueError(f'Unexpected dimensions for pilot {row["pilot_number"]}')
    identity = sha256(f'{image.width}x{image.height}:RGB:'.encode() + image.tobytes())
    if identity != row['image_id']:
        raise ValueError(f'Pixel identity mismatch for pilot {row["pilot_number"]}')
    # Keep originals unchanged; square resize follows the model card.
    return image.resize((448, 448), Image.Resampling.BICUBIC)


def artifacts_valid(output, record):
    for field in ('tex', 'raw_text'):
        name = record[field + '_file']
        if Path(name).name != name:
            return False
        path = output / name
        if not path.is_file() or sha256(path.read_bytes()) != record[field + '_sha256']:
            return False
    return True


def load_model_revision(model_dir):
    revision = json.loads((model_dir.parent / 'EdiTikZ-9B.revision.json').read_text())
    if (revision.get('model_id') != EXPECTED_MODEL_ID or
            not re.fullmatch(r'[0-9a-f]{40}', str(revision.get('revision', '')))):
        raise ValueError('Expected the pinned nllg/EdiTikZ-9B revision record')
    return revision


def load_processor(model_dir, processor_class):
    return processor_class.from_pretrained(
        model_dir, use_fast=False, min_pixels=448*448, max_pixels=448*448,
        local_files_only=True, trust_remote_code=False)


def run(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    if not 1 <= args.limit <= 20 or args.max_new_tokens < 1:
        raise ValueError('limit must be 1..20; max-new-tokens must be positive')
    raw, model_dir, output = args.raw.resolve(), args.model.resolve(), args.output.resolve()
    if output.is_relative_to(raw) or output.is_relative_to(model_dir):
        raise ValueError('Outputs must be outside raw images and model files')
    rows, manifest_hash = load_manifest(args.manifest)
    revision = load_model_revision(model_dir)
    for row in rows:
        if not source_path(raw, row).is_file():
            raise FileNotFoundError(source_path(raw, row))
    if args.check_only:
        processor = load_processor(model_dir, AutoProcessor)
        for row in rows:
            image = load_original(raw, row)
            if row == rows[0]:
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': image}, {'type': 'text', 'text': PROMPT}]}]
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                inputs = processor(text=[text], images=[image], padding=False, return_tensors='pt')
                print('Processor input shapes:', {key: tuple(value.shape) for key, value in inputs.items()}, flush=True)
        print('Preflight passed: pinned 9B revision, all 20 original image hashes, processor and image tokenization.', flush=True)
        print('No weights loaded, no GPU allocation needed, no generated outputs written.', flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU visible. Run inside a Slurm GPU allocation.')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This pilot requires a GPU with BF16 support.')
    config = {'model': str(model_dir), 'model_id': EXPECTED_MODEL_ID,
              'model_revision': revision['revision'],
              'manifest_sha256': manifest_hash, 'raw': str(raw), 'prompt': PROMPT,
              'image_size': [448, 448], 'image_resize': 'bicubic',
              'generation': {'max_new_tokens': args.max_new_tokens, 'do_sample': True,
                             'temperature': 0.2, 'top_p': 0.9, 'top_k': 50,
                             'repetition_penalty': 1.0, 'use_cache': True},
              'base_seed': 42, 'dtype': 'bfloat16', 'attention': 'sdpa',
              'packages': {name: version(name) for name in ('torch', 'transformers', 'accelerate', 'Pillow')}}
    output.mkdir(parents=True, exist_ok=True)
    config_file = output / 'run_config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError('Run settings changed. Use a different output directory.')
    atomic_text(config_file, json.dumps(config, indent=2))
    selected = rows[:args.limit]
    pending = []
    for row in selected:
        name = f'{row["pilot_number"]:02d}-{row["image_id"]}'
        checkpoint = output / f'{name}.json'
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if saved.get('image_id') == row['image_id'] and artifacts_valid(output, saved):
                print(f'Skipping verified checkpoint: pilot {row["pilot_number"]}', flush=True)
                continue
        pending.append((row, name))
    print(f'GPU: {torch.cuda.get_device_name(0)}; requested {len(selected)}; remaining {len(pending)}', flush=True)
    if pending:
        print('Loading pinned local model (network disabled)...', flush=True)
        processor = load_processor(model_dir, AutoProcessor)
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, device_map={'': 0},
            attn_implementation='sdpa', local_files_only=True, trust_remote_code=False)
        model.eval()
        tokenizer = processor.tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        if tokenizer.eos_token_id is None:
            raise ValueError('Tokenizer has no EOS token')
        model.config.eos_token_id = tokenizer.eos_token_id
        model.config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        for row, name in pending:
            image = load_original(raw, row)
            messages = [{'role': 'user', 'content': [
                {'type': 'image', 'image': image}, {'type': 'text', 'text': PROMPT}]}]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = processor(text=[text], images=[image], padding=False, return_tensors='pt')
            inputs = {key: value.to('cuda:0') for key, value in inputs.items()}
            seed = 42 + row['pilot_number']
            set_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.monotonic()
            print(f'Generating pilot {row["pilot_number"]}/20: {row["figure_type"]}', flush=True)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, **config['generation'], eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            tokens = generated[:, inputs['input_ids'].shape[1]:]
            raw_text = processor.batch_decode(tokens, skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)[0].strip()
            tex = extract_tex(raw_text)
            reached_limit = tokens.shape[1] >= args.max_new_tokens and int(tokens[0, -1]) != tokenizer.eos_token_id
            record = dict(row, seed=seed, generated_tokens=tokens.shape[1],
                          generation_seconds=round(elapsed, 3), token_limit_reached=bool(reached_limit),
                          complete_document_markers=('\\begin{document}' in tex and '\\end{document}' in tex),
                          peak_gpu_allocated_gib=round(torch.cuda.max_memory_allocated()/1024**3, 3),
                          compilation_status='not_run', visual_review_status='pending',
                          tex_file=name+'.tex', raw_text_file=name+'.txt',
                          tex_sha256=sha256(tex.encode()), raw_text_sha256=sha256(raw_text.encode()))
            atomic_text(output / record['raw_text_file'], raw_text)
            atomic_text(output / record['tex_file'], tex)
            atomic_text(output / f'{name}.json', json.dumps(record, indent=2))
            print(f'Saved pilot {row["pilot_number"]}: {tokens.shape[1]} tokens; '
                  f'{elapsed:.1f}s; token limit reached: {reached_limit}', flush=True)
            del inputs, generated, tokens
    completed = []
    for row in rows:
        path = output / f'{row["pilot_number"]:02d}-{row["image_id"]}.json'
        if path.exists():
            record = json.loads(path.read_text())
            if artifacts_valid(output, record):
                completed.append(record)
    atomic_text(output / 'results.jsonl', ''.join(json.dumps(r)+'\n' for r in completed))
    summary = {'pilot_images': 20, 'saved_generations': len(completed),
               'token_limit_reached': sum(r['token_limit_reached'] for r in completed),
               'complete_document_markers': sum(r['complete_document_markers'] for r in completed),
               'compilation_status': 'not_run', 'visual_review_status': 'pending',
               'note': 'Saved code is an unverified reconstruction, not ground-truth TikZ.'}
    atomic_text(output / 'summary.json', json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'raw', 'model', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--check-only', action='store_true', help='Validate inputs and processor on CPU without loading weights')
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--max-new-tokens', type=int, default=4096)
    run(parser.parse_args())
