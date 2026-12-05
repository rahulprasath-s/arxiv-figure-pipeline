#!/usr/bin/env python3
"""Select and reconstruct a curated 100-image sample with pinned EdiTikZ-9B.

Follows the EdiTikZ-9B model-card prompt and 448x448 image preprocessing.
Only JSON records written after all artifacts are saved count as checkpoints.
"""
import argparse
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path, PurePosixPath
import re
import random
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


def source_path(raw, row, derived=None):
    relative = PurePosixPath(row['file_name'])
    if relative.is_absolute() or '..' in relative.parts or '\\' in row['file_name']:
        raise ValueError('Unsafe source path')
    origin = row.get('image_origin', 'raw')
    if origin not in {'raw', 'derived_crop'}:
        raise ValueError('Unknown image origin')
    if origin == 'derived_crop' and derived is None:
        raise ValueError('Supply --derived for cropped images')
    base = ((derived if origin == 'derived_crop' else raw) / 'images').resolve()
    path = base / relative
    if path.is_symlink() or not path.resolve().is_relative_to(base):
        raise ValueError('Source path escapes raw images')
    return path


def load_manifest(path, expected_count=100):
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if len(rows) != expected_count or len({r['image_id'] for r in rows}) != expected_count:
        raise ValueError(f'Expected exactly {expected_count} unique pilot images')
    if {r['pilot_number'] for r in rows} != set(range(1, expected_count + 1)):
        raise ValueError('Pilot numbers must be consecutive from 1')
    for row in rows:
        if row['selection_status'] != 'curated_candidate_sample' or row['curation_decision'] != 'keep_candidate':
            raise ValueError('Expected a curated keep-candidate sample, not accepted training data')
        if not re.fullmatch(r'[0-9a-f]{64}', row['image_id']):
            raise ValueError('Expected a SHA256 image ID')
    return sorted(rows, key=lambda row: row['pilot_number']), sha256(payload)


def load_original(raw, row, derived=None):
    from PIL import Image
    path = source_path(raw, row, derived)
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


def verified_record(output, row):
    path = output / f'{row["pilot_number"]:02d}-{row["image_id"]}.json'
    try:
        record = json.loads(path.read_text())
        if (record.get('image_id') == row['image_id'] and
                record.get('pilot_number') == row['pilot_number'] and artifacts_valid(output, record)):
            return record
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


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


def select_sample(candidates, pairs, excluded, count=100, seed=42):
    """One figure per paper and candidate duplicate component; no duplicate deletion."""
    if count < 1:
        raise ValueError('Sample size must be positive')
    if len({r['image_id'] for r in candidates}) != len(candidates):
        raise ValueError('Repeated candidate image IDs')
    parents = {}
    def find(ident):
        parents.setdefault(ident, ident)
        while parents[ident] != ident:
            parents[ident] = parents[parents[ident]]
            ident = parents[ident]
        return ident
    for pair in pairs:
        parents[find(pair['image_id_b'])] = find(pair['image_id_a'])
    # Treat a reviewed crop and its parent as linked for sampling as well.
    for row in candidates:
        if row.get('parent_image_id'):
            parents[find(row['image_id'])] = find(row['parent_image_id'])
    blocked_papers = {r['paper_id'] for r in excluded}
    used_components = {find(r['image_id']) for r in excluded}
    used_papers = set(blocked_papers)
    ordered = sorted(candidates, key=lambda r: r['image_id'])
    random.Random(seed).shuffle(ordered)
    selected = []
    for row in ordered:
        if row['decision'] != 'keep_candidate':
            raise ValueError('Input contains non-keep candidates')
        paper = row['paper_id']
        if not paper:
            raise ValueError('Missing paper ID')
        group = find(row['image_id'])
        if paper in used_papers or group in used_components:
            continue
        native = row.get('source_metadata') or row
        item = {key: row[key] for key in ('image_id', 'file_name', 'paper_id', 'image_origin')}
        item.update(width=native['width'], height=native['height'],
                    pilot_number=len(selected) + 1, selection_status='curated_candidate_sample',
                    curation_decision=row['decision'], figure_type=(row.get('assessment') or {}).get('category', 'scientific_figure'),
                    curation_record=row)
        selected.append(item)
        used_papers.add(paper); used_components.add(group)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f'Only {len(selected)} eligible independent figures available')
    return selected


def prepare_sample(args):
    if args.candidates is None or args.duplicate_pairs is None or args.exclude_manifest is None:
        raise ValueError('Selection requires --candidates, --duplicate-pairs and --exclude-manifest')
    paths = {'candidates': args.candidates, 'duplicate_pairs': args.duplicate_pairs,
             'exclude_manifest': args.exclude_manifest}
    loaded = {}; provenance = {}
    for name, path in paths.items():
        payload = path.read_bytes()
        loaded[name] = [json.loads(line) for line in payload.splitlines() if line.strip()]
        provenance[name] = {'path': str(path.resolve()), 'sha256': sha256(payload)}
    rows = select_sample(loaded['candidates'], loaded['duplicate_pairs'], loaded['exclude_manifest'],
                         args.sample_size, args.seed)
    payload = ''.join(json.dumps(dict(row, selection_seed=args.seed, selection_inputs=provenance)) + '\n' for row in rows)
    manifest = args.manifest.resolve()
    if manifest.is_relative_to(args.raw.resolve()) or manifest.is_relative_to(args.model.resolve()) or (
            args.derived and manifest.is_relative_to(args.derived.resolve())):
        raise ValueError('Manifest must be outside raw images and model files')
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        if manifest.read_text() != payload:
            raise ValueError('Existing manifest differs; nothing overwritten')
    else:
        with manifest.open('x', encoding='utf-8') as stream:
            stream.write(payload)
    print(f'Selected {len(rows)} figures from {len({r["paper_id"] for r in rows})} distinct papers.')
    print('Manifest:', manifest)
    print('No weights loaded, no images copied or modified. Pixel hashes are checked during preflight.')


def export_results(rows, output):
    completed = []
    for row in rows:
        record = verified_record(output, row)
        if record is not None:
            completed.append(record)
    atomic_text(output / 'results.jsonl', ''.join(json.dumps(r)+'\n' for r in completed))
    summary = {'pilot_images': len(rows), 'saved_generations': len(completed),
               'remaining_images': len(rows) - len(completed), 'complete': len(completed) == len(rows),
               'task': 'reconstruction',
               'token_limit_reached': sum(r['token_limit_reached'] for r in completed),
               'complete_document_markers': sum(r['complete_document_markers'] for r in completed),
               'compilation_status': 'not_run', 'visual_review_status': 'pending',
               'note': 'Saved code is an unverified reconstruction, not ground-truth TikZ.'}
    atomic_text(output / 'summary.json', json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run(args):
    if args.select_only:
        prepare_sample(args)
        return
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    entered = time.monotonic()
    if not 0 <= args.limit <= args.sample_size or args.max_new_tokens < 1 or args.max_runtime_minutes < 0:
        raise ValueError('Invalid limit, token budget or time budget')
    raw, model_dir, output = args.raw.resolve(), args.model.resolve(), args.output.resolve()
    if output.is_relative_to(raw) or output.is_relative_to(model_dir) or (
            args.derived and output.is_relative_to(args.derived.resolve())):
        raise ValueError('Outputs must be outside raw images and model files')
    rows, manifest_hash = load_manifest(args.manifest, args.sample_size)
    revision = load_model_revision(model_dir)
    for row in rows:
        if not source_path(raw, row, args.derived).is_file():
            raise FileNotFoundError(source_path(raw, row, args.derived))
    if args.check_only:
        processor = load_processor(model_dir, AutoProcessor)
        for row in rows:
            image = load_original(raw, row, args.derived)
            if row == rows[0]:
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': image}, {'type': 'text', 'text': PROMPT}]}]
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                inputs = processor(text=[text], images=[image], padding=False, return_tensors='pt')
                print('Processor input shapes:', {key: tuple(value.shape) for key, value in inputs.items()}, flush=True)
        print(f'Preflight passed: pinned 9B revision, all {len(rows)} original image hashes, processor and image tokenization.', flush=True)
        print('Mode: <TASK_RECONSTRUCTION>', flush=True)
        print('No weights loaded, no GPU allocation needed, no generated outputs written.', flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU visible. Run inside a Slurm GPU allocation.')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This pilot requires a GPU with BF16 support.')
    config = {'model': str(model_dir), 'model_id': EXPECTED_MODEL_ID,
              'model_revision': revision['revision'],
              'manifest_sha256': manifest_hash, 'raw': str(raw), 'prompt': PROMPT,
              'derived': str(args.derived.resolve()) if args.derived else None,
              'task': 'reconstruction',
              'image_size': [448, 448], 'image_resize': 'bicubic',
              'generation': {'max_new_tokens': args.max_new_tokens, 'do_sample': True,
                             'temperature': 0.2, 'top_p': 0.9, 'top_k': 50,
                             'repetition_penalty': 1.0, 'use_cache': True},
              'base_seed': 42, 'dtype': 'bfloat16', 'attention': 'sdpa',
              'packages': {name: version(name) for name in ('torch', 'transformers', 'accelerate', 'Pillow')}}
    output.mkdir(parents=True, exist_ok=True)
    config_file = output / 'run_config.json'
    if not config_file.exists() and any(output.glob('*.json')):
        raise ValueError('Output contains JSON records without a run configuration; use a new directory')
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError('Run settings changed. Use a different output directory.')
    atomic_text(config_file, json.dumps(config, indent=2))
    selected = rows[:args.limit] if args.limit else rows
    pending = []
    for row in selected:
        name = f'{row["pilot_number"]:02d}-{row["image_id"]}'
        if verified_record(output, row) is not None:
            print(f'Skipping verified checkpoint: pilot {row["pilot_number"]}', flush=True)
            continue
        pending.append((row, name))
    print(f'GPU: {torch.cuda.get_device_name(0)}; requested {len(selected)}; remaining {len(pending)}', flush=True)
    try:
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
                if args.max_runtime_minutes and time.monotonic() - entered >= args.max_runtime_minutes * 60:
                    print('Time budget reached; rerun the same command to resume.', flush=True)
                    break
                image = load_original(raw, row, args.derived)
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
                print(f'Generating pilot {row["pilot_number"]}/{len(rows)}: {row["figure_type"]}', flush=True)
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
    finally:
        export_results(rows, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'raw', 'model', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--derived', type=Path, help='Derived crop dataset root containing images/')
    parser.add_argument('--select-only', action='store_true', help='Create a sample manifest without model imports')
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--duplicate-pairs', type=Path)
    parser.add_argument('--exclude-manifest', type=Path, help='Previous 20-image pilot to exclude from sampling')
    parser.add_argument('--sample-size', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42, help='Sample selection seed; generation uses baseline seed 42')
    parser.add_argument('--max-runtime-minutes', type=float, default=105)
    parser.add_argument('--check-only', action='store_true', help='Validate inputs and processor on CPU without loading weights')
    parser.add_argument('--limit', type=int, default=0, help='Number to generate; 0 means the complete sample')
    parser.add_argument('--max-new-tokens', type=int, default=4096)
    args = parser.parse_args()
    if args.select_only or args.check_only:
        run(args)
    else:
        if any(args.output.resolve().is_relative_to(base.resolve())
               for base in (args.raw, args.model, args.derived) if base is not None):
            raise ValueError('Outputs must be outside raw images and model files')
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / '.writer.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another process is writing to this reconstruction output')
            run(args)
