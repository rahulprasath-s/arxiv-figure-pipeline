#!/usr/bin/env python3
"""Generate SVGs for five originals in a new, immutable experiment directory."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import vfig_inputs as checks


def output_directory(output, protected):
    output = checks.outside_repository(output)
    for path in protected:
        path = Path(path).resolve()
        if output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError('Output overlaps a protected input')
    if output.exists():
        raise ValueError('Use a NEW output directory; previous runs are never overwritten')
    return output


def extract_svg(response):
    starts = list(re.finditer(r'<svg(?=[\s>])', response))
    ends = list(re.finditer(r'</svg\s*>', response))
    if len(starts) != 1 or len(ends) != 1 or ends[0].start() < starts[0].start():
        return None, 'missing_or_ambiguous_svg_document'
    svg = response[starts[0].start():ends[0].end()]
    if re.search(r'<!DOCTYPE|<!ENTITY', response, re.I):
        return svg, 'dtd_or_entity_rejected'
    try:
        root = ET.fromstring(svg)
        if root.tag not in ('svg', '{http://www.w3.org/2000/svg}svg'):
            return svg, 'unexpected_root'
    except ET.ParseError:
        return svg, 'invalid_xml'
    return svg, 'xml_well_formed'


def save_result(output, row, response, token_count, seconds, budget):
    stem = f"{row['pilot_number']:03d}-{row['image_id']}"
    raw_name = stem + '.txt'
    with (output / raw_name).open('x') as stream:
        stream.write(response)
    svg, status = extract_svg(response)
    record = {'pilot_number': row['pilot_number'], 'image_id': row['image_id'],
              'raw_text_file': raw_name, 'raw_text_sha256': checks.sha256(response.encode()),
              'generated_tokens': token_count, 'token_budget_reached': token_count >= budget,
              'seconds': round(seconds, 3), 'svg_status': status,
              'rendering_status': 'not_run', 'visual_review_status': 'pending'}
    if svg is not None:
        record.update(svg_file=stem + '.svg', svg_sha256=checks.sha256(svg.encode()))
        with (output / record['svg_file']).open('x') as stream:
            stream.write(svg)
    with (output / (stem + '.json')).open('x') as stream:
        json.dump(record, stream, indent=2)
    with (output / 'results.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    return record


def run(args):
    output = output_directory(args.output, [args.model, args.manifest, args.raw])
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    identity, rows, manifest_hash, processor = checks.preflight(args.model, args.manifest, args.raw)
    if args.check_only:
        print('Preflight passed. No weights loaded, outputs written or previous versions changed.')
        return
    import torch
    from transformers import AutoModelForImageTextToText
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A BF16-capable GPU allocation is required')
    output.mkdir(parents=True, exist_ok=False)
    config = dict(identity, manifest_sha256=manifest_hash,
                  original_image_ids={str(r['pilot_number']): r['image_id'] for r in rows},
                  prompt=checks.PROMPT, max_new_tokens=args.max_new_tokens, do_sample=False,
                  dtype='bfloat16', attention='sdpa', backend='transformers',
                  image_processing='processor defaults; no manual resizing or crops',
                  task='direct_image_to_svg', gpu=torch.cuda.get_device_name(0),
                  packages={n: version(n) for n in ('torch', 'transformers', 'Pillow', 'accelerate')})
    (output / 'run_config.json').write_text(json.dumps(config, indent=2))
    records = []
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa')
        model.eval()
        for row in rows:
            print(f"Generating image {row['pilot_number']}...", flush=True)
            image = checks.original_image(args.raw, row)
            inputs = checks.tokenize(processor, image).to('cuda')
            text_config = getattr(model.config, 'text_config', model.config)
            context = getattr(text_config, 'max_position_embeddings', None)
            if context and inputs['input_ids'].shape[-1] + args.max_new_tokens > context:
                raise ValueError('Input and output exceed model context budget')
            started = time.monotonic()
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            tokens = result[0, inputs['input_ids'].shape[-1]:]
            response = processor.decode(tokens, skip_special_tokens=True)
            record = save_result(output, row, response, len(tokens), time.monotonic() - started, args.max_new_tokens)
            records.append(record)
            print(json.dumps(record), flush=True)
            del inputs, result, tokens
    finally:
        summary = {'requested_images': 5, 'saved_generations': len(records),
                   'complete': len(records) == 5,
                   'token_budget_reached': sum(r['token_budget_reached'] for r in records),
                   'xml_well_formed': sum(r['svg_status'] == 'xml_well_formed' for r in records),
                   'rendering_status': 'not_run', 'visual_review_status': 'pending',
                   'accepted_training_pairs': 0, 'previous_versions_modified': 0}
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'manifest', 'raw', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--max-new-tokens', type=int, default=8192, choices=range(1, 16385))
    run(parser.parse_args())
