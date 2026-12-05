#!/usr/bin/env python3
"""Apply reviewed labels, duplicate exclusions and crop replacements to proposals.

Writes a new manifest only. Raw images, source results and labels are read-only.
Unreviewed model keeps remain candidates, not accepted reconstruction pairs.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath

from PIL import Image


def load(path):
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    return rows, hashlib.sha256(payload).hexdigest()


def index(rows, field='image_id'):
    result = {r[field]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate {field}')
    return result


def image_path(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in name:
        raise ValueError('Unsafe image path')
    path = (root / Path(*relative.parts)).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('Missing image or path outside image root')
    return path


def combine(proposals, metadata, labels, exclusions, dispositions, crops, raw_images, crop_images):
    proposals, metadata, labels, exclusions, crops = map(index, (proposals, metadata, labels, exclusions, crops))
    parents = index(dispositions, 'parent_image_id')
    if set(proposals) != set(metadata):
        raise ValueError('Screening and raw metadata IDs differ')
    if not set(labels).issubset(metadata) or not set(exclusions).issubset(metadata):
        raise ValueError('Reviewed IDs absent from raw metadata')
    if not set(parents).issubset(metadata):
        raise ValueError('Crop parents absent from raw metadata')
    children = [r['derived_image_id'] for r in dispositions]
    if len(set(children)) != len(children) or set(children) != set(crops) or set(crops) & set(metadata):
        raise ValueError('Crop IDs must be unique, new and match dispositions')
    output = []
    for ident, original in metadata.items():
        model = proposals[ident]
        if model['file_name'] != original['file_name']:
            raise ValueError('Screening path differs from raw metadata')
        decision = model['decision']
        if decision not in {'keep_candidate', 'exclude_candidate', 'needs_review'}:
            raise ValueError('Unknown model decision')
        row = dict(model, source_metadata=original, model_decision=decision,
                   image_origin='raw', image_path=str(image_path(raw_images, original['file_name'])),
                   decision_source='model_proposal', curation_reasons=[],
                   reconstruction_acceptance='not_assessed')
        if ident in labels:
            manual = labels[ident]
            if manual['decision'] not in {'keep', 'exclude'}:
                raise ValueError('Unknown manual label')
            decision = 'keep_candidate' if manual['decision'] == 'keep' else 'exclude_candidate'
            row.update(manual_label=manual, decision_source='manual_label')
            row['curation_reasons'].append('manual_' + manual['decision'])
        if ident in exclusions:
            exclusion = exclusions[ident]
            if exclusion['file_name'] != original['file_name']:
                raise ValueError('Exclusion path differs from metadata')
            reason = exclusion['reason']
            if reason not in {'reviewed_duplicate', 'reviewed_unsuitable'}:
                raise ValueError('Unknown reviewed exclusion reason')
            if reason == 'reviewed_duplicate':
                keeper = exclusion['keep_image_id']
                if keeper not in metadata or keeper == ident or keeper in exclusions:
                    raise ValueError('Invalid or also-excluded duplicate representative')
            conflict = reason == 'reviewed_unsuitable' and labels.get(ident, {}).get('decision') == 'keep'
            decision = 'needs_review' if conflict else 'exclude_candidate'
            row.update(reviewed_exclusion=exclusion,
                       decision_source='review_conflict' if conflict else 'reviewed_exclusion')
            row['curation_reasons'].append('manual_conflict' if conflict else reason)
        if ident in parents:
            if parents[ident]['parent_training_disposition'] != 'replace_with_crop':
                raise ValueError('Unexpected parent disposition')
            decision = 'exclude_candidate'
            row.update(crop_replacement=parents[ident], decision_source='reviewed_crop_replacement')
            row['curation_reasons'].append('replaced_with_chart_crop')
        row['decision'] = decision
        output.append(row)
    for ident, crop in crops.items():
        parent = crop['parent_image_id']
        if parent not in parents or parents[parent]['derived_image_id'] != ident:
            raise ValueError('Crop parent mismatch')
        if crop['recipe_id'] != parents[parent]['recipe_id']:
            raise ValueError('Crop recipe mismatch')
        if crop.get('review_status') != 'user_selected_chart_crop':
            raise ValueError('Crop lacks user selection')
        if crop.get('caption') is not None or crop.get('tikz_code') is not None:
            raise ValueError('Crop must receive its own description and reconstruction')
        path = image_path(crop_images, crop['file_name'])
        with Image.open(path) as image:
            rgb = image.convert('RGB')
            identity = hashlib.sha256(f'{rgb.width}x{rgb.height}:RGB:'.encode() + rgb.tobytes()).hexdigest()
            if identity != ident or rgb.size != (crop['width'], crop['height']):
                raise ValueError('Crop image identity or dimensions differ')
        output.append(dict(crop, image_origin='derived_crop', image_path=str(path),
                           source_metadata=crop, model_decision=None, decision='keep_candidate',
                           decision_source='reviewed_chart_crop',
                           curation_reasons=['user_selected_chart_crop'],
                           reconstruction_acceptance='not_assessed'))
    return output


def run(args):
    root = args.root.resolve()
    sources = {
        'screening': root / 'outputs/suitability-merged-001/screening.jsonl',
        'metadata': root / 'raw/images/metadata.jsonl',
        'labels': (args.labels or root / 'suitability-manual-labels-v2.jsonl').resolve(),
        'exclusions': root / 'outputs/exclusion-plan-001/exclusions.jsonl',
        'dispositions': root / 'outputs/derived-crops-001/parent_training_dispositions.jsonl',
        'crops': root / 'outputs/derived-crops-001/images/metadata.jsonl',
    }
    output = (args.output or root / 'outputs/suitability-curated-001').resolve()
    protected = [root / 'raw', root / 'outputs/derived-crops-001']
    protected.extend(path.parent for key, path in sources.items() if key not in {'labels', 'metadata'})
    if any(output.is_relative_to(path.resolve()) for path in protected):
        raise ValueError('Output must be outside raw images and source results')
    if output.exists():
        raise ValueError('Output exists; nothing overwritten')
    loaded = {name: load(path) for name, path in sources.items()}
    if len(loaded['metadata'][0]) != args.expected_count:
        raise ValueError('Unexpected raw metadata count')
    records = combine(*(loaded[name][0] for name in ('screening', 'metadata', 'labels', 'exclusions', 'dispositions', 'crops')),
                      root / 'raw/images', root / 'outputs/derived-crops-001/images')
    counts = dict(Counter(r['decision'] for r in records))
    summary = {'raw_images': args.expected_count, 'derived_images': len(loaded['crops'][0]),
               'records': len(records), 'effective_decisions': counts,
               'decision_sources': dict(Counter(r['decision_source'] for r in records)),
               'review_conflicts': sum(r['decision_source'] == 'review_conflict' for r in records),
               'raw_images_modified': 0, 'source_files_modified': 0,
               'inputs': {name: {'path': str(path), 'sha256': loaded[name][1]}
                          for name, path in sources.items()},
               'status': 'reviewed_overrides_applied_not_certified_clean',
               'note': 'Model proposals are preserved separately. Candidate keeps require audit and reconstruction quality checks.'}
    output.mkdir()
    for name in ('screening', 'keep_candidate', 'exclude_candidate', 'needs_review'):
        temporary = output / (name + '.jsonl.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            for record in records:
                if name == 'screening' or record['decision'] == name:
                    stream.write(json.dumps(record) + '\n')
        temporary.replace(output / (name + '.jsonl'))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'inputs'}, indent=2))
    print('Output:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--labels', type=Path, help='Manual-label JSONL; defaults to the existing v2 file')
    parser.add_argument('--output', type=Path, help='New output directory; existing directories are never overwritten')
    parser.add_argument('--expected-count', type=int, default=80000)
    run(parser.parse_args())
