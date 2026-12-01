"""Download a deterministic batch-balanced review sample, not the full dataset."""
import argparse
from collections import defaultdict
from pathlib import Path
import random

from .common import inside, read_records, write_records
from .review import preview


def select(records, per_batch=20, seed=42):
    if per_batch <= 0:
        raise ValueError('per_batch must be positive')
    groups = defaultdict(list)
    for record in records:
        groups[record['archive']['batch_id']].append(record)
    if not groups:
        raise ValueError('No candidates')
    rng, selected, seen = random.Random(seed), [], set()
    for batch in sorted(groups):
        candidates = sorted(groups[batch], key=lambda r: r['pixel_sha256'])
        rng.shuffle(candidates)
        chosen = 0
        for record in candidates:
            paper = record['versioned_id']
            if paper in seen:
                continue
            selected.append(record)
            seen.add(paper)
            chosen += 1
            if chosen == per_batch:
                break
        if chosen != per_batch:
            raise ValueError(f'Insufficient distinct papers in {batch}')
    return selected


def download_sample(manifest, output, per_batch=20, seed=42, downloader=None):
    if downloader is None:
        from huggingface_hub import hf_hub_download
        downloader = hf_hub_download
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    selection = output / 'selection.jsonl'
    # Preserve numbering once selected; never silently reshuffle reviewed samples.
    if selection.exists():
        selected = read_records(selection)
    elif (output / 'images.jsonl').exists():
        selected = read_records(output / 'images.jsonl')
        write_records(selection, selected)
    else:
        selected = select(read_records(manifest), per_batch, seed)
        write_records(selection, selected)
    if not selected:
        raise ValueError('Saved review sample is empty')
    local = []
    for number, record in enumerate(selected, 1):
        archive = record['archive']
        inside(output, archive['path_in_repo'])
        downloader(repo_id=archive['repo_id'], repo_type='dataset',
                   revision=archive['revision'], filename=archive['path_in_repo'], local_dir=output)
        local.append({**record, 'image_file': archive['path_in_repo'], 'storage_status': 'local'})
        if number % 10 == 0:
            print(f'Downloaded {number}/{len(selected)}', flush=True)
    write_records(output / 'images.jsonl', local)
    return preview(output, len(local))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-batch', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    print('Gallery:', download_sample(args.manifest, args.output, args.per_batch, args.seed))
