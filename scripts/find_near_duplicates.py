#!/usr/bin/env python3
"""Find review candidates from local fingerprints. Never delete or alter images.

Uses a block index: if two 64-bit pHashes differ in at most R bits, at least
one of R+1 disjoint blocks must match exactly. Then checks full pHash, dHash,
and aspect ratio. This finds candidates under these criteria, not proven
duplicates, and does not detect every kind of crop, panel, or near duplicate.
Only the Python standard library is required. Run one process per output folder.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def block_keys(value, radius):
    count = radius + 1
    for block in range(count):
        start = 64 * block // count
        end = 64 * (block + 1) // count
        yield block, (value >> start) & ((1 << (end - start)) - 1)


def run(fingerprints, output, phash_radius=4, dhash_radius=4,
        aspect_tolerance=0.03, max_pairs=250000, max_comparisons=20000000,
        expected_count=80000):
    fingerprints, output = Path(fingerprints).resolve(), Path(output).resolve()
    if not 0 <= phash_radius <= 8 or not 0 <= dhash_radius <= 64:
        raise ValueError('pHash radius must be 0..8; dHash radius must be 0..64')
    if not 0 <= aspect_tolerance <= 1 or min(max_pairs, max_comparisons) < 1:
        raise ValueError('Invalid aspect tolerance or search limits')
    payload = fingerprints.read_bytes()
    records = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if len(records) != expected_count or len({r['image_id'] for r in records}) != expected_count:
        raise ValueError('Unexpected count or duplicate image IDs in fingerprints')
    records.sort(key=lambda row: row['image_id'])
    hashes, aspects = [], []
    for row in records:
        if row['status'] != 'valid' or min(row['width'], row['height']) < 1:
            raise ValueError('Expected validated images with positive dimensions')
        for field in ('phash', 'dhash'):
            if len(row[field]) != 16 or not 0 <= int(row[field], 16) < 2**64:
                raise ValueError('Expected 64-bit hexadecimal fingerprints')
        hashes.append((int(row['phash'], 16), int(row['dhash'], 16)))
        aspects.append(row['width'] / row['height'])
    output.mkdir(parents=True, exist_ok=True)
    pair_path = output / 'candidate_pairs.jsonl'
    summary_path = output / 'summary.json'
    if fingerprints in (pair_path, summary_path):
        raise ValueError('Output would overwrite input')
    index = defaultdict(list)
    comparisons = pairs = processed = 0
    stop_reason = None
    involved = set()
    temporary = output / 'candidate_pairs.jsonl.tmp'
    print(f'Loaded {len(records):,} fingerprints. Searching pHash <= {phash_radius}, '
          f'dHash <= {dhash_radius}, relative aspect difference <= {aspect_tolerance:.1%}.', flush=True)
    with temporary.open('w', encoding='utf-8') as stream:
        for i, row in enumerate(records):
            phash, dhash = hashes[i]
            keys = list(block_keys(phash, phash_radius))
            candidates = set()
            for key in keys:
                candidates.update(index.get(key, ()))
            for j in sorted(candidates):
                if comparisons >= max_comparisons:
                    stop_reason = 'comparison_limit_reached'
                    break
                comparisons += 1
                p_distance = (phash ^ hashes[j][0]).bit_count()
                if p_distance > phash_radius:
                    continue
                d_distance = (dhash ^ hashes[j][1]).bit_count()
                if d_distance > dhash_radius:
                    continue
                aspect_difference = abs(aspects[i] - aspects[j]) / max(aspects[i], aspects[j])
                if aspect_difference > aspect_tolerance:
                    continue
                if pairs >= max_pairs:
                    stop_reason = 'pair_limit_reached'
                    break
                other = records[j]
                pair = {'image_id_a': other['image_id'], 'image_id_b': row['image_id'],
                        'file_name_a': other['file_name'], 'file_name_b': row['file_name'],
                        'phash_distance': p_distance, 'dhash_distance': d_distance,
                        'relative_aspect_difference': aspect_difference,
                        'review_status': 'pending', 'automatic_exclusion': False}
                stream.write(json.dumps(pair) + '\n')
                involved.update((other['image_id'], row['image_id']))
                pairs += 1
            if stop_reason:
                break
            for key in keys:
                index[key].append(i)
            processed = i + 1
            if processed % 2000 == 0 or processed == len(records):
                print(f'Searched {processed:,}/{len(records):,}; '
                      f'candidate pairs: {pairs:,}; comparisons: {comparisons:,}', flush=True)
    temporary.replace(pair_path)
    summary = {'input_sha256': hashlib.sha256(payload).hexdigest(),
               'input_images': len(records), 'fully_searched_images': processed,
               'complete': stop_reason is None, 'stop_reason': stop_reason,
               'phash_radius': phash_radius, 'dhash_radius': dhash_radius,
               'aspect_tolerance': aspect_tolerance,
               'max_pairs': max_pairs, 'max_comparisons': max_comparisons,
               'candidate_pairs': pairs, 'images_in_candidate_pairs': len(involved),
               'comparisons': comparisons, 'automatic_exclusions': 0,
               'note': 'Candidates require review. Similar plots may contain different data. '
                       'This search does not cover all crops, panels, or visual duplicates.'}
    temporary_summary = output / 'summary.json.tmp'
    temporary_summary.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    temporary_summary.replace(summary_path)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fingerprints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phash-radius', type=int, default=4)
    parser.add_argument('--dhash-radius', type=int, default=4)
    parser.add_argument('--aspect-tolerance', type=float, default=0.03)
    parser.add_argument('--max-pairs', type=int, default=250000)
    parser.add_argument('--max-comparisons', type=int, default=20000000)
    parser.add_argument('--expected-count', type=int, default=80000)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == '__main__':
    main()
