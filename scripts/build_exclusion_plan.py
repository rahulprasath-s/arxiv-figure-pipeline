#!/usr/bin/env python3
"""Create a review-based exclusion plan. Does not read, edit or delete images.

Only explicit labels are used; unreviewed similarity matches are not excluded.
Keep-both labels protect their endpoints. Conflicting duplicate groups are held
for review. Among unprotected duplicates prefer pixel area, then file size,
then image ID (deterministic). These are resolution proxies, not quality scores.
"""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path


def load(path):
    payload = Path(path).read_bytes()
    return [json.loads(line) for line in payload.splitlines() if line.strip()], hashlib.sha256(payload).hexdigest()


def build(labels, sample, fingerprints, output):
    labels, labels_hash = load(labels)
    sample, sample_hash = load(sample)
    fingerprints, fingerprints_hash = load(fingerprints)
    images = {r['image_id']: r for r in fingerprints}
    if len(images) != len(fingerprints) or any(r['status'] != 'valid' for r in fingerprints):
        raise ValueError('Expected unique validated fingerprints')
    samples = {r['review_number']: r for r in sample}
    seen = set()
    for row in labels:
        number = row['review_number']
        if number in seen or row['sample_sha256'] != sample_hash:
            raise ValueError('Repeated decision or sample hash mismatch')
        seen.add(number)
        pair = samples[number]
        if any(row[f'image_id_{s}'] != pair[f'image_id_{s}'] for s in ('a', 'b')):
            raise ValueError('Label IDs do not match sampled pair')
        if any(row[f'image_id_{s}'] not in images for s in ('a', 'b')):
            raise ValueError('Reviewed image missing from fingerprints')
        if row['decision'] not in ('duplicate', 'keep_both', 'exclude_both_unsuitable'):
            raise ValueError('Unknown review decision')
    protected, unsuitable, parents = set(), defaultdict(list), {}
    duplicate_evidence = defaultdict(list)
    def find(x):
        parents.setdefault(x, x)
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x
    for row in labels:
        a, b = row['image_id_a'], row['image_id_b']
        if row['decision'] == 'keep_both':
            protected.update((a, b))
        elif row['decision'] == 'exclude_both_unsuitable':
            for x in (a, b):
                unsuitable[x].append(row['review_number'])
        else:
            parents[find(b)] = find(a)
            for x in (a, b):
                duplicate_evidence[x].append(row['review_number'])
    groups = defaultdict(list)
    for x in list(parents):
        groups[find(x)].append(x)
    conflicts = []
    exclusions = {}
    blocked = protected & unsuitable.keys()
    for x in sorted(blocked):
        conflicts.append({'type': 'keep_vs_unsuitable', 'image_ids': [x]})
    # Conservatively hold entire duplicate groups with incompatible keep labels.
    held = set(blocked)
    for members in groups.values():
        if len(protected.intersection(members)) > 1 or blocked.intersection(members):
            held.update(members)
            conflicts.append({'type': 'duplicate_group_conflict', 'image_ids': sorted(members)})
    for x, numbers in unsuitable.items():
        if x not in held:
            exclusions[x] = {'image_id': x, 'file_name': images[x]['file_name'],
                             'reason': 'reviewed_unsuitable', 'review_numbers': sorted(set(numbers))}
    group_report = []
    for members in groups.values():
        members = sorted(members)
        if held.intersection(members):
            group_report.append({'members': members, 'status': 'conflict_requires_review'})
            continue
        eligible = [x for x in members if x not in unsuitable]
        if not eligible:
            group_report.append({'members': members, 'status': 'all_reviewed_unsuitable'})
            continue
        forced = protected.intersection(eligible)
        keeper = next(iter(forced)) if forced else min(eligible, key=lambda x: (
            -images[x]['width'] * images[x]['height'], -images[x]['size'], x))
        evidence = sorted({n for x in members for n in duplicate_evidence[x]})
        for x in eligible:
            if x != keeper:
                exclusions[x] = {'image_id': x, 'file_name': images[x]['file_name'],
                                 'reason': 'reviewed_duplicate', 'keep_image_id': keeper,
                                 'review_numbers': evidence}
        group_report.append({'members': members, 'status': 'planned', 'keep_image_id': keeper})
    assert not protected.intersection(exclusions)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for value in exclusions.values():
        value['plan_only'] = True
    (output / 'exclusions.jsonl').write_text(''.join(json.dumps(exclusions[x]) + '\n' for x in sorted(exclusions)), encoding='utf-8')
    (output / 'duplicate_groups.json').write_text(json.dumps(group_report, indent=2), encoding='utf-8')
    (output / 'conflicts.json').write_text(json.dumps(conflicts, indent=2), encoding='utf-8')
    summary = {'input_images': len(images), 'reviewed_pairs': len(labels),
               'review_decisions': dict(Counter(r['decision'] for r in labels)),
               'proposed_exclusions': len(exclusions),
               'exclusion_reasons': dict(Counter(r['reason'] for r in exclusions.values())),
               'remaining_if_applied': len(images) - len(exclusions),
               'conflicts': len(conflicts), 'raw_images_modified': 0,
               'plan_only': True, 'labels_sha256': labels_hash,
               'sample_sha256': sample_hash, 'fingerprints_sha256': fingerprints_hash,
               'selection_policy': 'Protect keep-both endpoints; otherwise prefer pixel area, then file size, then image ID.',
               'note': 'Applies only to reviewed pairs. Unreviewed images are not certified clean.'}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('labels', 'sample', 'fingerprints', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    build(**vars(parser.parse_args()))
