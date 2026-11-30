"""Unify historical Hub batches using verified server-side image moves."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .common import read_records, sha256, write_json, write_records


def index_records(records, remote_files):
    remote = {entry['path']: entry for entry in remote_files}
    moves, expected, metadata = [], {}, []
    for record in records:
        digest = record['pixel_sha256']
        archive = record['archive']
        source = archive['path_in_repo']
        target = f'images/{digest[:2]}/{digest}.png'
        entry = remote.get(source)
        if not entry or not entry['sha256']:
            raise ValueError(f'Missing source or content hash: {source}')
        if target in expected:
            raise ValueError(f'Duplicate image ID: {digest}')
        expected[target] = {'sha256': entry['sha256'], 'size': entry['size']}
        if source != target:
            if target in remote and (remote[target]['sha256'] != entry['sha256'] or remote[target]['size'] != entry['size']):
                raise ValueError(f'Conflicting destination: {target}')
            moves.append({'source': source, 'target': target, **expected[target]})
        metadata.append({
            'file_name': f'{digest[:2]}/{digest}.png', 'image_id': digest,
            'caption': record.get('caption_tex', ''),
            'paper_id': record['versioned_id'], 'paper_title': record.get('title', ''),
            'submitted': record.get('submitted', ''), 'categories': record.get('categories', []),
            'width': record['width'], 'height': record['height'],
            'source_asset': record.get('source_asset', ''), 'source_tex': record.get('source_tex', ''),
            'source_url': record.get('source_url', ''),
            'source_asset_sha256': record.get('source_asset_sha256', ''),
            'source_archive_sha256': record.get('source_archive_sha256', ''),
            'license_url': record.get('license_url'),
            'tikz_status': record.get('tikz_status', ''),
            'review_status': record.get('review_status', 'pending'),
        })
    pngs = {entry['path'] for entry in remote_files if entry['path'].endswith('.png')}
    if pngs != {r['archive']['path_in_repo'] for r in records}:
        raise ValueError('Remote PNG inventory differs from archived collection')
    return moves, expected, metadata


def prepare(root, work):
    root, work = Path(root).resolve(), Path(work).resolve()
    before = json.loads((work / 'remote-before.json').read_text())
    if not before['private']:
        raise ValueError('Expected private repository')
    with closing(sqlite3.connect((root / 'collection.sqlite3').as_uri() + '?mode=ro', uri=True)) as db:
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Invalid database')
        records = [json.loads(row[0]) for row in db.execute('SELECT record FROM images ORDER BY rowid')]
        if not records or any(r.get('storage_status') != 'archived' for r in records):
            raise ValueError('All images must be archived before unifying')
        moves, expected, metadata = index_records(records, before['files'])
        upload = work / 'upload'
        (upload / 'images').mkdir(parents=True, exist_ok=True)
        (upload / 'provenance').mkdir(exist_ok=True)
        with closing(sqlite3.connect(upload / 'provenance/collection.sqlite3')) as snapshot:
            db.backup(snapshot)
        reports = [{'paper_id': row[0], 'status': row[1], 'report': json.loads(row[2])}
                   for row in db.execute('SELECT id,status,report FROM papers ORDER BY id')]
    write_records(upload / 'images/metadata.jsonl', metadata)
    write_records(upload / 'provenance/images.jsonl', records)
    write_records(upload / 'provenance/reports.jsonl', reports)
    receipts = [json.loads(p.read_text()) for p in sorted((root / 'archives').glob('batch-*/archive_receipt.json'))]
    write_json(upload / 'provenance/archive_receipts.json', receipts)
    coverage = {'images': len(records), 'papers': len({r['versioned_id'] for r in records}),
                'first_submission': min(r['submitted'] for r in records),
                'last_submission': max(r['submitted'] for r in records),
                'raw_layout_revision': before['revision'], 'raw_layout_tag': 'raw-upload-batches-v1',
                'cleaning_complete': False, 'licenses_verified': False}
    write_json(upload / 'provenance/collection_summary.json', coverage)
    plan = {'repo_id': before['repo_id'], 'base_revision': before['revision'],
            'moves': moves, 'expected': expected, 'image_count': len(records),
            'legacy_paths': ['batches', 'checkpoints', 'metadata', 'reports', 'images.jsonl', 'batch_summary.json']}
    write_json(work / 'plan.json', plan)
    card = f'''---
pretty_name: arXiv Scientific Figure Candidates
task_categories:
- image-to-text
configs:
- config_name: default
  data_files:
  - split: train
    path: images/**
---
# arXiv Scientific Figure Candidates

One unified collection of **{coverage['images']:,} scientific figure candidate assets**
from **{coverage['papers']:,} arXiv papers**, with captions and source provenance.
It is a raw collection pending visual review and near-duplicate/panel cleaning,
not an approved reconstruction or training dataset. No ground-truth TikZ code is supplied.

## Use

```python
from datasets import load_dataset

dataset = load_dataset(
    "{before['repo_id']}", split="train", streaming=True, token=True,
)
sample = next(iter(dataset))
image = sample["image"]
caption = sample["caption"]
```

The repository is private; authenticate with an account that has access. Streaming
avoids downloading the entire image payload upfront. `train` is the storage split,
not a paper-disjoint train/validation/test assignment. Create leakage-safe splits
after cleaning, grouping by paper and duplicate group.

## Layout

```text
README.md
images/
  metadata.jsonl
  00/<image_id>.png
  01/<image_id>.png
  ...
provenance/
  images.jsonl
  collection.sqlite3
  reports.jsonl
  archive_receipts.json
  collection_summary.json
```

All images form a single dataset. The 256 hash-prefix directories are storage
shards, not batches or labels. `images/metadata.jsonl` maps `file_name` to each
image, with `image_id`, `caption`, `paper_id`, `paper_title`, submission timestamp,
dimensions, categories, source asset paths, source hashes and screening status.
`provenance/` preserves operational state; it is excluded from the dataset config.

## Collection and limitations

The requested first-submission window was July 1–November 28, 2026, but collection
stopped at 80,000 assets before completing that window. Actual represented
submission timestamps range from **{coverage['first_submission']}** to
**{coverage['last_submission']}**. Paper version 1 was inspected.

Source packages with TikZ/PGF indicators were excluded. **No indicators found does
not prove TikZ never existed.** Unsupported or unavailable sources were recorded
as unknown, rather than accepted as code-free. Literal figure asset references
were extracted; image assets may be panels or multipanel figures. Captions are raw
LaTeX, may describe multiple panels, and are not all verified against the image.
Exact rendered-pixel duplicates were removed. Near-duplicates, photographs,
unsuitable content, and caption mismatches may remain. PDF assets were rasterized.

## Provenance and rights

Source figure licenses have not been verified; `license_url` may be null. No
blanket redistribution license is assigned. Retain the source-paper provenance.
The repository remains private.

The original upload-batch layout is preserved at tag `raw-upload-batches-v1` and
the original immutable commit references recorded in `provenance/archive_receipts.json`.
Existing local archive pointers still resolve through those original commits.
Collector source: https://github.com/rahulprasath-s/arxiv-figure-pipeline
'''
    (upload / 'README.md').write_text(card, encoding='utf-8')
    print(json.dumps({**coverage, 'server_side_moves': len(moves)}, indent=2), flush=True)
    return plan


def remote_inventory(api, repo, revision):
    result = {}
    for entry in api.list_repo_tree(repo, repo_type='dataset', revision=revision, recursive=True):
        if not hasattr(entry, 'size'):
            continue
        lfs = getattr(entry, 'lfs', None)
        result[entry.path] = {'size': entry.size, 'sha256': (lfs['sha256'] if isinstance(lfs, dict) else lfs.sha256) if lfs else None,
                              'blob_id': entry.blob_id}
        if len(result) % 10000 == 0:
            print(f'Inventoried {len(result)} remote files at {revision}', flush=True)
    return result


def verify_images(current, expected):
    pngs = {p for p in current if p.endswith('.png')}
    if pngs != set(expected):
        raise ValueError(f'Image path mismatch: {len(pngs)} remote, {len(expected)} expected')
    for path, entry in expected.items():
        if current[path]['sha256'] != entry['sha256'] or current[path]['size'] != entry['size']:
            raise ValueError(f'Image content changed: {path}')


def apply(work, batch_size=1000):
    from huggingface_hub import HfApi, CommitOperationCopy, CommitOperationDelete, CommitOperationAdd
    work = Path(work)
    plan = json.loads((work / 'plan.json').read_text())
    api = HfApi(); repo = plan['repo_id']
    info = api.dataset_info(repo)
    if not info.private:
        raise ValueError('Repository must remain private')
    tag = 'raw-upload-batches-v1'
    tags = {entry.name: entry.target_commit for entry in api.list_repo_refs(repo, repo_type='dataset').tags}
    if tag not in tags:
        api.create_tag(repo, tag=tag, revision=plan['base_revision'], repo_type='dataset')
    elif tags[tag] != plan['base_revision']:
        raise ValueError('Backup tag already points to a different snapshot')
    print('Backup tag preserved:', tag, flush=True)
    before = json.loads((work / 'remote-before.json').read_text())
    progress_path = work / 'progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    if info.sha == before['revision']:
        current = {r['path']: r for r in before['files']}
    elif info.sha == progress.get('revision'):
        current = {r['path']: r for r in before['files']}
        completed = progress.get('moved_total', progress.get('moved_this_run', 0))
        for move in plan['moves'][:completed]:
            current[move['target']] = {k: move[k] for k in ['size', 'sha256']}
            current.pop(move['source'], None)
    else:
        current = remote_inventory(api, repo, info.sha)
    remaining = []
    for move in plan['moves']:
        target = current.get(move['target'])
        if target and (target['sha256'] != move['sha256'] or target['size'] != move['size']):
            raise ValueError('Conflicting destination')
        if move['source'] in current:
            remaining.append(move)
        elif not target:
            raise ValueError('Neither original nor destination exists')
    head = info.sha
    completed_before = len(plan['moves']) - len(remaining)
    for start in range(0, len(remaining), batch_size):
        chunk = remaining[start:start + batch_size]
        operations = []
        for move in chunk:
            operations += [CommitOperationCopy(src_path_in_repo=move['source'], path_in_repo=move['target'], src_revision=plan['base_revision']),
                           CommitOperationDelete(path_in_repo=move['source'], is_folder=False)]
        commit = api.create_commit(repo, repo_type='dataset', operations=operations, parent_commit=head,
                                   commit_message=f'Unify image paths ({start + len(chunk)}/{len(remaining)} remaining)')
        head = commit.oid
        write_json(work / 'progress.json', {'revision': head, 'moved_this_run': start + len(chunk),
                                           'moved_total': completed_before + start + len(chunk)})
        print(f'Moved {start + len(chunk)}/{len(remaining)} images server-side: {head}', flush=True)
    current = remote_inventory(api, repo, head)
    verify_images(current, plan['expected'])
    print('All image paths, sizes and content hashes verified:', plan['image_count'], flush=True)
    operations = [CommitOperationAdd(path_in_repo=p.relative_to(work / 'upload').as_posix(), path_or_fileobj=p)
                  for p in sorted((work / 'upload').rglob('*')) if p.is_file()]
    for path in plan['legacy_paths']:
        if path in current or any(p.startswith(path + '/') for p in current):
            operations.append(CommitOperationDelete(path_in_repo=path, is_folder=path not in current))
    commit = api.create_commit(repo, repo_type='dataset', operations=operations, parent_commit=head,
                               commit_message='Publish unified image index and consolidate collection provenance')
    final = remote_inventory(api, repo, commit.oid)
    verify_images(final, plan['expected'])
    for path in (work / 'upload').rglob('*'):
        if not path.is_file():
            continue
        relative = path.relative_to(work / 'upload').as_posix()
        entry = final.get(relative)
        if not entry or entry['size'] != path.stat().st_size:
            raise ValueError(f'Metadata missing or changed: {relative}')
        if entry['sha256']:
            matches = entry['sha256'] == sha256(path)
        else:
            import hashlib
            data = path.read_bytes()
            matches = entry['blob_id'] == hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        if not matches:
            raise ValueError(f'Metadata hash differs: {relative}')
    for path in plan['legacy_paths']:
        if path in final or any(p.startswith(path + '/') for p in final):
            raise ValueError('Legacy upload tree remains at HEAD')
    receipt = {'repo_id': repo, 'revision': commit.oid, 'image_count': plan['image_count'],
               'all_image_hashes_verified': True, 'backup_tag': tag}
    write_json(work / 'verified-unification.json', receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--batch-size', type=int, default=1000)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error('--batch-size must be positive')
    args.work.mkdir(parents=True, exist_ok=True)
    if not (args.work / 'remote-before.json').exists():
        from huggingface_hub import HfApi
        api = HfApi()
        info = api.dataset_info(args.repo)
        indexed = remote_inventory(api, args.repo, info.sha)
        files = [{'path': path, **entry} for path, entry in indexed.items()]
        write_json(args.work / 'remote-before.json', {'repo_id': args.repo,
                   'revision': info.sha, 'private': info.private, 'files': files})
    if json.loads((args.work / 'remote-before.json').read_text())['repo_id'] != args.repo:
        raise ValueError('Work folder belongs to a different repository')
    if not (args.work / 'plan.json').exists():
        prepare(args.root, args.work)
    if args.apply:
        apply(args.work, args.batch_size)
