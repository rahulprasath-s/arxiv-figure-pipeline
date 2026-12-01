"""Bounded-storage perceptual-fingerprint pilot; never auto-excludes images."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import html
import json
from pathlib import Path
import random
import re
import shutil
import sqlite3
import tempfile
from urllib.parse import quote

from .common import inside, read_records, sha256, write_json, write_records


def select_pilot(records, seeds=(), per_batch=100, max_per_paper=5, seed=42):
    if per_batch <= 0 or max_per_paper <= 0:
        raise ValueError('Sample sizes must be positive')
    by_id = {r['pixel_sha256']: r for r in records}
    if len(by_id) != len(records):
        raise ValueError('Duplicate IDs in candidate manifest')
    groups, seed_groups = defaultdict(list), defaultdict(list)
    for record in records:
        groups[record['archive']['batch_id']].append(record)
    for record in seeds:
        candidate = by_id[record['pixel_sha256']]
        seed_groups[candidate['archive']['batch_id']].append(candidate)
    rng, selected, seen, paper_counts = random.Random(seed), [], set(), Counter()
    for batch in sorted(groups):
        count = 0
        def add(record):
            nonlocal count
            image_id, paper = record['pixel_sha256'], record['versioned_id']
            if count >= per_batch or image_id in seen or paper_counts[paper] >= max_per_paper:
                return False
            selected.append(record)
            seen.add(image_id)
            paper_counts[paper] += 1
            count += 1
            return True
        seeded_papers = []
        if len(seed_groups[batch]) > per_batch:
            raise ValueError('Batch quota is smaller than the existing review sample')
        for record in seed_groups[batch]:
            if not add(record):
                raise ValueError('Seed sample exceeds paper diversity limits')
            if record['versioned_id'] not in seeded_papers:
                seeded_papers.append(record['versioned_id'])
        papers = defaultdict(list)
        for record in groups[batch]:
            papers[record['versioned_id']].append(record)
        remaining = sorted(set(papers) - set(seeded_papers))
        rng.shuffle(remaining)
        for paper in seeded_papers + remaining:
            variants = sorted(papers[paper], key=lambda r: r['pixel_sha256'])
            rng.shuffle(variants)
            for record in variants:
                add(record)
            if count == per_batch:
                break
        if count != per_batch:
            raise ValueError(f'Cannot fill {batch} within per-paper limits')
    if not selected:
        raise ValueError('No candidate images')
    return selected


def fingerprint(path, expected_id, thumbnail):
    import imagehash
    from PIL import Image, ImageOps
    with Image.open(path) as original:
        original.load()
        image = original.convert('RGB')
    image_id = hashlib.sha256(f'{image.width}x{image.height}:RGB:'.encode() + image.tobytes()).hexdigest()
    if image_id != expected_id:
        raise ValueError('Decoded pixels do not match the archived image ID')
    result = {'image_id': image_id, 'phash': str(imagehash.phash(image, hash_size=8)),
              'dhash': str(imagehash.dhash(image, hash_size=8)),
              'width': image.width, 'height': image.height}
    preview = ImageOps.contain(image, (600, 450))
    temporary = thumbnail.with_suffix('.jpg.tmp')
    preview.save(temporary, format='JPEG', quality=92)
    temporary.replace(thumbnail)
    return result


def similar_pairs(features, max_distance=12):
    if not 0 <= max_distance <= 64:
        raise ValueError('pHash distance must be in [0, 64]')
    pairs = []
    for index, first in enumerate(features):
        for second in features[index + 1:]:
            distance = (int(first['phash'], 16) ^ int(second['phash'], 16)).bit_count()
            if distance <= max_distance:
                pairs.append({'first': first['image_id'], 'second': second['image_id'],
                              'phash_distance': distance,
                              'dhash_distance': (int(first['dhash'], 16) ^ int(second['dhash'], 16)).bit_count(),
                              'aspect_ratio_difference': abs(first['width'] / first['height'] - second['width'] / second['height'])})
    return sorted(pairs, key=lambda r: (r['phash_distance'], r['dhash_distance'],
                                        r['aspect_ratio_difference'], r['first'], r['second']))


def gallery(output, pairs, records, limit):
    cards = []
    for number, pair in enumerate(pairs[:limit], 1):
        cells = []
        for key in ['first', 'second']:
            image_id = pair[key]
            record = records[image_id]
            archive = record['archive']
            url = f'https://huggingface.co/datasets/{archive["repo_id"]}/blob/{archive["revision"]}/{quote(archive["path_in_repo"], safe="/")}'
            cells.append(f'<div><a target="_blank" rel="noopener" href="{html.escape(url, quote=True)}">'
                         f'<img src="thumbnails/{image_id}.jpg"></a>'
                         f'<p>{html.escape(record["versioned_id"])} · {html.escape(image_id[:12])}</p>'
                         f'<p>{html.escape(record.get("caption_tex", "")[:800])}</p></div>')
        cards.append(f'<article><h2>Pair {number}: pHash {pair["phash_distance"]}/64 · dHash {pair["dhash_distance"]}/64</h2>'
                     f'<section>{"".join(cells)}</section></article>')
    heading = ('These are similarity candidates, not duplicate decisions. Even distance 0 can occur for scientifically '
               'different plots. Compare labels, data points, legends, and panels. Click an image for its pinned '
               'full-resolution original on Hugging Face; private-repository access is required.')
    page = '<!doctype html><meta charset="utf-8"><title>Near-duplicate pilot</title>'
    page += '<style>body{font:16px system-ui;background:#eef2f6;margin:24px}article{background:white;padding:18px;margin:20px 0}section{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{width:100%;height:400px;object-fit:contain}p{overflow-wrap:anywhere;line-height:1.5}</style>'
    page += f'<h1>Near-duplicate pilot: {len(pairs)} candidate pairs</h1><p>{heading}</p>'
    page += ''.join(cards) if cards else '<p>No pairs fall within this exploratory distance threshold.</p>'
    (output / 'pairs.html').write_text(page, encoding='utf-8')


def run(manifest, output, review_sample=None, per_batch=100, max_per_paper=5,
        seed=42, max_distance=12, pair_limit=40, downloader=None):
    if pair_limit <= 0:
        raise ValueError('pair_limit must be positive')
    if not 0 <= max_distance <= 64:
        raise ValueError('pHash distance must be in [0, 64]')
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'thumbnails').mkdir(exist_ok=True)
    review_sample = Path(review_sample).resolve() if review_sample else None
    sample_manifest = review_sample / 'images.jsonl' if review_sample else None
    seeds = read_records(sample_manifest) if sample_manifest else []
    config = {'manifest_sha256': sha256(manifest),
              'sample_sha256': sha256(sample_manifest) if sample_manifest else None,
              'per_batch': per_batch, 'max_per_paper': max_per_paper, 'seed': seed,
              'fingerprint_version': 'rgb-phash64-dhash64-v1'}
    config_path = output / 'config.json'
    selection = output / 'selection.jsonl'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError('Selection inputs changed; use a different pilot directory')
    else:
        selected = select_pilot(read_records(manifest), seeds, per_batch, max_per_paper, seed)
        write_records(selection, selected)
        write_json(config_path, config)
    selected = read_records(selection)
    local = {r['pixel_sha256']: inside(review_sample, r['image_file']) for r in seeds}
    if downloader is None:
        from huggingface_hub import hf_hub_download
        downloader = hf_hub_download
    print(f'Selected {len(selected)} images; full originals are temporary, only thumbnails and fingerprints are retained.', flush=True)
    with closing(sqlite3.connect(output / 'fingerprints.sqlite3')) as db:
        db.execute('CREATE TABLE IF NOT EXISTS fingerprints (image_id TEXT PRIMARY KEY, result TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS errors (image_id TEXT PRIMARY KEY, error TEXT)')
        for number, record in enumerate(selected, 1):
            image_id = record['pixel_sha256']
            if not re.fullmatch(r'[0-9a-f]{64}', image_id):
                raise ValueError('Invalid image ID')
            thumbnail = output / 'thumbnails' / f'{image_id}.jpg'
            if db.execute('SELECT 1 FROM fingerprints WHERE image_id=?', (image_id,)).fetchone() and thumbnail.is_file():
                continue
            if shutil.disk_usage(output).free < 1024**3:
                raise RuntimeError('Less than 1 GiB free; pilot paused before another download')
            try:
                if image_id in local and local[image_id].is_file():
                    result = fingerprint(local[image_id], image_id, thumbnail)
                else:
                    archive = record['archive']
                    with tempfile.TemporaryDirectory(prefix='single-image-', dir=output) as temporary:
                        target = inside(Path(temporary), archive['path_in_repo'])
                        path = downloader(repo_id=archive['repo_id'], repo_type='dataset',
                                          revision=archive['revision'], filename=archive['path_in_repo'],
                                          local_dir=Path(temporary))
                        if Path(path).resolve() != target.resolve():
                            raise ValueError('Unexpected download destination')
                        result = fingerprint(path, image_id, thumbnail)
                db.execute('INSERT OR REPLACE INTO fingerprints VALUES (?,?)', (image_id, json.dumps(result)))
                db.execute('DELETE FROM errors WHERE image_id=?', (image_id,))
                db.commit()
            except sqlite3.Error:
                raise
            except OSError as error:
                if error.errno in {28, 122}:
                    raise
                db.execute('INSERT OR REPLACE INTO errors VALUES (?,?)', (image_id, str(error)))
                db.commit()
                print(f'Image failed: {image_id[:12]}: {error}', flush=True)
            except Exception as error:
                db.execute('INSERT OR REPLACE INTO errors VALUES (?,?)', (image_id, str(error)))
                db.commit()
                print(f'Image failed: {image_id[:12]}: {error}', flush=True)
            if number % 25 == 0:
                print(f'Processed {number}/{len(selected)}', flush=True)
        features = [json.loads(row[0]) for row in db.execute('SELECT result FROM fingerprints ORDER BY image_id')]
        errors = [{'image_id': row[0], 'error': row[1]} for row in db.execute('SELECT image_id,error FROM errors')]
    pairs = similar_pairs(features, max_distance)
    write_records(output / 'fingerprints.jsonl', features)
    write_records(output / 'candidate_pairs.jsonl', pairs)
    gallery(output, pairs, {r['pixel_sha256']: r for r in selected}, pair_limit)
    summary = {'selected_images': len(selected), 'fingerprinted_images': len(features),
               'failed_images': len(errors), 'candidate_pairs': len(pairs),
               'max_phash_distance': max_distance, 'displayed_pairs': min(len(pairs), pair_limit),
               'automatic_exclusions': 0, 'errors': errors}
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    print('Pair gallery:', output / 'pairs.html', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--review-sample', type=Path)
    parser.add_argument('--per-batch', type=int, default=100)
    parser.add_argument('--max-per-paper', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-distance', type=int, default=12)
    parser.add_argument('--pair-limit', type=int, default=40)
    args = parser.parse_args()
    run(args.manifest, args.output, args.review_sample, args.per_batch,
        args.max_per_paper, args.seed, args.max_distance, args.pair_limit)


if __name__ == '__main__':
    main()
