#!/usr/bin/env python3
"""Build a small offline gallery of candidate pairs. Raw images are read only."""
import argparse
import hashlib
import html
import json
from pathlib import Path, PurePosixPath
import random

from PIL import Image, ImageOps


def build(raw, pairs, output, per_bucket=10, seed=42):
    raw, pairs, output = Path(raw).resolve(), Path(pairs).resolve(), Path(output).resolve()
    if output.is_relative_to(raw):
        raise ValueError('Gallery must be outside raw dataset')
    if per_bucket < 1:
        raise ValueError('per-bucket must be positive')
    payload = pairs.read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    buckets = {'pHash 0-1': [], 'pHash 2-3': [], 'pHash 4+': []}
    for row in rows:
        distance = row['phash_distance']
        bucket = 'pHash 0-1' if distance <= 1 else 'pHash 2-3' if distance <= 3 else 'pHash 4+'
        buckets[bucket].append(row)
    rng = random.Random(seed)
    selected = []
    for bucket, group in buckets.items():
        for row in rng.sample(group, min(per_bucket, len(group))):
            selected.append(dict(row, sampling_bucket=bucket))
    # Validate source paths before creating any gallery outputs.
    paths = []
    base = (raw / 'images').resolve()
    for row in selected:
        sources = []
        for side in ('a', 'b'):
            relative = PurePosixPath(row[f'file_name_{side}'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe source path')
            path = base / relative
            if path.is_symlink() or not path.resolve().is_relative_to(base):
                raise ValueError('Source escapes image directory')
            if not path.is_file():
                raise FileNotFoundError(path)
            sources.append(path)
        paths.append(sources)
    output.mkdir(parents=True, exist_ok=False)
    thumbnails = output / 'thumbnails'
    thumbnails.mkdir()
    cards = []
    for number, (row, sources) in enumerate(zip(selected, paths), 1):
        figures = []
        for side, source in zip(('a', 'b'), sources):
            name = f'{number:03d}-{side}.jpg'
            with Image.open(source) as original:
                original.load()
                image = original.convert('RGB')
                image.thumbnail((1000, 800), Image.Resampling.LANCZOS)
                image = ImageOps.expand(image, border=8, fill='white')
                image.save(thumbnails / name, quality=90)
            identifier = html.escape(row[f'image_id_{side}'])
            figures.append(f'<figure><img src="thumbnails/{name}"><figcaption>{side.upper()}: {identifier}</figcaption></figure>')
        row['review_number'] = number
        cards.append(f'<section><h2>Pair {number}: pHash {row["phash_distance"]}, '
                     f'dHash {row["dhash_distance"]}</h2><div class="pair">'
                     + ''.join(figures) + '</div></section>')
    page = '''<!doctype html><meta charset="utf-8"><title>Duplicate candidate review</title>
<style>body{font-family:system-ui;margin:24px}section{border-bottom:2px solid #bbb;padding:12px 0}
.pair{display:flex;gap:12px}figure{width:50%;margin:0}img{width:100%;height:auto}
figcaption{overflow-wrap:anywhere;font-size:12px}</style>
<h1>Duplicate candidate review</h1><p>For each pair choose: duplicate, keep both,
or unsure. Compare labels, plotted data, legends and panels. A similar layout
alone does not make a duplicate. Thumbnails can hide small differences;
inspect originals before final exclusion. No images have been excluded.</p>'''
    (output / 'gallery.html').write_text(page + ''.join(cards), encoding='utf-8')
    (output / 'sample_pairs.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in selected), encoding='utf-8')
    summary = {'input_sha256': hashlib.sha256(payload).hexdigest(), 'seed': seed,
               'population_pairs': len(rows), 'sample_pairs': len(selected),
               'bucket_population': {k: len(v) for k, v in buckets.items()},
               'per_bucket': per_bucket, 'automatic_exclusions': 0}
    (output / 'sample_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('Gallery:', output / 'gallery.html')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-bucket', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    build(**vars(parser.parse_args()))
