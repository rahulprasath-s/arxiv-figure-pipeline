#!/usr/bin/env python3
"""Validate a local ImageFolder collection and checkpoint perceptual fingerprints.

Standalone for cluster use: requires only Pillow and ImageHash plus the standard
library. No network calls, image deletion, or automatic duplicate decisions.
Run only one validator per output directory. Resubmit the same command to resume.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path, PurePosixPath
import sqlite3
import warnings

import imagehash
from PIL import Image


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def image_path(raw, record):
    relative = PurePosixPath(record['file_name'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe image path in metadata')
    path = raw / 'images' / relative
    if path.is_symlink() or not path.resolve().is_relative_to((raw / 'images').resolve()):
        raise ValueError('Image path escapes the raw collection or is a symlink')
    return path


def check_one(raw, record):
    result = {'image_id': record['image_id'], 'file_name': record['file_name']}
    stage = 'file_read'
    try:
        path = image_path(raw, record)
        before = path.stat()
        payload = path.read_bytes()
        result['file_sha256'] = hashlib.sha256(payload).hexdigest()
        stage = 'image_decode'
        with Image.open(io.BytesIO(payload)) as original:
            original.load()
            image = original.convert('RGB')
        result.update(width=image.width, height=image.height)
        stage = 'dimensions'
        if (image.width, image.height) != (record['width'], record['height']):
            raise ValueError('Image dimensions do not match metadata')
        stage = 'pixel_identity'
        digest = hashlib.sha256(f'{image.width}x{image.height}:RGB:'.encode() + image.tobytes()).hexdigest()
        result['pixel_sha256'] = digest
        if digest != record['image_id']:
            raise ValueError('Decoded RGB pixels do not match expected image ID')
        stage = 'fingerprint'
        result['phash'] = str(imagehash.phash(image, hash_size=8))
        result['dhash'] = str(imagehash.dhash(image, hash_size=8))
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('Image changed while being checked')
        result.update(status='valid', size=after.st_size, mtime_ns=after.st_mtime_ns)
    except Exception as error:
        result.update(status='invalid', error_stage=stage,
                      error=f'{type(error).__name__}: {error}')
    return result


def export_results(database, output, expected):
    valid_tmp = output / 'fingerprints.jsonl.tmp'
    invalid_tmp = output / 'validation_errors.jsonl.tmp'
    counts = {'valid': 0, 'invalid': 0}
    with valid_tmp.open('w') as valid, invalid_tmp.open('w') as invalid:
        for value, in database.execute('SELECT result FROM results ORDER BY image_id'):
            record = json.loads(value)
            counts[record['status']] += 1
            stream = valid if record['status'] == 'valid' else invalid
            stream.write(value + '\n')
    valid_tmp.replace(output / 'fingerprints.jsonl')
    invalid_tmp.replace(output / 'validation_errors.jsonl')
    summary = {'expected_images': expected, 'checked_images': sum(counts.values()),
               'valid_images': counts['valid'], 'invalid_images': counts['invalid'],
               'complete': sum(counts.values()) == expected,
               'automatic_exclusions': 0}
    temporary = output / 'summary.json.tmp'
    temporary.write_text(json.dumps(summary, indent=2))
    temporary.replace(output / 'summary.json')
    return summary


def run(raw, output, workers=4, expected_count=80000):
    raw, output = Path(raw).resolve(), Path(output).resolve()
    if workers < 1:
        raise ValueError('Worker count must be positive')
    if output.is_relative_to(raw):
        raise ValueError('Keep validation outputs outside the raw dataset')
    manifest = raw / 'images/metadata.jsonl'
    with manifest.open(encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if len(records) != expected_count or len({r['image_id'] for r in records}) != expected_count:
        raise ValueError('Unexpected metadata count or duplicate image IDs')
    output.mkdir(parents=True, exist_ok=True)
    config = json.dumps({'raw': str(raw), 'metadata_sha256': sha256_file(manifest),
                         'algorithm': 'rgb-phash64-dhash64-v1',
                         'Pillow': version('Pillow'), 'ImageHash': version('ImageHash')}, sort_keys=True)
    warnings.simplefilter('error', Image.DecompressionBombWarning)
    with closing(sqlite3.connect(output / 'fingerprints.sqlite3', timeout=60)) as database:
        database.execute('CREATE TABLE IF NOT EXISTS configuration (id INTEGER PRIMARY KEY, value TEXT)')
        database.execute('CREATE TABLE IF NOT EXISTS results (image_id TEXT PRIMARY KEY, result TEXT)')
        previous = database.execute('SELECT value FROM configuration WHERE id=1').fetchone()
        if previous and previous[0] != config:
            raise ValueError('Dataset or fingerprint environment changed; use a new output directory')
        database.execute('INSERT OR IGNORE INTO configuration VALUES (1,?)', (config,))
        database.commit()
        cached = {}
        for value, in database.execute('SELECT result FROM results'):
            result = json.loads(value)
            if result['status'] == 'valid':
                cached[result['image_id']] = (result['size'], result['mtime_ns'])
        pending = []
        for record in records:
            try:
                path = image_path(raw, record)
                stat = path.stat()
                if cached.get(record['image_id']) == (stat.st_size, stat.st_mtime_ns):
                    continue
            except (OSError, ValueError):
                pass
            pending.append(record)
        print(f'Expected: {len(records):,}; reusable valid checkpoints: {len(records)-len(pending):,}; to check: {len(pending):,}', flush=True)
        done = len(records) - len(pending)
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(pending), 512):
                    block = pending[start:start + 512]
                    for number, result in enumerate(pool.map(lambda row: check_one(raw, row), block), 1):
                        database.execute('INSERT OR REPLACE INTO results VALUES (?,?)',
                                         (result['image_id'], json.dumps(result)))
                        if number % 128 == 0:
                            database.commit()
                    database.commit()
                    done += len(block)
                    print(f'Checked {done:,}/{len(records):,}', flush=True)
        finally:
            database.rollback()  # Incomplete transactions are safely retried.
            summary = export_results(database, output, len(records))
            print(json.dumps(summary, indent=2), flush=True)
    print('Fingerprints:', output / 'fingerprints.jsonl', flush=True)
    print('Errors:', output / 'validation_errors.jsonl', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--expected-count', type=int, default=80000)
    args = parser.parse_args()
    run(args.raw, args.output, args.workers, args.expected_count)


if __name__ == '__main__':
    main()
