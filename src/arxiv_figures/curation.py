"""Freeze archived candidates for curation without downloading image payloads."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .common import write_records


def initialize(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing cleaning manifest')
    with closing(sqlite3.connect((root / 'collection.sqlite3').as_uri() + '?mode=ro', uri=True)) as db:
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Database integrity failed')
        records = []
        for image_id, value in db.execute('SELECT hash,record FROM images ORDER BY rowid'):
            record = json.loads(value)
            if record.get('storage_status') != 'archived' or not record.get('archive', {}).get('revision'):
                raise ValueError('All candidates must have pinned archive locations')
            record['curation'] = {'image_id': image_id, 'decision': 'pending',
                                  'duplicate_group': None, 'panel_status': 'not_checked',
                                  'quality_status': 'not_checked', 'reasons': []}
            records.append(record)
    if not records:
        raise ValueError('Collection is empty')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_records(output, records)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print('Candidates frozen:', initialize(args.root, args.output))
