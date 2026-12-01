"""Record manual pilot decisions by stable image ID without changing raw data."""
import argparse
import datetime as dt
import json
from pathlib import Path

from .common import read_records, sha256, write_records


def update_labels(sample_manifest, output, decisions):
    sample_manifest, output = Path(sample_manifest), Path(output)
    records = read_records(sample_manifest)
    sample_hash = sha256(sample_manifest)
    existing = {r['image_id']: r for r in read_records(output)} if output.exists() else {}
    if any(r['sample_manifest_sha256'] != sample_hash for r in existing.values()):
        raise ValueError('Sample numbering changed; refusing to misassign previous labels')
    indices = [int(number) for number in decisions]
    if len(set(indices)) != len(indices):
        raise ValueError('Duplicate sample numbers')
    for key, payload in decisions.items():
        number = int(key)
        if not 1 <= number <= len(records):
            raise ValueError(f'Invalid sample number: {number}')
        decision = payload['decision']
        if decision not in {'keep', 'exclude', 'needs_review'}:
            raise ValueError(f'Invalid decision: {decision}')
        record = records[number - 1]
        image_id = record.get('pixel_sha256') or record['curation']['image_id']
        previous = existing.get(image_id, {})
        reasons = payload.get('reasons', previous.get('reasons', []) if previous.get('decision') == decision else [])
        flags = payload.get('flags', previous.get('flags', []))
        if not all(isinstance(value, list) and all(isinstance(item, str) for item in value)
                   for value in [reasons, flags]):
            raise ValueError('Reasons and flags must be lists of strings')
        existing[image_id] = {'image_id': image_id, 'sample_number': number,
                              'decision': decision, 'reasons': reasons, 'flags': flags,
                              'reviewer': 'user', 'reviewed_at': dt.datetime.now(dt.timezone.utc).isoformat(),
                              'sample_manifest_sha256': sample_hash,
                              'paper_id': record['versioned_id']}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_records(output, sorted(existing.values(), key=lambda r: r['sample_number']))
    return {decision: sum(r['decision'] == decision for r in existing.values())
            for decision in ['keep', 'exclude', 'needs_review']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--decisions', type=Path, required=True,
                        help='JSON object mapping gallery numbers to decision/reasons/flags')
    args = parser.parse_args()
    print(json.dumps(update_labels(args.sample_manifest, args.output,
                                  json.loads(args.decisions.read_text())), indent=2))
