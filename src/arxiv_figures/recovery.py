"""One-time migration recovery that respects Hub Retry-After deadlines."""
import argparse
import datetime as dt
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import time
import traceback

from .common import write_json
from .unify import apply


def retry_delay(headers, now=None):
    now = time.time() if now is None else now
    headers = {key.lower(): value for key, value in headers.items()}
    value = headers.get('retry-after', '3600')
    try:
        delay = max(0, float(value))
    except ValueError:
        return max(0, parsedate_to_datetime(value).timestamp() + 10 - now)
    anchor = parsedate_to_datetime(headers['date']).timestamp() if headers.get('date') else now
    return max(0, anchor + delay + 10 - now)


def wait_for_retry(delay, sleep=time.sleep):
    # Short sleeps permit graceful interruption; callers may launch under caffeinate.
    while delay > 0:
        interval = min(30, delay)
        sleep(interval)
        delay -= interval


def check_loader(repo, revision, cache_dir):
    from datasets import Image, load_dataset
    dataset = load_dataset(repo, revision=revision, split='train', streaming=True,
                           token=True, cache_dir=str(cache_dir))
    if not {'image', 'caption', 'paper_id'} <= set(dataset.features) or 'label' in dataset.features:
        raise ValueError('Unexpected unified dataset features')
    identifiers, count = set(), 0
    for row in dataset.cast_column('image', Image(decode=False)):
        identifiers.add(row['image_id'])
        count += 1
    decoded = []
    for row in dataset.take(3):
        row['image'].load()
        if row['image'].size != (row['width'], row['height']):
            raise ValueError('Decoded dimensions differ from metadata')
        decoded.append({'image_id': row['image_id'], 'size': list(row['image'].size)})
    return {'loader_rows_verified': count, 'unique_image_ids': len(identifiers), 'decoded_samples': decoded}


def recover(work, initial_headers=None, batch_size=5000, verify_loader=True):
    from huggingface_hub.errors import HfHubHTTPError
    work = Path(work).resolve()
    def state(**values):
        write_json(work / 'background-status.json',
                   {'updated_at': dt.datetime.now(dt.timezone.utc).isoformat(), **values})
        print(json.dumps(values), flush=True)
    def pause(headers):
        delay = retry_delay(headers)
        state(status='waiting_for_hugging_face_rate_limit',
              retry_at=dt.datetime.fromtimestamp(time.time() + delay, dt.timezone.utc).isoformat())
        wait_for_retry(delay)
    try:
        if initial_headers:
            pause(initial_headers)
        while True:
            state(status='resuming_server_side_reorganization')
            try:
                receipt = apply(work, batch_size=batch_size)
                break
            except HfHubHTTPError as error:
                response = error.response
                if response is not None and response.status_code == 429:
                    pause(dict(response.headers))
                elif response is not None and response.status_code in {400, 413} and batch_size > 1000:
                    batch_size = 1000
                else:
                    raise
        if verify_loader:
            state(status='testing_unified_dataset_loader', revision=receipt['revision'])
            result = check_loader(receipt['repo_id'], receipt['revision'], work / 'loader-cache')
            if result['loader_rows_verified'] != receipt['image_count'] or result['unique_image_ids'] != receipt['image_count']:
                raise ValueError('Loaded metadata count differs from verified image count')
            receipt = {**receipt, **result}
            write_json(work / 'dataset-loader-verification.json', receipt)
        state(status='complete', **receipt)
        return receipt
    except BaseException as error:
        state(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--retry-details', type=Path)
    parser.add_argument('--batch-size', type=int, default=5000)
    parser.add_argument('--skip-loader-check', action='store_true')
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error('--batch-size must be positive')
    headers = json.loads(args.retry_details.read_text())['headers'] if args.retry_details else None
    recover(args.work, headers, args.batch_size, not args.skip_loader_check)
