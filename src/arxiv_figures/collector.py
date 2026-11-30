#!/usr/bin/env python3
"""Collect review candidates, not a claim that TikZ never existed.

Requires arxiv, requests, pymupdf, pillow. Run on a compute node for PDF rendering.
Archive members are read in memory; archive paths are never extracted to disk.
"""
import argparse
import datetime as dt
import errno
import hashlib
import io
import json
import posixpath
import re
import shutil
import sqlite3
import sys
import tarfile
import time
import warnings
from pathlib import Path


SOURCE_EXTENSIONS = {'.tex', '.ltx', '.sty', '.cls', '.def', '.cfg', '.pgf', '.tikz', '.latex'}
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.pdf'}
MARKERS = re.compile(r'tikz|pgf|circuitikz', re.I)
FIGURES = re.compile(r'\\begin\s*\{(figure\*?)\}(.*?)\\end\s*\{\1\}', re.S)
GRAPHICS = re.compile(r'\\includegraphics\*?(?![a-zA-Z])')
MAX_SOURCE = 100 * 1024 * 1024
MAX_UNPACKED = 300 * 1024 * 1024
MAX_TEXT = 10 * 1024 * 1024
MAX_ASSET = 30 * 1024 * 1024
MIN_FREE_BYTES = 5 * 1024 ** 3


class LowDiskSpace(RuntimeError):
    pass


class ImageBudgetReached(LowDiskSpace):
    pass


def encode_image_with_budget(image, stored_bytes, budget_bytes, previous_bytes=0):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    data = buffer.getvalue()
    new_total = stored_bytes + len(data) - previous_bytes
    if budget_bytes is not None and new_total > budget_bytes:
        raise ImageBudgetReached(
            f'Collection paused: the next image would exceed the '
            f'{budget_bytes / 1024**3:.2f} GiB image budget. '
            'Move the collection to larger storage or increase --max-image-gib '
            'when space is available. Existing checkpoints are retained.'
        )
    return data, new_total


def ensure_free_space(path):
    free = shutil.disk_usage(path).free
    if free < MIN_FREE_BYTES:
        raise LowDiskSpace(
            f'Collection paused: only {free / 1024**3:.2f} GiB free; '
            'at least 5 GiB is required. Free space or move the collection, '
            'then resume with the same command.'
        )


def fatal_storage_error(error):
    return (isinstance(error, (LowDiskSpace, sqlite3.Error))
            or isinstance(error, OSError) and error.errno in {errno.ENOSPC, errno.EDQUOT})


def strip_comments(text):
    lines = []
    for line in text.splitlines():
        for i, char in enumerate(line):
            if char == '%' and (i - len(line[:i].rstrip('\\'))) % 2 == 0:
                line = line[:i]
                break
        lines.append(line)
    return '\n'.join(lines)


def group(text, index, opening='{', closing='}'):
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text) or text[index] != opening:
        raise ValueError('Expected a literal TeX argument')
    start = index + 1
    depth = 1
    index += 1
    while index < len(text):
        char = text[index]
        if char == '\\':
            index += 2
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return text[start:index], index + 1
        index += 1
    raise ValueError('Unclosed TeX argument')


def argument(text, index):
    while True:
        while index < len(text) and text[index].isspace():
            index += 1
        if index < len(text) and text[index] == '[':
            _, index = group(text, index, '[', ']')
        else:
            return group(text, index)


def caption(block):
    match = re.search(r'\\caption\*?(?![a-zA-Z])', block)
    if match:
        try:
            return argument(block, match.end())[0]
        except ValueError:
            pass
    return ''


def safe_name(name):
    normal = posixpath.normpath(name)
    if normal.startswith('/') or normal == '..' or normal.startswith('../'):
        raise ValueError('Unsafe source member name')
    return normal


def inspect_source(path):
    """Inspect the whole package before accepting any image references."""
    texts, hits, members = {}, [], {}
    with tarfile.open(path, 'r:*') as archive:
        total = 0
        for index, member in enumerate(archive):
            if index >= 10000:
                raise ValueError('Too many archive entries')
            name = safe_name(member.name)
            if member.issym() or member.islnk():
                raise ValueError('Linked archive member: screening incomplete')
            if not member.isfile():
                continue
            total += member.size
            if total > MAX_UNPACKED:
                raise ValueError('Unpacked source exceeds size limit')
            if name in members:
                raise ValueError('Duplicate archive member name')
            members[name] = member
            suffix = Path(name).suffix.lower()
            if suffix not in SOURCE_EXTENSIONS:
                continue
            if member.size > MAX_TEXT:
                raise ValueError('Source text exceeds size limit')
            with archive.extractfile(member) as stream:
                text = stream.read().decode('utf-8-sig')
            texts[name] = strip_comments(text)
            # Deliberately include comments and package imports in the screen.
            if suffix in {'.pgf', '.tikz'}:
                hits.append({'file': name, 'line': None, 'text': 'TikZ/PGF source asset'})
            for number, line in enumerate(text.splitlines(), 1):
                if MARKERS.search(line):
                    hits.append({'file': name, 'line': number, 'text': line[:300]})
        if not any(Path(name).suffix.lower() in {'.tex', '.ltx', '.latex'} for name in texts):
            raise ValueError('No readable LaTeX source found')
        if hits:
            return {'status': 'excluded_tikz_indicators', 'hits': hits[:100]}, []

        assets, unresolved = [], []
        seen = set()
        for tex_name, text in texts.items():
            for figure_index, figure in enumerate(FIGURES.finditer(text), 1):
                block = figure.group(2)
                for match in GRAPHICS.finditer(block):
                    try:
                        reference, _ = argument(block, match.end())
                        reference = reference.strip()
                        if any(char in reference for char in '\\#{}'):
                            raise ValueError('Macro-dependent image reference')
                        reference = safe_name(reference)
                        relative = safe_name(posixpath.join(posixpath.dirname(tex_name), reference))
                        trials = {relative, reference}
                        if not Path(reference).suffix:
                            trials |= {p + ext for p in list(trials) for ext in IMAGE_EXTENSIONS}
                        exact = {p for p in trials if p in members}
                        # Suffix fallback handles simple graphicspath directories.
                        if not exact:
                            exact = {p for p in members if any(p.endswith('/' + t) for t in trials)}
                        if len(exact) != 1:
                            raise ValueError('Missing or ambiguous image asset')
                        name = next(iter(exact))
                        if name in seen:
                            continue
                        if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
                            raise ValueError('Unsupported image format')
                        if members[name].size > MAX_ASSET:
                            raise ValueError('Image asset exceeds size limit')
                        with archive.extractfile(members[name]) as stream:
                            data = stream.read()
                        assets.append(({
                            'source_tex': tex_name, 'source_asset': name,
                            'figure_index_in_tex': figure_index,
                            'caption_tex': caption(block),
                            'source_asset_sha256': hashlib.sha256(data).hexdigest(),
                        }, data))
                        seen.add(name)
                    except ValueError as error:
                        unresolved.append({'file': tex_name, 'reason': str(error)})
        return {
            'status': 'screened_no_tikz_indicators',
            'scanned_files': sorted(texts), 'unresolved_references': unresolved,
        }, assets


def render(data, suffix):
    from PIL import Image
    if suffix.lower() == '.pdf':
        import fitz
        with fitz.open(stream=data, filetype='pdf') as document:
            if len(document) != 1:
                raise ValueError('Multi-page PDF asset skipped')
            page = document[0]
            if page.rect.width <= 0 or page.rect.height <= 0:
                raise ValueError('Invalid PDF dimensions')
            scale = min(2.0, 2500 / max(page.rect.width, page.rect.height))
            pixels = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            image = Image.frombytes('RGB', (pixels.width, pixels.height), pixels.samples)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as original:
                original.load()
                image = original.convert('RGBA')
                background = Image.new('RGBA', image.size, 'white')
                background.alpha_composite(image)
                image = background.convert('RGB')
    if min(image.size) < 150 or image.width * image.height < 60000:
        raise ValueError('Too small for the pilot quality threshold')
    if all(low == high for low, high in image.getextrema()):
        raise ValueError('Uniform image')
    return image


class Downloader:
    def __init__(self):
        import requests
        self.session = requests.Session()
        self.session.headers['User-Agent'] = 'arxiv-reconstruction-research/0.2'
        self.last = time.monotonic()

    def fetch(self, url, output):
        import requests
        if output.exists():
            return
        ensure_free_space(output.parent)
        partial = output.with_suffix('.part')
        for attempt in range(4):
            time.sleep(max(0, 3.5 - (time.monotonic() - self.last)))
            try:
                self.last = time.monotonic()
                with self.session.get(url, stream=True, timeout=(30, 180)) as response:
                    response.raise_for_status()
                    size = 0
                    with partial.open('wb') as stream:
                        for chunk in response.iter_content(1024 * 1024):
                            ensure_free_space(output.parent)
                            size += len(chunk)
                            if size > MAX_SOURCE:
                                raise ValueError('Source exceeds 100 MiB')
                            stream.write(chunk)
                partial.replace(output)
                return
            except (requests.RequestException, ValueError):
                partial.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                time.sleep(15 * (attempt + 1))
            except (LowDiskSpace, OSError):
                # Requests exceptions above retain retries; disk failures do not.
                try:
                    partial.unlink(missing_ok=True)
                except OSError:
                    pass
                raise


def export_manifest(database, root):
    # Preserve global provenance while providing a separate upload manifest for
    # locally retained, not-yet-archived images. Archived rows still deduplicate.
    temporary = root / 'images.jsonl.tmp'
    pending_temporary = root / 'pending_images.jsonl.tmp'
    with temporary.open('w', encoding='utf-8') as stream, pending_temporary.open('w', encoding='utf-8') as pending:
        for row in database.execute('SELECT record FROM images ORDER BY rowid'):
            stream.write(row[0] + '\n')
            record = json.loads(row[0])
            if record.get('storage_status', 'local') != 'archived':
                pending.write(row[0] + '\n')
    temporary.replace(root / 'images.jsonl')
    pending_temporary.replace(root / 'pending_images.jsonl')


class SplitMetadataWindow(Exception):
    """A metadata query needs a narrower date window."""


def fetch_metadata_window(client, cache, start, end):
    """Cache only completed windows; recursively split dense or failing queries.

    Endpoints are inclusive UTC minutes. Never paginate past 1,000 results.
    Partial parent results are discarded, not cached as complete.
    """
    import arxiv
    cache.mkdir(exist_ok=True)
    output = cache / f'{start:%Y%m%d%H%M}-{end:%Y%m%d%H%M}.json'
    if output.exists():
        return json.loads(output.read_text())
    query = f'submittedDate:[{start:%Y%m%d%H%M} TO {end:%Y%m%d%H%M}]'
    print(f'  querying {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC', flush=True)
    search = arxiv.Search(query=query, max_results=1000,
                          sort_by=arxiv.SortCriterion.SubmittedDate,
                          sort_order=arxiv.SortOrder.Ascending)
    records, seen = [], set()
    split_reason = None
    try:
        for paper in client.results(search):
            submitted = paper.published.astimezone(dt.timezone.utc).replace(second=0, microsecond=0)
            if not start <= submitted <= end:
                raise ValueError('API returned a paper outside the requested dates')
            versioned = re.sub(r'v\d+$', '', paper.get_short_id()) + 'v1'
            if versioned in seen:
                raise SplitMetadataWindow('duplicate IDs across API pages')
            seen.add(versioned)
            records.append({
                'versioned_id': versioned, 'title': paper.title,
                'submitted': paper.published.isoformat(), 'categories': paper.categories,
                'source_url': 'https://arxiv.org/e-print/' + versioned,
            })
            if len(records) >= 1000:
                raise SplitMetadataWindow('query reached the 1,000-record safety threshold')
    except SplitMetadataWindow as error:
        split_reason = str(error)
    except arxiv.HTTPError as error:
        if error.status != 500:
            raise
        split_reason = 'HTTP 500 after client retries'
    except arxiv.UnexpectedEmptyPageError:
        split_reason = 'unexpected empty page after client retries'
    if split_reason is not None:
        if start == end:
            raise RuntimeError(
                f'Cannot complete metadata for {start.isoformat()}: {split_reason}. '
                'No complete cache was written for this interval; retry later.'
            )
        minutes = int((end - start).total_seconds() // 60)
        middle = start + dt.timedelta(minutes=minutes // 2)
        print(f'  splitting window: {split_reason}', flush=True)
        records = fetch_metadata_window(client, cache, start, middle)
        records += fetch_metadata_window(client, cache, middle + dt.timedelta(minutes=1), end)
    temporary = output.with_suffix('.tmp')
    ensure_free_space(cache)
    temporary.write_text(json.dumps(records), encoding='utf-8')
    temporary.replace(output)
    return records


def papers(args):
    if args.pilot_manifest:
        records = json.loads(Path(args.pilot_manifest).read_text())
        for record in records:
            submitted = dt.datetime.fromisoformat(record['submitted'].replace('Z', '+00:00')).date()
            if args.start <= submitted <= args.end:
                yield record
        return
    import arxiv
    client = arxiv.Client(page_size=100, delay_seconds=3.5, num_retries=3)
    cache = args.root / 'metadata'
    cache.mkdir(exist_ok=True)
    seen = set()
    start = args.start
    # Preserve completed weekly caches; subdivide new windows adaptively.
    while start <= args.end:
        end = min(args.end, start + dt.timedelta(days=6))
        output = cache / f'{start:%Y%m%d}-{end:%Y%m%d}.json'
        if output.exists():
            records = json.loads(output.read_text())
            print(f'Metadata cached: {start} to {end} ({len(records)} papers)', flush=True)
        else:
            print(f'Fetching metadata: {start} to {end}', flush=True)
            records = fetch_metadata_window(
                client, cache / 'windows',
                dt.datetime.combine(start, dt.time(0, 0), tzinfo=dt.timezone.utc),
                dt.datetime.combine(end, dt.time(23, 59), tzinfo=dt.timezone.utc),
            )
            temporary = output.with_suffix('.tmp')
            ensure_free_space(cache)
            temporary.write_text(json.dumps(records), encoding='utf-8')
            temporary.replace(output)
            print(f'  cached {len(records)} papers', flush=True)
        for record in records:
            if record['versioned_id'] in seen:
                continue
            seen.add(record['versioned_id'])
            yield record
            if args.max_papers is not None and len(seen) >= args.max_papers:
                return
        start = end + dt.timedelta(days=1)


def reached(count, limit):
    return limit is not None and count >= limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pilot-manifest', type=Path)
    parser.add_argument('--target', type=int, default=1000)
    parser.add_argument('--max-papers', type=int, default=2000)
    parser.add_argument('--max-per-paper', type=int, default=8)
    parser.add_argument('--all', action='store_true',
                        help='Remove paper, total-image, and per-paper caps; cannot use a pilot manifest')
    parser.add_argument('--discard-downloaded-sources', action='store_true',
                        help='Delete source archives after processing, preserving their hashes and reports')
    parser.add_argument('--max-image-gib', type=float,
                        help='Pause before saved PNG files exceed this total size in GiB')
    parser.add_argument('--start', type=dt.date.fromisoformat, default=dt.date(2026, 7, 1))
    parser.add_argument('--end', type=dt.date.fromisoformat, default=dt.date(2026, 11, 28))
    args = parser.parse_args()
    if args.start > args.end or min(args.target, args.max_papers, args.max_per_paper) <= 0:
        parser.error('Invalid date range or count')
    if args.max_image_gib is not None and not 0 < args.max_image_gib < float('inf'):
        parser.error('--max-image-gib must be a finite positive number')
    if args.all:
        if args.pilot_manifest:
            parser.error('--all cannot be combined with --pilot-manifest')
        args.target = args.max_papers = args.max_per_paper = None
    root = args.root
    for directory in ['sources', 'images', 'reports']:
        (root / directory).mkdir(parents=True, exist_ok=True)
    ensure_free_space(root)
    image_bytes = sum(path.stat().st_size for path in (root / 'images').glob('*.png'))
    image_budget = None if args.max_image_gib is None else int(args.max_image_gib * 1024**3)
    print(f'Saved PNG storage: {image_bytes / 1024**3:.2f} GiB; '
          f'budget: {args.max_image_gib if args.max_image_gib is not None else "uncapped"} GiB', flush=True)
    database = sqlite3.connect(root / 'collection.sqlite3')
    database.execute('CREATE TABLE IF NOT EXISTS papers (id TEXT PRIMARY KEY, status TEXT, report TEXT)')
    database.execute('CREATE TABLE IF NOT EXISTS images (hash TEXT PRIMARY KEY, paper TEXT, asset TEXT, record TEXT, UNIQUE(paper, asset))')
    count = database.execute('SELECT COUNT(*) FROM images').fetchone()[0]
    target_label = args.target if args.target is not None else 'uncapped'
    print(f'Existing candidates: {count}; target: {target_label}', flush=True)
    try:
        if reached(count, args.target):
            return
        # Finish API metadata traffic before source download traffic begins.
        candidates = list(papers(args))[:args.max_papers]
        downloader = Downloader()
        print(f'Candidate papers: {len(candidates)}', flush=True)
        for paper in candidates:
            if reached(count, args.target):
                break
            paper_id = paper['versioned_id']
            if not re.fullmatch(r'\d{4}\.\d{4,5}v1', paper_id):
                raise ValueError('Unexpected paper ID; only modern v1 IDs are supported')
            previous = database.execute('SELECT status, report FROM papers WHERE id=?', (paper_id,)).fetchone()
            if previous and previous[0] == 'complete':
                old_report = json.loads(previous[1])
                # Legacy pilot runs may have stopped at eight images per paper.
                old_limit = old_report.get('collection_max_per_paper', 8)
                if (old_report.get('status') == 'excluded_tikz_indicators'
                        or old_limit is None
                        or (args.max_per_paper is not None and old_limit >= args.max_per_paper)):
                    continue
            print(f'[{count}/{target_label}] {paper_id}: {paper["title"]}', flush=True)
            try:
                ensure_free_space(root)
                source = root / 'sources' / f'{paper_id}.source'
                downloader.fetch(paper['source_url'], source)
                report, assets = inspect_source(source)
                source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
                report['versioned_id'] = paper_id
                report['asset_errors'] = []
                report['collection_max_per_paper'] = args.max_per_paper
                paper_count = database.execute('SELECT COUNT(*) FROM images WHERE paper=?', (paper_id,)).fetchone()[0]
                for metadata, data in assets:
                    if reached(count, args.target) or reached(paper_count, args.max_per_paper):
                        break
                    existing = database.execute('SELECT 1 FROM images WHERE paper=? AND asset=?', (paper_id, metadata['source_asset'])).fetchone()
                    if existing:
                        continue
                    try:
                        image = render(data, Path(metadata['source_asset']).suffix)
                        digest = hashlib.sha256(f'{image.width}x{image.height}:RGB:'.encode() + image.tobytes()).hexdigest()
                        if database.execute('SELECT 1 FROM images WHERE hash=?', (digest,)).fetchone():
                            continue
                        relative = f'images/{digest}.png'
                        ensure_free_space(root)
                        image_path = root / relative
                        old_bytes = image_path.stat().st_size if image_path.exists() else 0
                        encoded, new_image_bytes = encode_image_with_budget(
                            image, image_bytes, image_budget, old_bytes)
                        image_temporary = image_path.with_suffix('.png.tmp')
                        try:
                            image_temporary.write_bytes(encoded)
                            image_temporary.replace(image_path)
                        except OSError:
                            try:
                                image_temporary.unlink(missing_ok=True)
                            except OSError:
                                pass
                            raise
                        image_bytes = new_image_bytes
                        record = {
                            **paper, **metadata, 'image_file': relative,
                            'width': image.width, 'height': image.height,
                            'pixel_sha256': digest,
                            'source_archive_sha256': source_hash,
                            'license_url': None,
                            'tikz_status': 'no_indicators_found_in_scanned_source',
                            'review_status': 'pending',
                            'storage_status': 'local',
                        }
                        database.execute('INSERT INTO images VALUES (?, ?, ?, ?)',
                                         (digest, paper_id, metadata['source_asset'], json.dumps(record)))
                        database.commit()
                        count += 1
                        paper_count += 1
                        print(f'  saved {metadata["source_asset"]}: {image.width}x{image.height} ({count})', flush=True)
                    except Exception as error:
                        if fatal_storage_error(error):
                            raise
                        report['asset_errors'].append({'asset': metadata['source_asset'], 'error': str(error)})
                # Keep a target-truncated paper resumable if the target is later increased.
                state = 'partial' if reached(count, args.target) else 'complete'
                (root / 'reports' / f'{paper_id}.json').write_text(json.dumps(report, indent=2))
                database.execute('INSERT OR REPLACE INTO papers VALUES (?, ?, ?)', (paper_id, state, json.dumps(report)))
                database.commit()
                print(f'  {report["status"]}; {len(assets)} referenced assets', flush=True)
                if args.discard_downloaded_sources and state == 'complete':
                    source.unlink(missing_ok=True)
            except Exception as error:
                if fatal_storage_error(error):
                    raise
                # Failed/unsupported sources are unknown, never classified as TikZ-free.
                report = {'status': 'unknown', 'error': str(error)}
                database.execute('INSERT OR REPLACE INTO papers VALUES (?, ?, ?)', (paper_id, 'unknown', json.dumps(report)))
                database.commit()
                print(f'  UNKNOWN: {error}', flush=True)
    finally:
        active_error = sys.exc_info()[0] is not None
        try:
            if database.in_transaction:
                database.rollback()
            export_manifest(database, root)
            count = database.execute('SELECT COUNT(*) FROM images').fetchone()[0]
            print(f'\nSaved {count} unique candidate assets (not visually approved figures).', flush=True)
            print(f'Manifest: {root / "images.jsonl"}', flush=True)
            if args.target is not None and count < args.target:
                print('Target not reached. More papers or relaxed screening may be needed.', flush=True)
        except (OSError, sqlite3.Error) as error:
            print(f'Manifest export failed: {error}. Committed SQLite checkpoints are retained.', file=sys.stderr)
            if not active_error:
                raise
        finally:
            database.close()


if __name__ == '__main__':
    main()
