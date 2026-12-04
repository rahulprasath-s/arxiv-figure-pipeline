#!/usr/bin/env python3
"""Compile unchanged EdiTikZ outputs and build an offline comparison gallery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

from PIL import Image


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def compile_one(row, generated, output, tectonic, cached_only=False):
    number = row['pilot_number']
    folder = output / 'pdf' / f'{number:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    data = (generated / row['tex_file']).read_bytes()
    if sha256(data) != row['tex_sha256']:
        raise ValueError(f'Generated code hash mismatch: {number}')
    source = folder / 'figure.tex'
    source.write_bytes(data)
    command = [tectonic, '--untrusted', '--keep-logs', '--outdir', str(folder)]
    if cached_only:
        command.append('--only-cached')
    command.append(str(source))
    result = {'pilot_number': number, 'image_id': row['image_id'],
              'token_limit_reached': row['token_limit_reached'],
              'source_sha256': sha256(data), 'source_modified': False,
              'compiler_command': command, 'status': 'not_run'}
    started = time.monotonic()
    # Prevent a previous output from being mistaken for a successful new compile.
    pdf = folder / 'figure.pdf'
    if pdf.exists():
        pdf.unlink()
    try:
        process = subprocess.run(command, cwd=folder, capture_output=True, timeout=180)
        log = process.stdout.decode(errors='replace') + '\n' + process.stderr.decode(errors='replace')
        result['exit_code'] = process.returncode
        result['status'] = 'compiled' if process.returncode == 0 and pdf.exists() else 'compilation_failed'
    except subprocess.TimeoutExpired as error:
        log = (error.stdout or b'').decode(errors='replace') + '\n' + (error.stderr or b'').decode(errors='replace')
        result['status'] = 'timeout'
    (folder / 'compiler-output.log').write_text(log)
    result['compile_seconds'] = round(time.monotonic() - started, 3)
    result['compiler_errors'] = [line.strip() for line in log.splitlines() if 'error:' in line.lower()][:5]
    if result['status'] == 'compiled':
        result['pdf_file'] = f'pdf/{number:02d}/figure.pdf'
        info = subprocess.run(['pdfinfo', str(pdf)], capture_output=True, text=True, timeout=20)
        match = re.search(r'^Pages:\s+(\d+)', info.stdout, re.MULTILINE)
        result['pdf_pages'] = int(match.group(1)) if match else None
        preview = output / 'previews' / f'{number:02d}-reconstructed'
        rendered = subprocess.run(['pdftoppm', '-f', '1', '-l', '1', '-singlefile',
                                   '-scale-to', '1600', '-png', str(pdf), str(preview)],
                                  capture_output=True, text=True, timeout=60)
        result['render_exit_code'] = rendered.returncode
        if rendered.returncode == 0 and preview.with_suffix('.png').is_file():
            result['preview_file'] = f'previews/{number:02d}-reconstructed.png'
        else:
            result['render_error'] = rendered.stderr[-2000:]
    (folder / 'compile_result.json').write_text(json.dumps(result, indent=2))
    print(f'Pilot {number:02d}: {result["status"]}; {result["compile_seconds"]:.1f}s', flush=True)
    return result


def build_gallery(pilot, generated, output, results):
    root = pilot.parent.parent
    sample_root = root / 'arxiv-curation/review-sample'
    sample_rows = [json.loads(line) for line in (sample_root / 'images.jsonl').read_text().splitlines()]
    pilot_rows = [json.loads(line) for line in (pilot / 'pilot_manifest.jsonl').read_text().splitlines()]
    cards = []
    for row, result in zip(sorted(pilot_rows, key=lambda x: x['pilot_number']), results):
        n = row['pilot_number']
        assert n == result['pilot_number'] and row['image_id'] == result['image_id']
        sample = sample_rows[row['original_review_number']-1]
        with Image.open(sample_root / sample['image_file']) as im:
            image = im.convert('RGB')
            assert sha256(f'{image.width}x{image.height}:RGB:'.encode()+image.tobytes()) == row['image_id']
            model_input = image.resize((448,448), Image.Resampling.BICUBIC)
            model_input.save(output / 'previews' / f'{n:02d}-model-input.png')
            image.thumbnail((1200, 1000))
            image.save(output / 'previews' / f'{n:02d}-original.png')
        figures = [f'<figure><figcaption>Original figure</figcaption><a href="previews/{n:02d}-original.png"><img src="previews/{n:02d}-original.png"></a></figure>',
                   f'<figure><figcaption>448 x 448 model input</figcaption><a href="previews/{n:02d}-model-input.png"><img src="previews/{n:02d}-model-input.png"></a></figure>']
        if 'preview_file' in result:
            preview = html.escape(result['preview_file'], quote=True)
            figures.append(f'<figure><figcaption>Generated reconstruction</figcaption><a href="{preview}"><img src="{preview}"></a></figure>')
        else:
            error = html.escape('\n'.join(result['compiler_errors']) or result['status'])
            figures.append(f'<figure><figcaption>No rendered reconstruction</figcaption><pre>{error}</pre></figure>')
        truncated = ' | TOKEN LIMIT REACHED' if result['token_limit_reached'] else ''
        pdf_link = f' | <a href="{result["pdf_file"]}">PDF</a>' if 'pdf_file' in result else ''
        pages = f' | {result["pdf_pages"]} PDF pages; showing first' if result.get('pdf_pages', 1) != 1 else ''
        cards.append(f'<section><h2>{n:02d}. {html.escape(row["figure_type"])}</h2><p>{result["status"]}{truncated}{pages} | '
                     f'<a href="pdf/{n:02d}/figure.tex">Unchanged generated code</a> | '
                     f'<a href="pdf/{n:02d}/compiler-output.log">Compile log</a>{pdf_link}</p>'
                     '<div class="comparison">'+''.join(figures)+'</div></section>')
    page = '''<!doctype html><meta charset="utf-8"><title>EdiTikZ pilot comparison</title>
<style>body{font-family:system-ui;margin:24px;color:#182028;background:#f8fafc}
section{padding:18px;margin:20px 0;background:white;border:1px solid #ccd3dc;border-radius:8px}
.comparison{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
figure{margin:0}figcaption{font-weight:600;margin-bottom:12px}img{width:100%;height:auto}
pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#a21c24}a{color:#175fb0}
@media(max-width:850px){.comparison{grid-template-columns:1fr}}</style>
<h1>MODEL_LABEL reconstruction pilot</h1><p>20 user-selected figures. Generated code is unchanged.
Compare scientific content, labels, curves, geometry and layout. Compilation does not prove visual correctness.
The middle column shows the square-resized image actually supplied to the model. Click previews to enlarge.
Failed or truncated outputs remain part of the baseline; no repairs have been applied.</p>'''
    model_label = {'editikz-4b': 'EdiTikZ-4B', 'editikz-9b': 'EdiTikZ-9B'}[generated.name]
    (output / 'gallery.html').write_text(page.replace('MODEL_LABEL', model_label)+''.join(cards), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--model', choices=('editikz-4b', 'editikz-9b'), default='editikz-4b')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--cached-only', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError('Workers must be positive')
    pilot = args.pilot.resolve()
    generated = pilot / args.model
    output = pilot / ('output' if args.model == 'editikz-4b' else 'output-9b')
    (output / 'previews').mkdir(parents=True, exist_ok=True)
    records = sorted([json.loads(line) for line in (generated / 'results.jsonl').read_text().splitlines()], key=lambda r:r['pilot_number'])
    assert len(records) == 20 and len({r['image_id'] for r in records}) == 20
    tectonic = shutil.which('tectonic')
    if not tectonic or not shutil.which('pdftoppm') or not shutil.which('pdfinfo'):
        raise RuntimeError('Need tectonic, pdftoppm and pdfinfo on PATH')
    # Reuse completed records so a package-download retry does not rerun successes.
    results = {}
    pending = []
    for row in records:
        saved = output/'pdf'/f'{row["pilot_number"]:02d}'/'compile_result.json'
        if args.retry_failed and saved.exists():
            result = json.loads(saved.read_text())
            preview = output / result.get('preview_file', 'missing-preview')
            if result['status'] == 'compiled' and preview.is_file() and result['source_sha256'] == row['tex_sha256']:
                results[row['pilot_number']] = result
                continue
        pending.append(row)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(lambda row: compile_one(row, generated, output, tectonic, args.cached_only), pending):
            results[result['pilot_number']] = result
    results = [results[r['pilot_number']] for r in records]
    (output/'compilation_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
    summary = {'pilot_images':len(results), 'compiled':sum(r['status']=='compiled' for r in results),
               'rendered':sum('preview_file' in r for r in results),
               'failed':sum(r['status']!='compiled' for r in results),
               'token_limit_reached':[r['pilot_number'] for r in results if r['token_limit_reached']],
               'failed_pilots':[r['pilot_number'] for r in results if r['status']!='compiled'],
               'code_repairs_applied':0, 'visual_review_status':'pending'}
    (output/'compilation_summary.json').write_text(json.dumps(summary,indent=2))
    build_gallery(pilot, generated, output, results)
    print(json.dumps(summary,indent=2))
    print('Gallery:',output/'gallery.html')


if __name__ == '__main__':
    main()
