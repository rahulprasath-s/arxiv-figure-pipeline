#!/usr/bin/env python3
"""Compile unchanged baseline or vLLM reconstructions and build a review gallery.

Uses cached TeX packages by default. Source generations and previews are read-only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import json
from pathlib import Path
import shutil

from compile_editikz_pilot import compile_one, sha256


def load_records(generated, expected):
    payload = (generated / 'results.jsonl').read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if len(rows) != expected or len({r['image_id'] for r in rows}) != expected:
        raise ValueError('Unexpected results count or repeated IDs')
    if len({r['pilot_number'] for r in rows}) != expected:
        raise ValueError('Repeated pilot numbers')
    for row in rows:
        name = row['tex_file']
        if Path(name).name != name or sha256((generated/name).read_bytes()) != row['tex_sha256']:
            raise ValueError('Unsafe source path or generated code hash mismatch')
    return sorted(rows, key=lambda row: row['pilot_number']), sha256(payload)


def run(args):
    generated, output, originals = (p.resolve() for p in (args.generated, args.output, args.originals))
    if args.workers < 1 or args.expected_count < 1:
        raise ValueError('Positive workers and expected-count required')
    if output.is_relative_to(generated) or output.is_relative_to(originals):
        raise ValueError('Keep compilation output outside source generations and previews')
    rows, results_hash = load_records(generated, args.expected_count)
    for row in rows:
        if not (originals/f'{row["pilot_number"]:03d}-original.jpg').is_file():
            raise ValueError('Missing source preview')
    tectonic = shutil.which('tectonic')
    if not tectonic or not shutil.which('pdftoppm') or not shutil.which('pdfinfo'):
        raise RuntimeError('Tectonic and Poppler must be on PATH')
    config = {'generated': str(generated), 'results_sha256': results_hash,
              'expected_count': args.expected_count, 'code_repairs_applied': 0,
              'cached_only': not args.allow_package_downloads}
    if output.exists():
        if json.loads((output/'run_config.json').read_text()) != config:
            raise ValueError('Existing compilation configuration differs')
    else:
        output.mkdir(parents=True)
        (output/'run_config.json').write_text(json.dumps(config,indent=2))
    (output/'previews').mkdir(exist_ok=True)
    results = {}; pending = []
    for row in rows:
        saved = output/'pdf'/f'{row["pilot_number"]:02d}'/'compile_result.json'
        if saved.exists():
            record = json.loads(saved.read_text())
            if record['image_id'] != row['image_id'] or record['source_sha256'] != row['tex_sha256']:
                raise ValueError('Existing compile record identity differs')
            if not args.retry_failed or record['status'] == 'compiled':
                results[row['pilot_number']] = record
                continue
        pending.append(row)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(lambda row: compile_one(row,generated,output,tectonic,not args.allow_package_downloads),pending):
            results[record['pilot_number']] = record
    ordered = [results[r['pilot_number']] for r in rows]
    (output/'compilation_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in ordered))
    summary = {'images': len(rows), 'compiled': sum(r['status']=='compiled' for r in ordered),
               'rendered': sum('preview_file' in r for r in ordered),
               'truncated': sum(r['token_limit_reached'] for r in ordered),
               'failed': sum(r['status']!='compiled' for r in ordered),
               'code_repairs_applied': 0, 'visual_review_status': 'pending',
               'note': 'Successful compilation does not establish scientific or visual correctness.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    cards = []
    for row, record in zip(rows,ordered):
        n = row['pilot_number']
        name = f'{n:03d}-original.jpg'
        shutil.copyfile(originals/name,output/'previews'/name)
        left = f'<figure><figcaption>Original</figcaption><img src="previews/{name}"></figure>'
        if record.get('preview_file'):
            right = f'<figure><figcaption>Reconstruction</figcaption><img src="{html.escape(record["preview_file"],quote=True)}"></figure>'
        else:
            right = '<pre>'+html.escape('\n'.join(record['compiler_errors']) or record['status'])+'</pre>'
        cards.append(f'<section><h2>{n:03d}: {html.escape(row.get("figure_type","scientific figure"))}</h2>'
                     f'<p>{record["status"]}; truncated: {record["token_limit_reached"]} | '
                     f'<a href="pdf/{n:02d}/figure.tex">Unchanged code</a> | '
                     f'<a href="pdf/{n:02d}/compiler-output.log">Compile log</a></p><div>{left}{right}</div></section>')
    page='''<!doctype html><meta charset="utf-8"><title>Reconstruction quality review</title>
<style>body{font-family:system-ui;margin:24px}section{border:1px solid #ccc;padding:16px;margin:20px 0}
section>div{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{max-width:100%;height:auto}figure{margin:0}
pre{white-space:pre-wrap}@media(max-width:800px){section>div{grid-template-columns:1fr}}</style>
<h1>Unchanged reconstruction review</h1><p>Compilation is a syntax check, not scientific-content validation.
Compare labels, numbers, curves, geometry and panel layout. No automatic repairs or acceptance.</p>'''
    (output/'gallery.html').write_text(page+''.join(cards),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('Gallery:',output/'gallery.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('generated','output','originals'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--expected-count',type=int,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--allow-package-downloads',action='store_true')
    parser.add_argument('--retry-failed',action='store_true')
    run(parser.parse_args())
