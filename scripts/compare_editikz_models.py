#!/usr/bin/env python3
"""Compare unchanged 4B and 9B pilot outputs with verified matching inputs."""
import argparse
import hashlib
import html
import json
from pathlib import Path


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build(pilot):
    pilot = Path(pilot).resolve()
    configs = {name: json.loads((pilot/name/'run_config.json').read_text())
               for name in ('editikz-4b', 'editikz-9b')}
    compare_keys = ('manifest_sha256', 'prompt', 'image_size', 'image_resize',
                    'generation', 'base_seed', 'dtype', 'attention', 'packages')
    checks = {key: configs['editikz-4b'][key] == configs['editikz-9b'][key] for key in compare_keys}
    if not all(checks.values()):
        raise ValueError(f'Run settings differ: {checks}')
    manifest = sorted(load_jsonl(pilot/'pilot_manifest.jsonl'), key=lambda r:r['pilot_number'])
    if len(manifest) != 20 or len({r['image_id'] for r in manifest}) != 20:
        raise ValueError('Expected 20 unique selected images')
    directory = pilot/'comparison-4b-9b'
    directory.mkdir(exist_ok=True)
    models = {}
    for model, folder in [('editikz-4b', 'output'), ('editikz-9b', 'output-9b')]:
        generation = {r['pilot_number']:r for r in load_jsonl(pilot/model/'results.jsonl')}
        compilation = {r['pilot_number']:r for r in load_jsonl(pilot/folder/'compilation_results.jsonl')}
        if len(generation) != 20 or len(compilation) != 20:
            raise ValueError('Expected 20 generation and compilation records per model')
        for row in manifest:
            n = row['pilot_number']
            for record in (generation[n], compilation[n]):
                if record['image_id'] != row['image_id']:
                    raise ValueError('Model results do not match selected images')
            data = (pilot/model/generation[n]['tex_file']).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != generation[n]['tex_sha256'] or digest != compilation[n]['source_sha256']:
                raise ValueError('Generated and compiled source hashes differ')
            if not (pilot/folder/'pdf'/f'{n:02d}'/'compiler-output.log').is_file():
                raise FileNotFoundError('Missing compilation log')
            if 'preview_file' in compilation[n] and not (pilot/folder/compilation[n]['preview_file']).is_file():
                raise FileNotFoundError('Missing rendered preview')
        models[model] = dict(generation=generation, compilation=compilation, folder=folder)
    summary = {'input_images':20, 'matched_run_settings':checks, 'models':{},
               'repairs_applied':0, 'visual_quality_winner':'not_assigned',
               'note':'One sampled generation per figure, 20 selected figures. '
                      'Compilation is not scientific or visual correctness.'}
    for name, model in models.items():
        compilation = list(model['compilation'].values())
        generation = list(model['generation'].values())
        summary['models'][name] = {
            'model_revision':configs[name]['model_revision'],
            'compiled':sum(r['status']=='compiled' for r in compilation),
            'rendered':sum('preview_file' in r for r in compilation),
            'compilation_failed':[r['pilot_number'] for r in compilation if r['status']!='compiled'],
            'token_limit_reached':[r['pilot_number'] for r in generation if r['token_limit_reached']],
            'generation_seconds':round(sum(r['generation_seconds'] for r in generation),3)}
    summary['both_compiled'] = [r['pilot_number'] for r in manifest if all(
        m['compilation'][r['pilot_number']]['status']=='compiled' for m in models.values())]
    summary['only_4b_compiled'] = [r['pilot_number'] for r in manifest if
        models['editikz-4b']['compilation'][r['pilot_number']]['status']=='compiled' and
        models['editikz-9b']['compilation'][r['pilot_number']]['status']!='compiled']
    summary['only_9b_compiled'] = [r['pilot_number'] for r in manifest if
        models['editikz-9b']['compilation'][r['pilot_number']]['status']=='compiled' and
        models['editikz-4b']['compilation'][r['pilot_number']]['status']!='compiled']
    cards = []
    for row in manifest:
        n = row['pilot_number']
        original = f'../output/previews/{n:02d}-original.png'
        if not (directory/original).is_file():
            raise FileNotFoundError(original)
        columns = [f'<figure><h3>Original</h3><a href="{original}"><img src="{original}"></a>'
                   f'<p><a href="../output/previews/{n:02d}-model-input.png">448 x 448 input supplied to both models</a></p></figure>']
        for name, model in models.items():
            result = model['compilation'][n]
            generation = model['generation'][n]
            folder = model['folder']
            label = 'EdiTikZ-4B' if name.endswith('4b') else 'EdiTikZ-9B'
            status = html.escape(result['status'])
            budget = '<strong class="warn">Token limit reached</strong>' if generation['token_limit_reached'] else 'Finished below token limit'
            content = f'<h3>{label}</h3><p class="status">{status} | {budget}</p>'
            if 'preview_file' in result:
                image = html.escape(f'../{folder}/{result["preview_file"]}', quote=True)
                content += f'<a href="{image}"><img src="{image}"></a>'
                if result.get('pdf_pages') != 1:
                    content += f'<p class="warn">PDF has {result.get("pdf_pages")} pages; showing first.</p>'
                content += f'<p><a href="../{folder}/{result["pdf_file"]}">Open PDF</a></p>'
            else:
                message = '\n'.join(result['compiler_errors'][:2]) or result['status']
                content += '<div class="failure"><b>No compiled render</b><pre>'+html.escape(message)+'</pre></div>'
            content += f'<p>{generation["generated_tokens"]:,} tokens | {generation["generation_seconds"]:.1f} s</p>'
            content += f'<p><a href="../{folder}/pdf/{n:02d}/figure.tex">Unchanged TikZ</a> · <a href="../{folder}/pdf/{n:02d}/compiler-output.log">Compile log</a></p>'
            columns.append('<figure>'+content+'</figure>')
        cards.append(f'<section id="figure-{n}"><h2>{n:02d}. {html.escape(row["figure_type"])}</h2>'
                     f'<p>{html.escape(row["paper_id"])} | Difficulty estimate: {html.escape(row["difficulty_estimate"])}</p>'
                     '<div class="comparison">'+''.join(columns)+'</div></section>')
    table_rows = ''.join(f'<tr><td>{name}</td><td>{s["compiled"]}/20</td><td>{len(s["token_limit_reached"])}/20</td>'
                         f'<td>{s["generation_seconds"]/60:.1f} min</td></tr>' for name,s in summary['models'].items())
    page = '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>EdiTikZ: original vs 4B vs 9B</title><style>
body{font-family:system-ui;margin:24px;color:#182028;background:#f8fafc}
section{padding:18px;margin:24px 0;background:white;border:1px solid #ccd3dc;border-radius:8px}
.comparison{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px}
figure{margin:0}img{width:100%;height:auto}h3{margin:8px 0}.status{min-height:44px;font-size:14px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}.failure{background:#fff1f1;padding:16px;border:1px solid #e6bcbc}
a{color:#175fb0}.warn{color:#9e3014}table{border-collapse:collapse;background:white}td,th{padding:10px 18px;border:1px solid #ccd3dc;text-align:left}
@media(max-width:850px){.comparison{grid-template-columns:1fr}}</style>
<h1>Original vs EdiTikZ-4B vs EdiTikZ-9B</h1>
<p>Same 20 images, prompt, square image preprocessing, sampling parameters, per-image seeds and 4,096-token budget.
All generated code is unchanged. Failed outputs remain visible; no automatic repairs or visual acceptance decisions have been applied.
Click any preview to enlarge. Compare content, labels, curves, geometry and layout, not just compilation.</p>
<table><tr><th>Model</th><th>Compiled</th><th>Hit token limit</th><th>Generation time (excludes loading)</th></tr>'''
    (directory/'gallery.html').write_text(page+table_rows+'</table>'+''.join(cards),encoding='utf-8')
    (directory/'comparison_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('Gallery:',directory/'gallery.html')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,required=True)
    build(parser.parse_args().pilot)
