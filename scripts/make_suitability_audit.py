#!/usr/bin/env python3
"""Make a small, blinded suitability audit from previously unlabeled papers.

Copies viewing thumbnails only. No raw image changes, model inference or labels.
"""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
import random

from screen_scientific_figures import load_image, sha256

STRATA = ('kept_single_plots','kept_diagrams_or_panels','excluded','needs_review')


def select(records, labels, seed=73):
    known_ids={r['image_id'] for r in labels}
    by_id={r['image_id']:r for r in records}
    if len(by_id)!=len(records) or len(known_ids)!=len(labels):
        raise ValueError('Duplicate IDs in records or manual labels')
    if not known_ids.issubset(by_id):
        raise ValueError('Audit source must contain all calibration images')
    known_papers={by_id[x]['paper_id'] for x in known_ids}
    buckets={name:[] for name in STRATA}
    for row in sorted(records,key=lambda r:r['image_id']):
        if (row['image_id'] in known_ids or row['paper_id'] in known_papers or
                row.get('decision_source')!='model_proposal' or row.get('manual_label')):
            continue
        if row['decision']=='keep_candidate':
            assessment=row.get('assessment') or {}
            name='kept_single_plots' if assessment.get('category')=='plot' and assessment.get('panel_layout')=='single' else 'kept_diagrams_or_panels'
        elif row['decision']=='exclude_candidate':name='excluded'
        elif row['decision']=='needs_review':name='needs_review'
        else:raise ValueError('Unexpected proposal decision')
        buckets[name].append(row)
    rng=random.Random(seed)
    selected=[];used_papers=set()
    quotas=dict(zip(STRATA,(10,10,5,5)))
    for name in STRATA:
        group=buckets[name][:];rng.shuffle(group)
        count=0
        for row in group:
            if row['paper_id'] in used_papers:continue
            selected.append(dict(row,audit_stratum=name))
            used_papers.add(row['paper_id']);count+=1
            if count==quotas[name]:break
    rng.shuffle(selected)
    return selected,{name:len(group) for name,group in buckets.items()}


def build(raw,screening,calibration_labels,output,seed=73):
    raw,screening,calibration_labels,output=map(lambda p:Path(p).resolve(),(raw,screening,calibration_labels,output))
    if output.is_relative_to(raw) or output.is_relative_to(screening.parent):
        raise ValueError('Keep audit outside raw data and source results')
    payload=screening.read_bytes();label_bytes=calibration_labels.read_bytes()
    records=[json.loads(line) for line in payload.splitlines() if line.strip()]
    labels=[json.loads(line) for line in label_bytes.splitlines() if line.strip()]
    chosen,available=select(records,labels,seed)
    if not chosen:raise ValueError('No fresh audit examples available')
    with (raw/'images/metadata.jsonl').open() as stream:
        wanted={r['image_id'] for r in chosen};metadata={}
        for line in stream:
            if not line.strip():continue
            row=json.loads(line)
            if row['image_id'] in wanted:
                if row['image_id'] in metadata:raise ValueError('Duplicate source metadata ID')
                metadata[row['image_id']]=row
    if set(metadata)!=wanted:raise ValueError('Some audit images are missing from metadata')
    for row in chosen:
        if row['file_name']!=metadata[row['image_id']]['file_name']:
            raise ValueError('Screening and raw metadata paths differ')
    output.mkdir(parents=True,exist_ok=False)
    (output/'images').mkdir()
    cards=[];manifest=[]
    for number,row in enumerate(chosen,1):
        image=load_image(raw,metadata[row['image_id']])
        image.thumbnail((1600,1400))
        name=f'images/{number:02d}.jpg';image.save(output/name,quality=92)
        manifest.append(dict(row,audit_number=number,audit_image=name))
        cards.append(f'<section><h2>Audit image {number}</h2><p>{html.escape(row["paper_id"])}</p>'
                     f'<a href="{name}"><img src="{name}"></a></section>')
    page='''<!doctype html><meta charset="utf-8"><title>Independent suitability audit</title>
<style>body{font-family:system-ui;max-width:1200px;margin:24px auto;color:#182028;background:#f8fafc}
section{padding:20px;margin:24px 0;background:white;border:1px solid #ccd3dc;border-radius:8px}
img{max-width:100%;height:auto;max-height:1100px}</style>
<h1>Independent suitability audit</h1><p>These images and papers were absent from the supplied manual calibration labels.
Model decisions are hidden here to avoid influencing your review. Use keep, exclude, or unsure.
Keep scientific plots, diagrams, schematics, graphs and mathematical surfaces. Flag genuine photographic
content, detailed UI/map backgrounds, blank assets and other unsuitable content. Complexity or multiple panels
alone is not a reason to exclude. Click to enlarge; uncertain details need inspection of the original.
No images have been excluded by this audit.</p>'''
    (output/'gallery.html').write_text(page+''.join(cards),encoding='utf-8')
    (output/'audit_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest),encoding='utf-8')
    summary={'audit_images':len(chosen),'distinct_papers':len({r['paper_id'] for r in chosen}),
             'selected_strata':dict(Counter(r['audit_stratum'] for r in chosen)),
             'available_strata':available,'seed':seed,'screening_sha256':sha256(payload),
             'calibration_labels_sha256':sha256(label_bytes),'raw_images_modified':0,
             'labels_created':0,'note':'Stratified image/paper audit, not a random prevalence estimate or proof of duplicate-independent sampling.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2));print('Gallery:',output/'gallery.html')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','screening','calibration-labels','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed',type=int,default=73)
    build(**vars(parser.parse_args()))
