#!/usr/bin/env python3
"""Apply reviewed crop recipes to originals, saving separate derived PNGs.

No image rescaling or raw edits. Each derivative gets its own pixel hash and
parent/crop provenance. Captions and generated code must be produced for the crop.
"""
import argparse
import json
import math
from pathlib import Path
import re

from screen_scientific_figures import load_image, image_path, sha256


def crop_box(size, normalized):
    if (not isinstance(normalized,list) or len(normalized)!=4 or
            any(type(v) not in (int,float) or not math.isfinite(v) for v in normalized)):
        raise ValueError('Expected four finite normalized coordinates')
    left,top,right,bottom=normalized
    if not (0<=left<right<=1 and 0<=top<bottom<=1):
        raise ValueError('Crop must be inside the source image')
    w,h=size
    box=(math.floor(left*w),math.floor(top*h),math.floor(right*w),math.floor(bottom*h))
    if box[2]<=box[0] or box[3]<=box[1]:
        raise ValueError('Crop is empty at source resolution')
    return box


def build(raw,recipes,output):
    raw,recipes,output=map(lambda p:Path(p).resolve(),(raw,recipes,output))
    if output.is_relative_to(raw):
        raise ValueError('Derived images must be saved outside raw data')
    payload=recipes.read_bytes()
    instructions=[json.loads(line) for line in payload.splitlines() if line.strip()]
    if not instructions or len({r['recipe_id'] for r in instructions})!=len(instructions):
        raise ValueError('Expected nonempty recipes with unique IDs')
    wanted=set()
    for row in instructions:
        if (row.get('decision')!='keep_charts_only' or
                row.get('parent_training_disposition')!='replace_with_crop' or
                not re.fullmatch(r'[0-9a-f]{64}',row['parent_image_id'])):
            raise ValueError('Expected reviewed chart-only crop instructions')
        crop_box((1600,700),row['normalized_box'])
        wanted.add(row['parent_image_id'])
    metadata={}
    with (raw/'images/metadata.jsonl').open() as stream:
        for line in stream:
            if not line.strip():continue
            row=json.loads(line)
            if row['image_id'] in wanted:
                if row['image_id'] in metadata:raise ValueError('Duplicate metadata ID')
                metadata[row['image_id']]=row
    if set(metadata)!=wanted:raise ValueError('Some recipe source images are missing from metadata')
    for row in instructions:
        if row['source_file_name']!=metadata[row['parent_image_id']]['file_name']:
            raise ValueError('Recipe source path does not match metadata')
    output.mkdir(parents=True,exist_ok=False)
    (output/'images').mkdir()
    records=[];dispositions=[]
    for instruction in instructions:
        parent=metadata[instruction['parent_image_id']]
        path=image_path(raw,parent)
        before=path.stat()
        image=load_image(raw,parent)
        reference=instruction['reference_preview_size']
        if (not isinstance(reference,list) or len(reference)!=2 or
                any(type(v) is not int or v<1 for v in reference)):
            raise ValueError('Invalid reference preview dimensions')
        if abs(image.width/image.height-reference[0]/reference[1])/(image.width/image.height)>0.005:
            raise ValueError('Reference preview and original have inconsistent aspect ratios')
        box=crop_box(image.size,instruction['normalized_box'])
        cropped=image.crop(box)
        identity=sha256(f'{cropped.width}x{cropped.height}:RGB:'.encode()+cropped.tobytes())
        relative=f'{identity[:2]}/{identity}.png'
        destination=output/'images'/relative
        destination.parent.mkdir(exist_ok=True)
        cropped.save(destination)
        after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise ValueError('Source file changed during crop; discard derived output')
        record={'image_id':identity,'file_name':relative,'width':cropped.width,'height':cropped.height,
                'paper_id':parent['paper_id'],'paper_title':parent.get('paper_title'),
                'parent_image_id':parent['image_id'],'source_image_file':parent['file_name'],
                'crop_box_pixels':box,'normalized_crop_box':instruction['normalized_box'],
                'recipe_id':instruction['recipe_id'],'recipes_sha256':sha256(payload),
                'source_metadata':parent,'caption':None,'caption_status':'needs_crop_specific_description',
                'tikz_code':None,'reconstruction_status':'pending',
                'review_status':'user_selected_chart_crop','raw_source_modified':False}
        records.append(record)
        dispositions.append({'parent_image_id':parent['image_id'],
                             'parent_training_disposition':'replace_with_crop',
                             'derived_image_id':identity,'recipe_id':instruction['recipe_id']})
    (output/'images/metadata.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
    (output/'parent_training_dispositions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in dispositions),encoding='utf-8')
    summary={'derived_images':len(records),'source_images':len(wanted),'raw_images_modified':0,
             'recipes_sha256':sha256(payload),'resizing_applied':False,
             'note':'Use the derived image instead of its mixed-content parent for reconstruction. '
                    'Create a new description for the crop; do not inherit the full-figure description.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2));print('Derived images:',output/'images')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','recipes','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    build(**vars(parser.parse_args()))
