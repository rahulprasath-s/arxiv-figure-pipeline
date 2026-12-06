#!/usr/bin/env python3
"""Isolated five-case development retry: overview + review-guided region crops.

Previous descriptions, model and originals are read-only. JSON validity does not
establish factual accuracy. Crops are human/assistant-guided development inputs,
not evidence of an automated panel detector. No TikZ is generated.
"""
import argparse
import fcntl
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import time

import describe_reconstruction_figures as previous
import run_editikz_curated as base


PROMPT = '''Inspect the scientific figure, reporting ONLY directly visible evidence as JSON.
The first image is the full original. If a second image is supplied, it is the
focus crop: report that region in detail, using the full image only for context.
Do not silently change the whole-figure layout based on the crop's aspect ratio.
Canvas dimensions and crop bounds in this prompt are authoritative metadata.

For plots, create separate tables per panel and per legend series. Transcribe
axis labels, units, log/linear scales, ticks, colours, solid/dashed styles and
markers. Include each clearly distinguishable sample with x, y and uncertainty
where readable. Use basis=printed only for numbers literally printed as data
labels; use pixel_estimated for coordinates inferred from axes; otherwise unknown.
Do not manufacture evenly spaced intermediate samples. Preserve negative signs,
orders of magnitude, peaks and decreases. Distinguish legend entries from titles.

For diagrams, enumerate visible nodes with stable local IDs, exact text, shape
and position. List connections as source -> target only if visually traceable;
mark direction and certainty. Never infer connections from domain knowledge.
For a connector crossing the crop boundary, use a boundary node and mark it
uncertain instead of inventing an endpoint. Sankey ribbons have widths and may
have no arrowheads: do not convert them to generic arrow edges.

Transcribe mathematical subscripts, superscripts and factors such as rho. Do not
interpret H, rho, U_F or other symbols as physical quantities unless printed.
List all unreadable or uncertain details explicitly. Do not claim exact recovery
from tiny text. Photographs/3D renderings must be flagged, not replaced by shapes.
Do not generate code, captions from outside the image, or scientific explanations.
For overview requests prioritize layout, labels and cross-region connections;
for focus requests prioritize exact text, numerical tables and local edges.
Keep output concise; leave unsupported fields empty and record uncertainty.
Return the schema exactly. Any node IDs used by edges must be in diagram_nodes.'''


def schema():
    def obj(properties):
        return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}
    def arr(items):return {'type':'array','items':items}
    string={'type':'string'}
    text=obj({'text':string,'role':string,'certainty':{'type':'string','enum':['clear','uncertain']}})
    sample=obj({'x':string,'y':string,'y_error_lower':string,'y_error_upper':string,
                'basis':{'type':'string','enum':['printed','pixel_estimated','unknown']}})
    series=obj({'legend':string,'colour':string,'line_style':string,'marker':string,
                'sample_rows':arr(sample),'trend':string})
    plot=obj({'panel':string,'x_label':string,'y_label':string,
              'x_scale':{'type':'string','enum':['linear','log','unknown']},
              'y_scale':{'type':'string','enum':['linear','log','unknown']},
              'x_ticks':arr(string),'y_ticks':arr(string),'series':arr(series)})
    node=obj({'id':string,'label':string,'shape':string,'position_in_focus':string})
    edge=obj({'source':string,'target':string,'style':string,
              'direction':{'type':'string','enum':['source_to_target','bidirectional','undirected','unknown']},
              'certainty':{'type':'string','enum':['clear','uncertain']}})
    return obj({'scope_summary':string,'layout':string,'text_items':arr(text),
                'plot_tables':arr(plot),'diagram_nodes':arr(node),'connections':arr(edge),
                'has_photograph_or_3d_rendering':{'type':'boolean'},'uncertain_details':arr(string)})


def validate_observation(text):
    value=json.loads(text)
    if not isinstance(value,dict) or set(value)!=set(schema()['properties']):
        raise ValueError('Observation has unexpected top-level fields')
    if not all(isinstance(value[k],list) for k in ('text_items','plot_tables','diagram_nodes','connections','uncertain_details')):
        raise ValueError('Expected list-valued evidence fields')
    ids=[n['id'] for n in value['diagram_nodes']]
    if len(set(ids))!=len(ids) or any(not x for x in ids):
        raise ValueError('Node IDs must be unique and nonempty')
    if any(e['source'] not in ids or e['target'] not in ids for e in value['connections']):
        raise ValueError('Connection refers to an undefined node')
    return value


def load_recipes(path, rows):
    value=json.loads(path.read_text()); by_number={r['pilot_number']:r for r in rows}
    if value.get('status')!='review_guided_development_crops' or len(value.get('cases',[]))!=5:
        raise ValueError('Expected five review-guided development cases')
    seen=set()
    for case in value['cases']:
        n=case['pilot_number']
        if n in seen or n not in by_number or case['image_id']!=by_number[n]['image_id']:
            raise ValueError('Crop recipe identity mismatch or repeated case')
        seen.add(n); names=set()
        if not case['regions']:raise ValueError('Expected at least one focus region')
        for region in case['regions']:
            name=region['name'];box=region['box']
            if not re.fullmatch(r'[a-z0-9_]+',name) or name in names or name=='overview':
                raise ValueError('Unsafe or repeated region name')
            names.add(name)
            if (len(box)!=4 or not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in box)
                    or not 0<=box[0]<box[2]<=1 or not 0<=box[1]<box[3]<=1):
                raise ValueError('Invalid normalized crop box')
    return value


def crop_box(image, normalized):
    x0,y0,x1,y1=normalized
    box=(math.floor(x0*image.width),math.floor(y0*image.height),
         math.ceil(x1*image.width),math.ceil(y1*image.height))
    if box[2]-box[0]<2 or box[3]-box[1]<2:raise ValueError('Crop too small')
    return box


def prompt_for(row, name, box):
    w,h=row['width'],row['height']
    return (PROMPT+f'\nFULL ORIGINAL: {w} x {h} pixels; width/height={w/h:.5f}.\n'
            f'Request: {name}. Focus pixel bounds [left,top,right,bottom]={list(box)}.\n'
            'Pixel bounds refer to the full original. They are crop boundaries, not scientific axis values.')


def saved_record(output, job, config_hash):
    path=output/'records'/(job['key']+'.json')
    if not path.exists():return None
    record=json.loads(path.read_text())
    if (record['image_id']!=job['row']['image_id'] or record['view']!=job['name']
            or record['crop_box_pixels']!=list(job['box']) or record['run_config_sha256']!=config_hash
            or base.sha256(record['raw_response'].encode())!=record['response_sha256']):
        raise ValueError('Checkpoint identity, settings or response hash changed')
    if record['finish_reason']!='length' and record['parse_status']=='valid':
        if validate_observation(record['raw_response'])!=record['observation']:
            raise ValueError('Parsed evidence differs from saved raw response')
    return record


def export(output,jobs,config_hash):
    records=[r for job in jobs if (r:=saved_record(output,job,config_hash)) is not None]
    invalid=sum(r['parse_status']!='valid' for r in records)
    truncated=sum(r['finish_reason']=='length' for r in records)
    summary={'selected_images':5,'expected_views':len(jobs),'saved_views':len(records),
             'remaining_views':len(jobs)-len(records),'invalid_observations':invalid,
             'truncated_observations':truncated,'complete':len(records)==len(jobs),
             'ready_for_factual_review':len(records)==len(jobs) and invalid==0 and truncated==0,
             'status':'structured_observations_not_verified_descriptions',
             'crop_selection':'review_guided_not_automated_panel_detection',
             'previous_descriptions_modified':0,'raw_images_modified':0,
             'tikz_generated':0,'training_pairs_accepted':0}
    base.atomic_text(output/'observations.jsonl',''.join(json.dumps(r)+'\n' for r in records))
    base.atomic_text(output/'summary.json',json.dumps(summary,indent=2))
    return summary


def run(args):
    from transformers import AutoProcessor
    raw,model,source,output=(p.resolve() for p in (args.raw,args.model,args.previous,args.output))
    protected=[raw,model,source,args.manifest.resolve(),args.recipes.resolve()]
    if args.derived:protected.append(args.derived.resolve())
    previous.protect_output(output,protected)
    if args.max_runtime_minutes<=0:raise ValueError('Runtime must be positive')
    rows,manifest_hash=previous.load_cases(args.manifest)
    recipes=load_recipes(args.recipes,rows);by_number={r['pilot_number']:r for r in rows}
    if recipes.get('manifest_sha256')!=manifest_hash:
        raise ValueError('Crop recipes reference a different manifest')
    revision=json.loads((model.parent/'Qwen2.5-VL-7B-Instruct.revision.json').read_text())
    old_config=json.loads((source/'run_config.json').read_text())
    if (revision.get('model_id')!=previous.MODEL_ID or not re.fullmatch(r'[0-9a-f]{40}',str(revision.get('revision','')))
            or old_config['manifest_sha256']!=manifest_hash):
        raise ValueError('Pinned captioner revision or previous manifest mismatch')
    images={};previous_hashes={};jobs=[]
    for case in recipes['cases']:
        row=by_number[case['pilot_number']];old=previous.cached_record(source,row)
        if old is None:raise ValueError('Missing previous description checkpoint')
        previous_hashes[row['image_id']]=base.sha256((source/'records'/(row['image_id']+'.json')).read_bytes())
        image=previous.original_image(raw,row,args.derived);images[row['image_id']]=image
        for name,box in [('overview',(0,0,image.width,image.height))]+[(r['name'],crop_box(image,r['box'])) for r in case['regions']]:
            jobs.append({'row':row,'name':name,'box':box,'key':f'{row["pilot_number"]:03d}-{name}'})
    processor=AutoProcessor.from_pretrained(model,backend='torchvision',local_files_only=True,
                                           trust_remote_code=False,min_pixels=128*28*28,max_pixels=1024*28*28)
    def request(job):
        image=images[job['row']['image_id']]
        views=[image] if job['name']=='overview' else [image,image.crop(job['box'])]
        content=[{'type':'image'} for _ in views]+[{'type':'text','text':prompt_for(job['row'],job['name'],job['box'])}]
        prompt=processor.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        return prompt,views
    # Tokenize every view before inference so invalid crops/context sizes fail early.
    max_input=0
    for job in jobs:
        prompt,views=request(job)
        inputs=processor(text=[prompt],images=views,padding=False,return_tensors='pt')
        count=int(inputs['input_ids'].shape[-1]);max_input=max(max_input,count)
        if count+3072>8192:raise ValueError('Input plus output budget exceeds context')
    print(f'Verified 5 original images and previous descriptions; {len(jobs)} overview/focus requests. Max input tokens: {max_input}',flush=True)
    if args.check_only:
        print('Crop coordinates are review-guided development annotations, not predicted panel boxes.')
        print('Preflight passed. No GPU/weights required; no outputs written or previous versions changed.')
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Use a BF16 GPU allocation')
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    config={'stage':'crop_based_description_retry','model_id':previous.MODEL_ID,'model_revision':revision['revision'],
            'manifest_sha256':manifest_hash,'recipes_sha256':base.sha256(args.recipes.read_bytes()),
            'previous_run_config_sha256':base.sha256((source/'run_config.json').read_bytes()),
            'previous_checkpoint_hashes':previous_hashes,'prompt':PROMPT,'schema':schema(),
            'sampling':{'temperature':0,'max_tokens':3072,'seed':20261206},
            'pixels':{'min':128*28*28,'max':1024*28*28},'raw':str(raw),'previous':str(source),
            'packages':{name:version(name) for name in ('vllm','torch','transformers','Pillow')}}
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config_path=output/'run_config.json'
        if config_path.exists() and json.loads(config_path.read_text())!=config:raise ValueError('Changed settings: use a new output directory')
        base.atomic_text(config_path,json.dumps(config,indent=2));config_hash=base.sha256(config_path.read_bytes())
        (output/'records').mkdir(exist_ok=True)
        pending=[j for j in jobs if saved_record(output,j,config_hash) is None]
        if not pending:print(json.dumps(export(output,jobs,config_hash),indent=2));return
        started=time.monotonic()
        engine=LLM(model=str(model),tokenizer=str(model),dtype='bfloat16',trust_remote_code=False,
                   tensor_parallel_size=1,max_model_len=8192,max_num_seqs=1,max_num_batched_tokens=8192,
                   gpu_memory_utilization=0.85,limit_mm_per_prompt={'image':2},enable_prefix_caching=False,
                   mm_processor_cache_gb=0,generation_config='vllm',seed=20261206,
                   mm_processor_kwargs={'min_pixels':128*28*28,'max_pixels':1024*28*28,'backend':'torchvision'})
        sampling=SamplingParams(temperature=0,max_tokens=3072,seed=20261206,
                                structured_outputs=StructuredOutputsParams(json=schema()))
        for job in pending:
            if time.monotonic()-started>=args.max_runtime_minutes*60:
                print('Time budget reached; rerun the same command to resume.');break
            prompt,views=request(job);before=time.monotonic()
            result=engine.generate([{'prompt':prompt,'multi_modal_data':{'image':views}}],sampling,use_tqdm=False)[0].outputs[0]
            raw_response=result.text.strip();observation=None;error=None
            try:observation=validate_observation(raw_response)
            except (ValueError,TypeError,KeyError) as exc:error=str(exc)
            record={'pilot_number':job['row']['pilot_number'],'image_id':job['row']['image_id'],
                    'view':job['name'],'crop_box_pixels':list(job['box']),'raw_response':raw_response,
                    'response_sha256':base.sha256(raw_response.encode()),'observation':observation,
                    'parse_status':'valid' if error is None else 'invalid','parse_error':error,
                    'generated_tokens':len(result.token_ids),'finish_reason':result.finish_reason,
                    'generation_seconds':round(time.monotonic()-before,3),'run_config_sha256':config_hash,
                    'factual_review_status':'pending','training_pair_accepted':False}
            base.atomic_text(output/'records'/(job['key']+'.json'),json.dumps(record,indent=2))
            report=export(output,jobs,config_hash)
            print(f'Observed {report["saved_views"]}/{len(jobs)} views: {job["key"]}; parse={record["parse_status"]}; finish={result.finish_reason}',flush=True)
        # Original descriptions must still have their input hashes.
        for ident,digest in previous_hashes.items():
            if base.sha256((source/'records'/(ident+'.json')).read_bytes())!=digest:raise ValueError('Previous source changed during run')
        print(json.dumps(export(output,jobs,config_hash),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','recipes','raw','model','previous','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--max-runtime-minutes',type=float,default=45)
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
