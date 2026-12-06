#!/usr/bin/env python3
"""Small independent extraction tasks on five development figures.

No combined caption, TikZ generation or automatic factual acceptance. Previous
versions are pinned read-only; outputs use a separate locked checkpoint folder.
Task selectors and crops are review-guided, not automatic figure segmentation.
"""
import argparse
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import time

import retry_descriptions_crops as crops
import describe_reconstruction_figures as previous
import run_editikz_curated as base

COMMON = '''Perform ONLY the requested extraction on the supplied image.
Return compact JSON without indentation, explanations or repeated summaries.
Use only visible evidence. Use "unknown" or an empty list when uncertain.
Do not invent data, equations, semantic explanations or intermediate samples.
Preserve signs, units, subscripts, superscripts and rho factors.
Only numbers literally printed as data labels have basis "printed". Coordinates
read from axes have basis "pixel_estimated". Axis ticks are not data samples.
Do not claim certainty for unreadable details. Do not generate TikZ.
Crop bounds are spatial metadata, never scientific axis coordinates.
Do not infer the original canvas aspect ratio from a focus crop.'''


def obj(fields):
    return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}


def array(item,maximum):return {'type':'array','items':item,'maxItems':maximum}


def schema(kind):
    s={'type':'string'}; uncertain=array(s,4)
    if kind=='layout':
        return obj({'panel_count':{'type':['integer','null'],'minimum':1,'maximum':30},
                    'arrangement':s,'uncertain':uncertain})
    if kind=='legend':
        return obj({'entries':array(obj({'label':s,'colour':s,'style':s,'marker':s}),8),'uncertain':uncertain})
    if kind=='curve':
        return obj({'selector':s,'legend_label':s,'x_label':s,
                    'samples':array(obj({'x':s,'y':s,'error_below':s,'error_above':s,
                                        'basis':{'type':'string','enum':['pixel_estimated','printed','unknown']}}),6),
                    'trend':s,'uncertain':uncertain})
    if kind=='geometry':
        return obj({'lines':array(obj({'legend_label':s,'colour':s,'style':s,
                     'anchor_points':array(obj({'x':s,'y':s}),4),'shape':s}),4),
                    'filled_regions':array(obj({'label':s,'colour':s,'boundaries':s}),3),'uncertain':uncertain})
    if kind=='nodes':
        return obj({'boxes':array(obj({'heading':s,'inside_text':array(s,5),'position':s}),10),'uncertain':uncertain})
    if kind=='edges':
        return obj({'edges':array(obj({'source':s,'destination':s,'direction':s,'style':s,
                     'certainty':{'type':'string','enum':['clear','uncertain']}}),12),'uncertain':uncertain})
    if kind=='groups':
        return obj({'groups':array(obj({'name':s,'position':s,'enclosed_boxes':array(s,8),'border_and_fill':s}),4),
                    'other_marks':array(s,4),'uncertain':uncertain})
    if kind=='bars':
        return obj({'title':s,'y_label':s,'rows':array(obj({'category':s,'printed_value':s,'colour':s}),6),
                    'orientation':s,'uncertain':uncertain})
    if kind=='formulas':
        return obj({'labels':array(obj({'text':s,'location':s}),6),'uncertain':uncertain})
    if kind=='regions':
        return obj({'regions':array(obj({'shape':s,'position':s,'border':s,'fill':s,'nesting':s}),4),
                    'legend':array(obj({'label':s,'swatch':s}),3),'uncertain':uncertain})
    if kind=='arrows':
        return obj({'arrows':array(obj({'colour':s,'start_location':s,'end_location':s,
                     'direction':s,'label':s,'label_position':s}),4),'uncertain':uncertain})
    raise ValueError('Unknown task kind')


def validate(value, definition, path='root'):
    """Strict schema subset validator, also used to verify cached evidence."""
    kind=definition['type']
    if isinstance(kind,list):
        for option in kind:
            try:validate(value,dict(definition,type=option),path);return
            except ValueError:pass
        raise ValueError(path+': invalid nullable value')
    ok={'object':isinstance(value,dict),'array':isinstance(value,list),
        'string':isinstance(value,str),'integer':isinstance(value,int) and not isinstance(value,bool),
        'null':value is None}.get(kind,False)
    if not ok:raise ValueError(path+': wrong type')
    if 'enum' in definition and value not in definition['enum']:raise ValueError(path+': invalid enum')
    if kind=='integer' and not definition.get('minimum',value)<=value<=definition.get('maximum',value):
        raise ValueError(path+': integer out of bounds')
    if kind=='object':
        if set(value)!=set(definition['properties']):raise ValueError(path+': unexpected fields')
        for key,sub in definition['properties'].items():validate(value[key],sub,path+'.'+key)
    if kind=='array':
        if len(value)>definition['maxItems']:raise ValueError(path+': too many entries')
        for i,item in enumerate(value):validate(item,definition['items'],path+f'[{i}]')


def tasks_for(rows):
    by={r['pilot_number']:r for r in rows};tasks=[]
    def add(n,name,kind,instruction,box=(0,0,1,1),budget=1024):
        tasks.append({'key':f'{n:03d}-{name}','row':by[n],'name':name,'kind':kind,
                      'instruction':instruction,'box':list(box),'max_tokens':budget,'schema':schema(kind)})
    add(17,'layout','layout','Count axes/panels only. Multiple curves in one axes are not separate panels.',budget=256)
    add(17,'legend','legend','Transcribe legend entries and their colour/style mappings only.',(.50,.36,.98,.78),768)
    for colour in ('blue','red'):
        for style in ('solid','dashed'):
            add(17,f'{colour}_{style}','curve',f'Extract ONLY the {colour} {style} curve. Read its legend mapping. '
                'Include only distinguishable error-bar/data centres; never create samples at every x-axis tick. '
                'Do not copy the other same-colour curve. Error fields are distances below/above y, not endpoints; use unknown if unreadable.')
    for name,box in [('left',(0,0,.52,1)),('right',(.48,0,1,1))]:
        add(30,name+'_geometry','geometry','Extract the visible line shapes and filled-region boundaries only. '
            'This is not a request for sampled measurement tables. Use endpoints and bends as pixel-estimated anchors. '
            'A legend sample is not a plotted data line.',box)
    add(62,'boxes','nodes','List visibly bounded computational boxes. Put all text inside a box in inside_text. '
        'Do not turn every text line or group brace label into a new box. Distinguish repeated headings by visible subgraph text.',budget=1280)
    add(62,'connections','edges','Trace arrows between boxes only, including visible branching/ellipsis paths. '
        'Use box headings plus subgraph text as endpoint names. Text inside a box is not a separate node. '
        'Do not create a connection merely because two text lines are adjacent.',budget=1280)
    add(62,'groups','groups','Extract enclosing group regions, brace labels, their contained boxes, and ellipsis marks only.',budget=768)
    for name,box in [('left',(0,0,.52,1)),('right',(.48,0,1,1))]:
        add(65,name+'_bar_values','bars','Read only category names and the numerical data labels printed above bars. '
            'One row per bar. Include colour and vertical/horizontal orientation. No curve tables, trends, axis ticks or error bars.',box,768)
    add(91,'arrow_formulas','formulas','Read only the labels beside red arrows, preserving complete mathematical factors. '
        'Do not infer physical meanings or numeric values.',budget=384)
    add(91,'regions','regions','Describe only the nested rectangles and the two legend swatches. '
        'Do not encode geometric containment as directed graph edges.',budget=768)
    add(91,'arrow_geometry','arrows','Describe only red-arrow geometry: exact visible start/end boundaries, '
        'direction, label and label placement. An adjacent text label is not an arrow destination.',budget=768)
    return tasks


def checkpoint(output,task,config_hash):
    path=output/'records'/(task['key']+'.json')
    if not path.exists():return None
    record=json.loads(path.read_text())
    if (record['task_key']!=task['key'] or record['image_id']!=task['row']['image_id'] or
            record['run_config_sha256']!=config_hash or
            record['response_sha256']!=base.sha256(record['raw_response'].encode())):
        raise ValueError('Checkpoint identity, response or configuration changed')
    if record['parse_status']=='valid':
        parsed=json.loads(record['raw_response']);validate(parsed,task['schema'])
        if parsed!=record['observation']:raise ValueError('Saved observation differs from response')
    return record


def export(output,tasks,config_hash):
    records=[r for t in tasks if (r:=checkpoint(output,t,config_hash)) is not None]
    invalid=sum(r['parse_status']!='valid' for r in records);truncated=sum(r['finish_reason']=='length' for r in records)
    summary={'selected_images':5,'expected_tasks':len(tasks),'saved_tasks':len(records),
             'remaining_tasks':len(tasks)-len(records),'invalid_observations':invalid,
             'truncated_observations':truncated,'complete':len(records)==len(tasks),
             'ready_for_factual_review':len(records)==len(tasks) and invalid==0 and truncated==0,
             'status':'task_extractions_require_factual_review','tikz_generated':0,
             'previous_versions_modified':0,'training_pairs_accepted':0}
    base.atomic_text(output/'observations.jsonl',''.join(json.dumps(r)+'\n' for r in records))
    base.atomic_text(output/'summary.json',json.dumps(summary,indent=2));return summary


def run(args):
    from transformers import AutoProcessor
    raw,model,source,output=(p.resolve() for p in (args.raw,args.model,args.previous,args.output))
    protected=[raw,model,source,args.manifest.resolve()]+[p.resolve() for p in args.protect]
    if args.derived:protected.append(args.derived.resolve())
    previous.protect_output(output,protected)
    if args.max_runtime_minutes<=0:raise ValueError('Expected positive runtime')
    rows,manifest_hash=previous.load_cases(args.manifest);tasks=tasks_for(rows)
    config_path_old=source/'run_config.json';old_config=json.loads(config_path_old.read_text())
    if old_config['manifest_sha256']!=manifest_hash:raise ValueError('Previous run manifest mismatch')
    revision=json.loads((model.parent/'Qwen2.5-VL-7B-Instruct.revision.json').read_text())
    if revision.get('model_id')!=previous.MODEL_ID or not re.fullmatch(r'[0-9a-f]{40}',str(revision.get('revision',''))):
        raise ValueError('Expected pinned captioner revision')
    images={};input_hashes={}
    for task in tasks:
        row=task['row'];ident=row['image_id']
        if ident not in images:
            if previous.cached_record(source,row) is None:raise ValueError('Missing original description')
            images[ident]=previous.original_image(raw,row,args.derived)
    # Pin all explicitly protected versions, not just selected records.
    for folder in [source]+[p.resolve() for p in args.protect]:
        if not folder.is_dir():raise ValueError('Protected version directory is missing')
        for path in folder.rglob('*'):
            if path.is_file():input_hashes[str(path)]=base.sha256(path.read_bytes())
    processor=AutoProcessor.from_pretrained(model,backend='torchvision',local_files_only=True,
                  trust_remote_code=False,min_pixels=128*28*28,max_pixels=1024*28*28)
    def request(task):
        row=task['row'];original=images[row['image_id']];box=crops.crop_box(original,task['box'])
        image=original.crop(box)
        text=(COMMON+f'\nOriginal canvas: {original.width} x {original.height}; aspect={original.width/original.height:.5f}. '
              f'This is ONE focus image, original pixel bounds={box}.\nTASK: '+task['instruction'])
        prompt=processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':text}]}],
                                             tokenize=False,add_generation_prompt=True)
        return prompt,image,box
    max_input=0
    for task in tasks:
        prompt,image,box=request(task)
        tokenized=processor(text=[prompt],images=[image],padding=False,return_tensors='pt')
        count=int(tokenized['input_ids'].shape[-1]);max_input=max(max_input,count)
        if count+task['max_tokens']>8192:raise ValueError('Context budget exceeded')
    print(f'Verified 5 originals; {len(tasks)} independent tasks; max input tokens {max_input}.',flush=True)
    print('Output budgets: 256-1280 tokens. Review-guided task selectors/crops; no previous answers supplied.')
    if args.check_only:
        print('Preflight passed. No weights loaded, outputs written or previous versions changed.');return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Use a BF16 GPU allocation')
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn');os.environ.setdefault('HF_HUB_OFFLINE','1')
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    config={'stage':'small_task_extraction','model_id':previous.MODEL_ID,'model_revision':revision['revision'],
            'manifest_sha256':manifest_hash,'previous_run_config_sha256':base.sha256(config_path_old.read_bytes()),
            'protected_input_hashes':input_hashes,'common_prompt':COMMON,'tasks':tasks,
            'sampling':{'temperature':0,'seed':20261206},'pixels':{'min':128*28*28,'max':1024*28*28},
            'packages':{name:version(name) for name in ('vllm','torch','transformers','Pillow')}}
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);config_path=output/'run_config.json'
        if config_path.exists() and json.loads(config_path.read_text())!=config:raise ValueError('Settings changed: use new output directory')
        base.atomic_text(config_path,json.dumps(config,indent=2));config_hash=base.sha256(config_path.read_bytes())
        (output/'records').mkdir(exist_ok=True)
        pending=[t for t in tasks if checkpoint(output,t,config_hash) is None]
        if not pending:print(json.dumps(export(output,tasks,config_hash),indent=2));return
        started=time.monotonic()
        engine=LLM(model=str(model),tokenizer=str(model),dtype='bfloat16',trust_remote_code=False,
                   tensor_parallel_size=1,max_model_len=8192,max_num_seqs=1,max_num_batched_tokens=8192,
                   gpu_memory_utilization=.85,limit_mm_per_prompt={'image':1},enable_prefix_caching=False,
                   mm_processor_cache_gb=0,generation_config='vllm',seed=20261206,
                   mm_processor_kwargs={'min_pixels':128*28*28,'max_pixels':1024*28*28,'backend':'torchvision'})
        for task in pending:
            if time.monotonic()-started>=args.max_runtime_minutes*60:
                print('Time budget reached. Rerun same command to resume.');break
            prompt,image,box=request(task);start=time.monotonic()
            sampling=SamplingParams(temperature=0,max_tokens=task['max_tokens'],seed=20261206,
                                    structured_outputs=StructuredOutputsParams(json=task['schema']))
            completion=engine.generate([{'prompt':prompt,'multi_modal_data':{'image':image}}],sampling,use_tqdm=False)[0].outputs[0]
            raw_response=completion.text.strip();value=None;error=None
            try:value=json.loads(raw_response);validate(value,task['schema'])
            except (ValueError,TypeError,KeyError) as exc:error=str(exc);value=None
            record={'task_key':task['key'],'kind':task['kind'],'pilot_number':task['row']['pilot_number'],
                    'image_id':task['row']['image_id'],'crop_box_pixels':list(box),'raw_response':raw_response,
                    'response_sha256':base.sha256(raw_response.encode()),'observation':value,
                    'parse_status':'valid' if error is None else 'invalid','parse_error':error,
                    'finish_reason':completion.finish_reason,'generated_tokens':len(completion.token_ids),
                    'generation_seconds':round(time.monotonic()-start,3),'run_config_sha256':config_hash,
                    'factual_review_status':'pending','training_pair_accepted':False}
            base.atomic_text(output/'records'/(task['key']+'.json'),json.dumps(record,indent=2))
            report=export(output,tasks,config_hash)
            print(f'Extracted {report["saved_tasks"]}/{len(tasks)}: {task["key"]}; parse={record["parse_status"]}; finish={completion.finish_reason}',flush=True)
        for name,digest in input_hashes.items():
            if base.sha256(Path(name).read_bytes())!=digest:raise ValueError('Protected input changed during run')
        print(json.dumps(export(output,tasks,config_hash),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','raw','model','previous','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--protect',type=Path,action='append',default=[],help='Additional previous output directories to pin read-only')
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--max-runtime-minutes',type=float,default=45)
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
