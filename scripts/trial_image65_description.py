#!/usr/bin/env python3
"""Versioned image-only vs image+description EdiTikZ trial for pilot image 65.

Normalize only the 27B printed-value wrappers, preserving numbers/other fields.
No manual TikZ repairs, source edits, automatic quality acceptance or training.
"""
import argparse
import copy
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import time

import extract_figure_tasks as extraction

base=extraction.base
CAPTIONER='Qwen/Qwen3.5-27B'
CAPTIONER_REVISION='81a287ca484a5e71148f5beb7f367bb5286d70f9'
GENERATOR_REVISION='3068aa294b354af4c589a7f5067d3ea5368baa8e'
MODES=('image_only','image_plus_description')


def normalize_printed_value(value):
    if not isinstance(value,str):raise ValueError('Expected a printed-value string')
    if re.fullmatch(r'[+-]?\d+(?:\.\d+)?%?',value):return value
    match=re.fullmatch(r'data_values:\s*\[\s*([+-]?\d+(?:\.\d+)?)\s*\]',value)
    if match:return match.group(1)
    raise ValueError('Unsupported printed-value format; do not infer or change numbers')


def normalize_panel(panel):
    normalized=copy.deepcopy(panel);changes=[]
    if panel['orientation']!='vertical' or len(panel['rows'])!=3:
        raise ValueError('Expected reviewed image-65 vertical bars with three categories')
    for index,row in enumerate(normalized['rows']):
        before=row['printed_value'];after=normalize_printed_value(before)
        row['printed_value']=after
        if before!=after:changes.append({'field':f'rows[{index}].printed_value','before':before,'after':after})
    return normalized,changes


def make_package(manifest,source):
    rows,manifest_hash=extraction.previous.load_cases(manifest)
    row=next(r for r in rows if r['pilot_number']==65)
    config_path=source/'run_config.json';config=json.loads(config_path.read_text())
    if (config['model_id']!=CAPTIONER or config['model_revision']!=CAPTIONER_REVISION
            or config['manifest_sha256']!=manifest_hash):raise ValueError('Unexpected extraction model or manifest')
    config_hash=base.sha256(config_path.read_bytes());panels=[];changes=[];sources=[]
    for side in ('left','right'):
        key=f'065-{side}_bar_values';task=next(t for t in config['tasks'] if t['key']==key)
        record=extraction.checkpoint(source,task,config_hash)
        if record is None or record['finish_reason']=='length' or record['parse_status']!='valid':
            raise ValueError('A reviewed bar extraction is missing, invalid or truncated')
        if record['image_id']!=row['image_id']:raise ValueError('Extraction image identity mismatch')
        normalized,edits=normalize_panel(record['observation'])
        panels.append({'region':side,'observation':normalized})
        changes.extend(dict(edit,task_key=key) for edit in edits)
        sources.append({'task_key':key,'record_sha256':base.sha256((source/'records'/(key+'.json')).read_bytes()),
                        'response_sha256':record['response_sha256']})
    text=[]
    for panel in panels:
        value=panel['observation']
        text.extend([f'{panel["region"].capitalize()} panel:',f'Title: {value["title"]}',
                     f'Y-axis label: {value["y_label"]}',f'Bar orientation: {value["orientation"]}',
                     'Categories in visible left-to-right order, printed value, colour:'])
        for item in value['rows']:text.append(f'- {item["category"]}: {item["printed_value"]}; {item["colour"]}')
        text.append('')
    description='\n'.join(text).strip()
    return {'version':1,'pilot_number':65,'image_id':row['image_id'],'manifest_sha256':manifest_hash,
            'row':row,'captioner_model_id':CAPTIONER,'captioner_revision':CAPTIONER_REVISION,
            'source_config_sha256':config_hash,'source_records':sources,'normalized_panels':panels,
            'format_changes':changes,'description':description,'description_sha256':base.sha256(description.encode()),
            'numeric_values_changed':False,'normalization_scope':'Strip data_values: [number] wrappers only; preserve all other fields.',
            'review_status':'assistant_reviewed_extraction_with_mechanical_format_cleanup',
            'training_pair_accepted':False,'tikz_generated':False}


def prompt_for(mode,package):
    if mode not in MODES:raise ValueError('Unknown comparison mode')
    row=package['row']
    prompt=(base.PROMPT+'\nUse self-contained vector TikZ/PGFPlots only. Include required packages and libraries. '
            'Do not embed raster images or access external files. Keep the document compact. '
            f'Original canvas before model preprocessing: {row["width"]} x {row["height"]} pixels. '
            'Match visible text, numerical values, axes, colours and geometry. Output only LaTeX.')
    if mode=='image_plus_description':
        prompt+='\n\nAdditional figure description:\n'+package['description']
        prompt+='\nUse these notes together with the supplied image. Read unspecified layout, ticks and styling from the image.'
    return prompt


def export(output):
    records=[]
    for mode in MODES:
        folder=output/mode
        paths=list(folder.glob('65-*.json')) if folder.exists() else []
        if len(paths)>1:raise ValueError('Unexpected extra checkpoints')
        if paths:
            record=json.loads(paths[0].read_text())
            if not base.artifacts_valid(folder,record):raise ValueError('Saved generation artifact changed')
            records.append(record)
    summary={'pilot_images':1,'expected_generations':2,'saved_generations':len(records),
             'complete':len(records)==2,'token_limit_reached':sum(r['token_limit_reached'] for r in records),
             'complete_document_markers':sum(r['complete_document_markers'] for r in records),
             'compilation_status':'not_run','visual_review_status':'pending',
             'previous_versions_modified':0,'accepted_training_pairs':0}
    base.atomic_text(output/'summary.json',json.dumps(summary,indent=2));return summary


def run(args):
    raw,model,source,baseline,output=(p.resolve() for p in (args.raw,args.model,args.extractions,args.baseline,args.output))
    protected=[raw,model,source,baseline,args.manifest.resolve(),args.description.resolve()]+[p.resolve() for p in args.protect]
    if args.derived:protected.append(args.derived.resolve())
    extraction.previous.protect_output(output,protected)
    expected=make_package(args.manifest,source)
    package=json.loads(args.description.read_text())
    if package!=expected:raise ValueError('Normalized description differs from mechanically derived source evidence')
    row=package['row'];old=base.verified_record(baseline,row)
    if old is None or old['tex_sha256']!=row['baseline_tex_sha256']:
        raise ValueError('Untouched baseline checkpoint changed or missing')
    revision=base.load_model_revision(model)
    if revision['revision']!=GENERATOR_REVISION:raise ValueError('Generator revision differs from the original pilot')
    if not 1<=args.max_new_tokens<=8192:raise ValueError('Expected output budget 1-8192')
    from transformers import AutoProcessor
    processor=base.load_processor(model,AutoProcessor)
    image=base.load_original(raw,row,args.derived);prompts={}
    for mode in MODES:
        text=prompt_for(mode,package)
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':text}]}]
        prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=processor(text=[prompt],images=[image],padding=False,return_tensors='pt')
        count=int(inputs['input_ids'].shape[-1])
        if count+args.max_new_tokens>12288:raise ValueError('Input plus output budget exceeds context')
        prompts[mode]=prompt
        print(f'{mode}: input tokens {count}; output budget {args.max_new_tokens}',flush=True)
    print('Verified original image 65, generator pin, baseline and mechanically normalized 27B extraction.',flush=True)
    if args.check_only:
        print('Preflight passed. No weights loaded, GPU required, outputs written or previous versions changed.');return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Use a BF16 GPU allocation')
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    from vllm import LLM,SamplingParams
    protected_hashes={}
    for folder in [source,baseline]+[p.resolve() for p in args.protect]:
        if not folder.is_dir():raise ValueError('Missing protected previous-version directory')
        for path in folder.rglob('*'):
            if path.is_file():protected_hashes[str(path)]=base.sha256(path.read_bytes())
    config={'experiment':'image65_description_ablation','model_id':base.EXPECTED_MODEL_ID,
            'model_revision':revision['revision'],'description_package_sha256':base.sha256(args.description.read_bytes()),
            'source_record_hashes':package['source_records'],'baseline_tex_sha256':old['tex_sha256'],
            'raw':str(raw),'image_id':row['image_id'],'image_size':[448,448],'image_resize':'bicubic',
            'prompts':prompts,'seed':107,'temperature':.2,'top_p':.9,'top_k':50,
            'repetition_penalty':1.0,'max_new_tokens':args.max_new_tokens,'enable_thinking':False,
            'protected_hashes':protected_hashes,'packages':{n:version(n) for n in ('vllm','torch','transformers','Pillow')},
            'note':'Experimental appended-description conditioning; fresh control uses identical backend/settings. Not a guarantee of official training support or accurate reconstruction.'}
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);config_path=output/'run_config.json'
        if config_path.exists() and json.loads(config_path.read_text())!=config:raise ValueError('Settings changed: use new output directory')
        base.atomic_text(config_path,json.dumps(config,indent=2));digest=base.sha256(config_path.read_bytes())
        pending=[]
        for mode in MODES:
            folder=output/mode;folder.mkdir(exist_ok=True)
            record=base.verified_record(folder,row)
            if record is not None:
                if record.get('run_config_sha256')!=digest:raise ValueError('Checkpoint configuration mismatch')
            elif any(folder.iterdir()):raise ValueError('Incomplete artifacts present: use a new version instead of overwriting')
            else:pending.append(mode)
        if not pending:print(json.dumps(export(output),indent=2));return
        engine=LLM(model=str(model),tokenizer=str(model),dtype='bfloat16',trust_remote_code=False,
                   tensor_parallel_size=1,max_model_len=12288,max_num_seqs=1,max_num_batched_tokens=8192,
                   gpu_memory_utilization=.85,limit_mm_per_prompt={'image':1},enable_prefix_caching=False,
                   mm_processor_cache_gb=0,generation_config='vllm',seed=107,
                   mm_processor_kwargs={'min_pixels':448*448,'max_pixels':448*448,'use_fast':False})
        eos=processor.tokenizer.eos_token_id
        if eos is None:raise ValueError('Tokenizer requires EOS')
        for mode in pending:
            start=time.monotonic()
            params=SamplingParams(temperature=.2,top_p=.9,top_k=50,repetition_penalty=1.0,
                                  seed=107,max_tokens=args.max_new_tokens,stop_token_ids=[eos])
            completion=engine.generate([{'prompt':prompts[mode],'multi_modal_data':{'image':image}}],params,use_tqdm=False)[0].outputs[0]
            text=completion.text.strip();tex=base.extract_tex(text);name=f'65-{row["image_id"]}'
            record=dict(row,mode=mode,backend='vllm',task='reconstruction',model_revision=revision['revision'],
                        run_config_sha256=digest,description_sha256=package['description_sha256'] if mode=='image_plus_description' else None,
                        generated_tokens=len(completion.token_ids),generation_seconds=round(time.monotonic()-start,3),
                        finish_reason=completion.finish_reason,token_limit_reached=completion.finish_reason=='length',
                        complete_document_markers='\\begin{document}' in tex and '\\end{document}' in tex,
                        tex_file=name+'.tex',raw_text_file=name+'.txt',tex_sha256=base.sha256(tex.encode()),
                        raw_text_sha256=base.sha256(text.encode()),compilation_status='not_run',visual_review_status='pending')
            folder=output/mode
            base.atomic_text(folder/record['tex_file'],tex);base.atomic_text(folder/record['raw_text_file'],text)
            base.atomic_text(folder/(name+'.json'),json.dumps(record,indent=2))
            base.atomic_text(folder/'results.jsonl',json.dumps(record)+'\n')
            print(f'Saved {mode}: {record["generated_tokens"]} tokens; truncated={record["token_limit_reached"]}',flush=True)
            export(output)
        for name,value in protected_hashes.items():
            if base.sha256(Path(name).read_bytes())!=value:raise ValueError('Previous source changed during inference')
        print(json.dumps(export(output),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','raw','model','extractions','baseline','description','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--protect',type=Path,action='append',default=[])
    parser.add_argument('--derived',type=Path)
    parser.add_argument('--max-new-tokens',type=int,default=4096)
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
