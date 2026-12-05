#!/usr/bin/env python3
"""Resumable vLLM screening in a separate checkpoint directory.

Valid Transformers checkpoints are copied once with provenance. The source
directory is read only. Invalid saved responses are retried with constrained JSON.
Only one process can write to the target directory (OS file lock).
"""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import time
import uuid

import screen_scientific_figures as screening
from benchmark_screening_vllm import ensure_separate, response_schema, validate_reference


def select_range(rows, limit, seed, labels, start_index=0, end_index=None):
    """Slice the same deterministic order used by the original full-dataset run.

    Indices are zero-based, with an exclusive end. Bounded jobs must use their
    own output directories; the running full-dataset process is not modified.
    """
    if start_index < 0 or (end_index is not None and end_index <= start_index):
        raise ValueError('Expected 0 <= start-index < end-index')
    bounded = start_index != 0 or end_index is not None
    if bounded and limit:
        raise ValueError('Use --limit 0 with explicit index ranges')
    ordered = screening.select_rows(rows, limit, seed, labels)
    stop = len(ordered) if end_index is None else end_index
    if start_index >= len(ordered) or stop > len(ordered):
        raise ValueError('Index range is outside the selected dataset')
    return ordered[start_index:stop]


def copy_valid_checkpoints(reference,output,by_id,reference_hash,expected_revision):
    receipt={'imported':0,'skipped_invalid_responses':0,'skipped_unknown_ids':0,
             'source_records_modified':0,'reference_config_sha256':reference_hash}
    for path in sorted((reference/'records').glob('*.json')):
        if path.stem not in by_id:
            receipt['skipped_unknown_ids']+=1
            continue
        payload=path.read_bytes();record=json.loads(payload)
        row=by_id[path.stem]
        if record['image_id']!=row['image_id'] or record['file_name']!=row['file_name']:
            raise ValueError('Source checkpoint identity does not match metadata')
        if (record.get('screening_model_revision')!=expected_revision or
                record.get('policy_version')!=screening.POLICY_VERSION):
            raise ValueError('Source checkpoint model revision/policy mismatch')
        try:
            assessment=screening.parse_response(record['raw_response'])
        except (ValueError,TypeError,KeyError):
            receipt['skipped_invalid_responses']+=1
            continue
        label,flags=screening.decision(assessment)
        if label!=record['decision']:
            raise ValueError('Source checkpoint decision is inconsistent with current parser/policy')
        destination=output/'records'/path.name
        if destination.exists():
            continue
        imported=dict(record,backend=record.get('backend','transformers'),
                      imported_from={'path':str(path),'record_sha256':screening.sha256(payload),
                                     'run_config_sha256':reference_hash})
        screening.atomic_json(destination,imported)
        receipt['imported']+=1
    return receipt


def export_results(output,selected,labels):
    existing={p.stem for p in (output/'records').glob('*.json')}
    counts=Counter();backends=Counter();comparison=Counter();invalid=0
    temporary=output/'screening.jsonl.tmp'
    with temporary.open('w',encoding='utf-8') as stream:
        for row in selected:
            if row['image_id'] not in existing:continue
            value=json.loads((output/'records'/f'{row["image_id"]}.json').read_text())
            if value['image_id']!=row['image_id'] or value['file_name']!=row['file_name']:
                raise ValueError('Output checkpoint identity mismatch')
            counts[value['decision']]+=1;backends[value['backend']]+=1
            invalid+='invalid_model_response' in value['flags']
            if row['image_id'] in labels:
                comparison[f'{labels[row["image_id"]]}->{value["decision"]}']+=1
            stream.write(json.dumps(value)+'\n')
    temporary.replace(output/'screening.jsonl')
    summary={'selected_images':len(selected),'screened_images':sum(counts.values()),
             'remaining_images':len(selected)-sum(counts.values()),'decisions':dict(counts),
             'backend_counts':dict(backends),'invalid_model_responses':invalid,
             'manual_label_comparison':dict(comparison),'complete':sum(counts.values())==len(selected),
             'raw_images_modified':0,'source_checkpoints_modified':0,
             'status':'first_pass_proposals_not_certified_clean',
             'note':'Imported Transformers and new vLLM results retain separate provenance. '
                    'Apply zoom/reconciliation/manual overrides and crop replacements before accepting reconstruction candidates.'}
    screening.atomic_json(output/'summary.json',summary)
    return summary


def run(args):
    from transformers import AutoProcessor
    entered=time.monotonic()
    raw,model,reference,output=map(lambda p:p.resolve(),(args.raw,args.model,args.reference,args.output))
    ensure_separate(output,raw,model,reference)
    if (args.limit<0 or args.request_batch<1 or args.max_num_seqs<1 or
            args.max_runtime_minutes<0 or not 0<args.gpu_memory_utilization<1):
        raise ValueError('Invalid limit, batch size, sequence count, memory fraction or runtime')
    data=(raw/'images/metadata.jsonl').read_bytes()
    metadata=[json.loads(line) for line in data.splitlines() if line.strip()]
    if len(metadata)!=args.expected_count:raise ValueError('Unexpected metadata count')
    label_bytes=args.calibration_labels.read_bytes();labels={}
    for value in map(json.loads,label_bytes.splitlines()):
        if value['image_id'] in labels or value['decision'] not in {'keep','exclude'}:
            raise ValueError('Expected unique manual keep/exclude labels')
        labels[value['image_id']]=value['decision']
    selected=select_range(metadata,args.limit,args.seed,labels,args.start_index,args.end_index)
    by_id={row['image_id']:row for row in selected}
    if any(not re.fullmatch(r'[0-9a-f]{64}',ident) for ident in by_id):
        raise ValueError('Expected SHA256 image IDs')
    revision=json.loads((model.parent/'Qwen2.5-VL-7B-Instruct.revision.json').read_text())
    if revision.get('model_id')!=screening.MODEL_ID or not re.fullmatch(r'[0-9a-f]{40}',str(revision.get('revision',''))):
        raise ValueError('Invalid pinned model revision')
    reference_bytes=(reference/'run_config.json').read_bytes();reference_config=json.loads(reference_bytes)
    validate_reference(reference_config,screening.sha256(data),screening.sha256(label_bytes),revision['revision'])
    processor=AutoProcessor.from_pretrained(model,backend='torchvision',
                                           min_pixels=256*28*28,max_pixels=1024*28*28,local_files_only=True)
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':screening.PROMPT}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    if args.check_only:
        images=[screening.load_image(raw,row) for row in selected[:2]]
        inputs=processor(text=[prompt]*len(images),images=images,padding=True,return_tensors='pt')
        available=sum(p.stem in by_id for p in (reference/'records').glob('*.json'))
        print('Selected images:',len(selected),'; source checkpoints available:',available)
        print('Processor shapes:',{key:tuple(value.shape) for key,value in inputs.items()})
        print('Preflight passed. No weights loaded, outputs written or source checkpoints modified.')
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Run inside a BF16-capable GPU allocation')
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    engine_args={'model':str(model),'tokenizer':str(model),'dtype':'bfloat16',
                 'trust_remote_code':False,'tensor_parallel_size':1,
                 'gpu_memory_utilization':args.gpu_memory_utilization,'max_model_len':4096,
                 'max_num_seqs':args.max_num_seqs,'max_num_batched_tokens':8192,
                 'limit_mm_per_prompt':{'image':1},
                 'mm_processor_kwargs':{'min_pixels':256*28*28,'max_pixels':1024*28*28,'backend':'torchvision'},
                 'enable_prefix_caching':False,'mm_processor_cache_gb':0,
                 'seed':args.seed,'generation_config':'vllm','disable_log_stats':True}
    config={'backend':'vllm','mode':'structured_json','model_id':screening.MODEL_ID,
            'revision':revision['revision'],'policy_version':screening.POLICY_VERSION,
            'metadata_sha256':screening.sha256(data),'calibration_labels_sha256':screening.sha256(label_bytes),
            'reference_directory':str(reference),'reference_config_sha256':screening.sha256(reference_bytes),
            'raw':str(raw),'prompt':screening.PROMPT,'engine_args':engine_args,
            'schema':response_schema(),'max_output_tokens':384,'seed':args.seed,
            'packages':{name:version(name) for name in ('vllm','torch','transformers','Pillow')}}
    # Keep default config identical to existing full-dataset checkpoints.
    # Pin bounded jobs so changing their range cannot silently reuse a shard.
    if args.start_index != 0 or args.end_index is not None:
        config['selection']={'start_index':args.start_index,'end_index':args.end_index,
                             'selected_ids_sha256':screening.sha256(
                                 '\n'.join(row['image_id'] for row in selected).encode())}
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.writer.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another process is writing to this vLLM output folder')
        config_path=output/'run_config.json'
        if config_path.exists() and json.loads(config_path.read_text())!=config:
            raise ValueError('Run settings changed. Use a new output directory.')
        screening.atomic_json(config_path,config)
        (output/'records').mkdir(exist_ok=True)
        receipt_path=output/'import_receipt.json'
        if not receipt_path.exists():
            print('Copying valid completed source checkpoints; source folder remains read only...',flush=True)
            receipt=copy_valid_checkpoints(reference,output,by_id,config['reference_config_sha256'],revision['revision'])
            screening.atomic_json(receipt_path,receipt)
            print(json.dumps(receipt),flush=True)
        cached={path.stem for path in (output/'records').glob('*.json')}
        pending=[row for row in selected if row['image_id'] not in cached]
        completed=len(selected)-len(pending)
        print(f'Selected {len(selected):,}; cached {completed:,}; remaining {len(pending):,}',flush=True)
        run_id=uuid.uuid4().hex;(output/'runs').mkdir(exist_ok=True)
        session={'run_id':run_id,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
                 'gpu':torch.cuda.get_device_name(0),'started_with_cached':completed,
                 'new_images_saved':0,'max_runtime_minutes':args.max_runtime_minutes,
                 'engine_initialization_seconds':None,'stop_reason':None}
        try:
            if pending:
                from vllm import LLM,SamplingParams
                from vllm.sampling_params import StructuredOutputsParams
                print('Loading vLLM engine...',flush=True)
                startup=time.monotonic();engine=LLM(**engine_args)
                session['engine_initialization_seconds']=round(time.monotonic()-startup,3)
                params=SamplingParams(temperature=0.0,max_tokens=384,seed=args.seed,
                                      repetition_penalty=1.0,structured_outputs=StructuredOutputsParams(json=response_schema()))
                measured=time.monotonic()
                for start in range(0,len(pending),args.request_batch):
                    if args.max_runtime_minutes and time.monotonic()-entered>=args.max_runtime_minutes*60:
                        session['stop_reason']='time_budget_reached'
                        break
                    group=pending[start:start+args.request_batch]
                    requests=[{'prompt':prompt,'multi_modal_data':{'image':screening.load_image(raw,row)}} for row in group]
                    predictions=engine.generate(requests,params,use_tqdm=False)
                    if len(predictions)!=len(group):raise ValueError('Unexpected vLLM result count')
                    for row,prediction in zip(group,predictions):
                        completion=prediction.outputs[0];text=completion.text
                        record={'image_id':row['image_id'],'file_name':row['file_name'],'paper_id':row['paper_id'],
                                'backend':'vllm','mode':'structured_json','run_id':run_id,
                                'screening_model_revision':revision['revision'],'policy_version':screening.POLICY_VERSION,
                                'raw_response':text,'generated_tokens':len(completion.token_ids),
                                'finish_reason':completion.finish_reason}
                        try:
                            value=screening.parse_response(text);label,flags=screening.decision(value)
                            record.update(assessment=value,decision=label,flags=flags)
                        except (ValueError,TypeError,KeyError) as error:
                            record.update(decision='needs_review',flags=['invalid_model_response'],error=str(error))
                        screening.atomic_json(output/'records'/f'{row["image_id"]}.json',record)
                    session['new_images_saved']+=len(group)
                    progress={'screened_images':completed+session['new_images_saved'],'selected_images':len(selected),
                              'new_images_this_run':session['new_images_saved'],
                              'images_per_minute_this_run':round(session['new_images_saved']*60/(time.monotonic()-measured),2)}
                    screening.atomic_json(output/'progress.json',progress)
                    print(f'Total {progress["screened_images"]:,}/{len(selected):,}; '
                          f'new {session["new_images_saved"]:,}; {progress["images_per_minute_this_run"]:.1f} images/min',flush=True)
                    del requests,predictions
            if session['stop_reason'] is None:session['stop_reason']='all_selected_images_processed'
        except BaseException:
            session['stop_reason']='interrupted_or_error'
            raise
        finally:
            session['elapsed_seconds']=round(time.monotonic()-entered,3)
            screening.atomic_json(output/'runs'/f'{run_id}.json',session)
            print(json.dumps(export_results(output,selected,labels),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','model','reference','calibration-labels','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--start-index',type=int,default=0,help='Zero-based offset in deterministic screening order')
    parser.add_argument('--end-index',type=int,help='Exclusive end in deterministic screening order')
    parser.add_argument('--expected-count',type=int,default=80000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--request-batch',type=int,default=64)
    parser.add_argument('--max-num-seqs',type=int,default=32)
    parser.add_argument('--gpu-memory-utilization',type=float,default=0.85)
    parser.add_argument('--max-runtime-minutes',type=float,default=105)
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
