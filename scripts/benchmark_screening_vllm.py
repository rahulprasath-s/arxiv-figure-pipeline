#!/usr/bin/env python3
"""Isolated vLLM throughput/label benchmark; reads existing checkpoints only.

Runs unconstrained and schema-constrained JSON modes in one GPU allocation.
Does not import benchmark labels into the production checkpoint directory.
"""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import time

import screen_scientific_figures as screening


def response_schema():
    properties={
        'category':{'type':'string','enum':sorted(screening.CATEGORIES)},
        'has_photograph':{'type':'boolean'},'has_human_photograph':{'type':'boolean'},
        'has_screenshot':{'type':'boolean'},'has_rendered_scene':{'type':'boolean'},
        'panel_layout':{'type':'string','enum':['single','multiple','uncertain']},
        'text_readability':{'type':'string','enum':['readable','partly_readable','unreadable','no_text','uncertain']},
        'content_summary':{'type':'string','minLength':1,'maxLength':1500}}
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}


def ensure_separate(output,raw,model,reference):
    if any(output.is_relative_to(path) for path in (raw,model,reference)):
        raise ValueError('Benchmark output must be outside raw data, models and production checkpoints')


def validate_reference(config,metadata_hash,labels_hash,revision):
    expected={'model_id':screening.MODEL_ID,'revision':revision,
              'manifest_sha256':metadata_hash,'calibration_labels_sha256':labels_hash,
              'prompt':screening.PROMPT,'policy_version':screening.POLICY_VERSION,
              'min_pixels':256*28*28,'max_pixels':1024*28*28,
              'generation':{'do_sample':False,'max_new_tokens':384}}
    differences=[key for key,value in expected.items() if config.get(key)!=value]
    if differences:
        raise ValueError('Reference model/input/policy settings differ: '+', '.join(differences))


def summarize_records(records,labels):
    agreement=Counter();manual=Counter();counts=Counter()
    for row in records:
        counts[row['decision']]+=1
        if row.get('reference_decision'):
            agreement[f'{row["reference_decision"]}->{row["decision"]}']+=1
        if row['image_id'] in labels:
            manual[f'{labels[row["image_id"]]}->{row["decision"]}']+=1
    compared=sum(agreement.values())
    equal=sum(value for key,value in agreement.items() if len(set(key.split('->')))==1)
    return {'images':len(records),'decisions':dict(counts),
            'invalid_responses':sum('invalid_model_response' in row['flags'] for row in records),
            'token_limit_reached':sum(row['finish_reason']=='length' for row in records),
            'reference_compared':compared,'reference_decision_agreement':equal/compared if compared else None,
            'reference_comparison':dict(agreement),'manual_label_comparison':dict(manual)}


def run(args):
    from transformers import AutoProcessor
    raw,model,reference,output=map(lambda p:p.resolve(),(args.raw,args.model,args.reference,args.output))
    ensure_separate(output,raw,model,reference)
    if args.samples<1 or args.request_batch<1 or args.max_num_seqs<1 or not 0<args.gpu_memory_utilization<1:
        raise ValueError('Invalid sample count, batch size, sequence count or memory fraction')
    payload=(raw/'images/metadata.jsonl').read_bytes()
    metadata=[json.loads(line) for line in payload.splitlines() if line.strip()]
    if len(metadata)!=args.expected_count:
        raise ValueError('Unexpected metadata count')
    label_bytes=args.calibration_labels.read_bytes()
    labels={}
    for row in map(json.loads,label_bytes.splitlines()):
        if row['image_id'] in labels or row['decision'] not in {'keep','exclude'}:
            raise ValueError('Expected unique manual keep/exclude labels')
        labels[row['image_id']]=row['decision']
    revision=json.loads((model.parent/'Qwen2.5-VL-7B-Instruct.revision.json').read_text())
    if revision.get('model_id')!=screening.MODEL_ID or not re.fullmatch(r'[0-9a-f]{40}',str(revision.get('revision',''))):
        raise ValueError('Invalid pinned model revision')
    config_path=reference/'run_config.json'
    config_bytes=config_path.read_bytes();reference_config=json.loads(config_bytes)
    validate_reference(reference_config,screening.sha256(payload),screening.sha256(label_bytes),revision['revision'])
    selected=screening.select_rows(metadata,args.samples,args.seed,labels)
    snapshots={}
    for row in selected:
        path=reference/'records'/f'{row["image_id"]}.json'
        if path.is_file():
            saved=json.loads(path.read_text())
            if saved['image_id']!=row['image_id'] or saved['screening_model_revision']!=revision['revision']:
                raise ValueError('Reference checkpoint identity/revision mismatch')
            snapshots[row['image_id']]=saved
    processor=AutoProcessor.from_pretrained(model,backend='torchvision',
                                           min_pixels=256*28*28,max_pixels=1024*28*28,local_files_only=True)
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':screening.PROMPT}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    if args.check_only:
        images=[screening.load_image(raw,row) for row in selected[:2]]
        inputs=processor(text=[prompt]*len(images),images=images,padding=True,return_tensors='pt')
        print('Packages:',{name:version(name) for name in ('vllm','torch','transformers')})
        print('Benchmark images:',len(selected),'; existing reference records:',len(snapshots))
        print('Processor shapes:',{key:tuple(value.shape) for key,value in inputs.items()})
        print('Preflight passed. No weights loaded, no output files written, no production checkpoints modified.')
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Run the benchmark inside a BF16-capable GPU allocation')
    if output.exists():
        raise FileExistsError('Use a new benchmark output folder; production checkpoints are never overwritten')
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD','spawn')
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    output.mkdir(parents=True,exist_ok=False)
    (output/'reference_snapshot.jsonl').write_text(''.join(json.dumps(snapshots[key])+'\n' for key in sorted(snapshots)),encoding='utf-8')
    (output/'sample_manifest.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in selected),encoding='utf-8')
    engine_args={'model':str(model),'tokenizer':str(model),'dtype':'bfloat16',
                 'trust_remote_code':False,'tensor_parallel_size':1,
                 'gpu_memory_utilization':args.gpu_memory_utilization,'max_model_len':4096,
                 'max_num_seqs':args.max_num_seqs,'max_num_batched_tokens':8192,
                 'limit_mm_per_prompt':{'image':1},
                 'mm_processor_kwargs':{'min_pixels':256*28*28,'max_pixels':1024*28*28,'backend':'torchvision'},
                 'enable_prefix_caching':False,'mm_processor_cache_gb':0,
                 'seed':args.seed,'generation_config':'vllm','disable_log_stats':True}
    benchmark_config={'model_id':screening.MODEL_ID,'revision':revision['revision'],
                      'reference_config_sha256':screening.sha256(config_bytes),
                      'metadata_sha256':screening.sha256(payload),'manual_labels_sha256':screening.sha256(label_bytes),
                      'engine_args':engine_args,'request_batch':args.request_batch,'samples':len(selected),
                      'prompt':screening.PROMPT,'schema':response_schema(),
                      'gpu':torch.cuda.get_device_name(0),
                      'packages':{name:version(name) for name in ('vllm','torch','transformers','Pillow')},
                      'note':'Backend/library changes and schema constraints may change labels; this is not an accuracy-equivalent checkpoint migration.'}
    screening.atomic_json(output/'run_config.json',benchmark_config)
    print('GPU:',benchmark_config['gpu'],'; building isolated vLLM engine...',flush=True)
    startup=time.monotonic();engine=LLM(**engine_args);startup=time.monotonic()-startup
    summary={'gpu':benchmark_config['gpu'],'model_revision':revision['revision'],
             'engine_initialization_seconds':round(startup,3),'modes':{},'production_checkpoints_modified':0,
             'note':'Reference label agreement is not accuracy. Compare throughput on the same GPU type. '
                    'Mode timings exclude engine initialization and each mode warm-up; include image reads, validation and output writes.'}
    for mode in ('unconstrained','structured_json'):
        folder=output/mode;(folder/'records').mkdir(parents=True)
        structured=StructuredOutputsParams(json=response_schema()) if mode=='structured_json' else None
        sampling=SamplingParams(temperature=0.0,max_tokens=384,seed=args.seed,
                                repetition_penalty=1.0,structured_outputs=structured)
        def requests(group):
            return [{'prompt':prompt,'multi_modal_data':{'image':screening.load_image(raw,row)}} for row in group]
        warm=time.monotonic()
        engine.generate(requests(selected[:2]),sampling,use_tqdm=False)
        warm=time.monotonic()-warm
        print(f'{mode}: warm-up {warm:.1f}s; measuring {len(selected)} images...',flush=True)
        records=[];generation_seconds=0.0;started=time.monotonic()
        for start in range(0,len(selected),args.request_batch):
            group=selected[start:start+args.request_batch]
            inputs=requests(group)
            generated_at=time.monotonic();results=engine.generate(inputs,sampling,use_tqdm=False)
            generation_seconds+=time.monotonic()-generated_at
            if len(results)!=len(group):
                raise ValueError('Unexpected result count from vLLM')
            for row,result in zip(group,results):
                completion=result.outputs[0];text=completion.text
                record={'image_id':row['image_id'],'file_name':row['file_name'],'paper_id':row['paper_id'],
                        'raw_response':text,'generated_tokens':len(completion.token_ids),
                        'finish_reason':completion.finish_reason,'backend':'vllm','mode':mode,
                        'screening_model_revision':revision['revision'],'policy_version':screening.POLICY_VERSION,
                        'reference_decision':snapshots.get(row['image_id'],{}).get('decision')}
                try:
                    assessment=screening.parse_response(text)
                    label,flags=screening.decision(assessment)
                    record.update(assessment=assessment,decision=label,flags=flags)
                except (ValueError,TypeError,KeyError) as error:
                    record.update(decision='needs_review',flags=['invalid_model_response'],error=str(error))
                screening.atomic_json(folder/'records'/f'{row["image_id"]}.json',record)
                records.append(record)
            del inputs,results
            print(f'{mode}: {len(records)}/{len(selected)}; elapsed {time.monotonic()-started:.1f}s',flush=True)
        elapsed=time.monotonic()-started
        mode_summary=summarize_records(records,labels)
        mode_summary.update(warmup_seconds=round(warm,3),screening_seconds=round(elapsed,3),
                            generation_call_seconds=round(generation_seconds,3),
                            images_per_minute=round(len(records)*60/elapsed,2))
        (folder/'screening.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records),encoding='utf-8')
        screening.atomic_json(folder/'summary.json',mode_summary)
        summary['modes'][mode]=mode_summary
        screening.atomic_json(output/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','model','reference','calibration-labels','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--samples',type=int,default=200)
    parser.add_argument('--expected-count',type=int,default=80000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--request-batch',type=int,default=64)
    parser.add_argument('--max-num-seqs',type=int,default=32)
    parser.add_argument('--gpu-memory-utilization',type=float,default=0.85)
    parser.add_argument('--check-only',action='store_true')
    run(parser.parse_args())
