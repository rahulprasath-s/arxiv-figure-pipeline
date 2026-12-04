#!/usr/bin/env python3
"""Run the existing screening policy with larger batches and CUDA OOM fallback.

Uses the sibling screen_scientific_figures.py unchanged for inference/checkpoints.
Only one process may write to an output folder. Schedule after the current job.
Larger batches can change floating-point rounding; this does not change policy,
image resolution, prompt, or token limit. Speed must be measured on the GPU.
"""
import argparse
import gc
from pathlib import Path
import time

import screen_scientific_figures as screening


def adaptive_run(args, run, cuda, collect=gc.collect):
    minimum=args.min_batch_size
    if not 1<=minimum<=args.batch_size:
        raise ValueError('Require 1 <= min-batch-size <= batch-size')
    while True:
        print(f'Screening batch size: {args.batch_size}; minimum: {minimum}',flush=True)
        started=time.monotonic()
        try:
            result=run(args)
        except cuda.OutOfMemoryError:
            if args.batch_size<=minimum:
                raise
            smaller=max(minimum,args.batch_size//2)
            print(f'CUDA memory exhausted at batch {args.batch_size}. '
                  f'Retrying batch {smaller} from saved checkpoints.',flush=True)
        else:
            print(f'Screening call finished in {time.monotonic()-started:.1f}s.',flush=True)
            return result
        # Leave the exception handler before collecting: traceback frames can
        # otherwise retain the old model and GPU tensors during the retry.
        collect()
        cuda.empty_cache()
        args.batch_size=smaller


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','model','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--calibration-labels',type=Path)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--expected-count',type=int,default=80000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--min-batch-size',type=int,default=4)
    parser.add_argument('--response-attempts',type=int,default=2)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    import torch
    adaptive_run(args,screening.run,torch.cuda)


if __name__=='__main__':
    main()
