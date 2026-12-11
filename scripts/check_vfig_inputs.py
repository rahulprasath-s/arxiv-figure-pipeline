#!/usr/bin/env python3
"""Check VFIG model files and the same five original figure inputs offline."""
import argparse
import os
from pathlib import Path
from vfig_inputs import preflight


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'manifest', 'raw'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    identity, rows, _, _ = preflight(args.model, args.manifest, args.raw)
    print(identity)
    print('Preflight passed. No weights loaded, outputs written or previous versions changed.')
