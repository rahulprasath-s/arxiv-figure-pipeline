#!/usr/bin/env python3
"""Download VFIG-8B into a new directory at one immutable Hub revision."""
import argparse
from pathlib import Path
from vfig_inputs import MODEL_ID, outside_repository


def run(args):
    from huggingface_hub import HfApi, snapshot_download
    target = outside_repository(args.model)
    if target.exists():
        raise ValueError('Model directory already exists; existing models are never overwritten')
    revision = HfApi().model_info(MODEL_ID).sha
    target.mkdir(parents=True, exist_ok=False)
    (target / 'download_revision.txt').write_text(revision + '\n')
    print(f'Downloading {MODEL_ID} at {revision}', flush=True)
    snapshot_download(repo_id=MODEL_ID, revision=revision, local_dir=str(target),
                      allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', 'README.md'])
    print('Download finished. Run the separate preflight; no weights loaded.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    run(parser.parse_args())
