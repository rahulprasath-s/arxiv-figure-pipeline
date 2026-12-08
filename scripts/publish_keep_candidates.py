#!/usr/bin/env python3
"""Publish the reviewed keep manifest to a separate private HF dataset.

Read-only source inputs; remote copies pinned to the original dataset commit.
Resume skips only objects whose remote sizes and hashes already match.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import time
import fcntl

SOURCE = 'Uruva/arxiv-scientific-figures-no-tikz'
SOURCE_REVISION = 'e0ffa84c28c729f5bdcbefed617de6748c55f33d'
DESTINATION = 'Uruva/arxiv-scientific-figures-curated'
COUNT = 61215


def digest(path):
    size=path.stat().st_size
    sha=hashlib.sha256();git=hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            sha.update(chunk);git.update(chunk)
    return {'size':size,'sha256':sha.hexdigest(),'git_sha1':git.hexdigest()}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items() if k not in {'image_path','path','mtime_ns'}}
    if isinstance(value,list):return [clean(v) for v in value]
    return value


def safe_name(name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:
        raise ValueError('Unsafe relative image path')
    return p.as_posix()


def matches(remote, expected):
    if remote.size!=expected['size']:return False
    if remote.lfs:return remote.lfs.sha256==expected['sha256']
    return expected.get('git_sha1')==remote.blob_id


def verify_tree(remote, expected):
    if set(remote) != set(expected):
        raise ValueError('Destination file set differs from planned keep-only dataset')
    for path, wanted in expected.items():
        if not matches(remote[path], wanted):
            raise ValueError('Remote size/hash mismatch: '+path)


def validate_work(root, work):
    protected = [root.resolve()/'raw', root.resolve()/'outputs']
    work = work.resolve()
    if any(work.is_relative_to(p) or p.is_relative_to(work) for p in protected):
        raise ValueError('Publication workspace must be separate from raw data and curation outputs')


def retry(call):
    for attempt in range(6):
        try:return call()
        except Exception as exc:
            status=getattr(getattr(exc,'response',None),'status_code',None)
            if status not in {429,500,502,503,504} or attempt==5:raise
            delay=min(30*(attempt+1),120)
            print(f'Transient HTTP {status}; retrying in {delay}s',flush=True)
            time.sleep(delay)


def publish(root, work):
    from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationCopy, RepoFile
    api=HfApi()
    if api.whoami()['name']!='Uruva':raise ValueError('Unexpected authenticated HF user')
    source=api.dataset_info(SOURCE)
    if source.sha!=SOURCE_REVISION:raise ValueError('Original source revision differs; review before publishing')
    curated=root/'outputs/suitability-curated-002'
    manifest=curated/'keep_candidate.jsonl'
    fingerprint=root/'outputs/fingerprints/fingerprints.jsonl'
    raw_metadata=root/'raw/images/metadata.jsonl'
    source_files=[manifest,curated/'summary.json',fingerprint,raw_metadata]
    prior={str(p):digest(p)['sha256'] for p in source_files}
    rows=[json.loads(line) for line in manifest.open() if line.strip()]
    if len(rows)!=COUNT or len({r['image_id'] for r in rows})!=COUNT:
        raise ValueError('Expected exactly 61,215 distinct keep candidates')
    if any(r['decision']!='keep_candidate' for r in rows):raise ValueError('Non-keep in manifest')
    fingerprints={r['image_id']:r for r in (json.loads(l) for l in fingerprint.open() if l.strip())}
    copies=[];expected={};metadata=[];inventory=[];crop=None;stats=Counter()
    raw_root=(root/'raw/images').resolve();crop_root=(root/'outputs/derived-crops-001/images').resolve()
    for row in rows:
        origin=row['image_origin'];stats[origin]+=1
        relative=safe_name(row['file_name']);remote='images/'+relative
        if remote in expected:raise ValueError('Duplicate image filename')
        local=Path(row['image_path']).resolve()
        allowed=raw_root if origin=='raw' else crop_root
        if origin not in {'raw','derived_crop'} or not local.is_relative_to(allowed) or not local.is_file():
            raise ValueError('Missing source or unexpected image root')
        if origin=='raw':
            fp=fingerprints[row['image_id']]
            if fp['status']!='valid' or fp['file_name']!=relative or local.stat().st_size!=fp['size']:
                raise ValueError('Fingerprint differs from raw source')
            expected[remote]={'size':fp['size'],'sha256':fp['file_sha256']}
            copies.append(remote)
        else:
            if crop is not None:raise ValueError('Expected one derived crop')
            crop=(remote,local);expected[remote]=digest(local)
        item=clean(row)
        item['file_name']=relative
        item['training_pair_accepted']=False
        metadata.append(item)
        inventory.append(dict(path=remote,image_id=row['image_id'],**expected[remote]))
    if stats!={'raw':61214,'derived_crop':1}:raise ValueError('Unexpected raw/crop counts')
    stage=work/'package';stage.mkdir(parents=True,exist_ok=True)
    (stage/'images').mkdir(exist_ok=True);(stage/'provenance').mkdir(exist_ok=True)
    config={'source_repo':SOURCE,'source_revision':SOURCE_REVISION,'destination':DESTINATION,
            'keep_manifest_sha256':prior[str(manifest)],'images':COUNT,'origins':dict(stats)}
    config_path=work/'publication-config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError('Existing publication settings differ')
    config_path.write_text(json.dumps(config,indent=2))
    (stage/'images/metadata.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in metadata))
    (stage/'provenance/image_checksums.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in inventory))
    summary=clean(json.loads((curated/'summary.json').read_text()))
    summary.update(published_images=COUNT,published_origins=dict(stats),source_dataset=SOURCE,
                   source_dataset_revision=SOURCE_REVISION,keep_manifest_sha256=prior[str(manifest)],
                   publication_status='keep_candidates_only_not_certified_clean',accepted_training_pairs=0)
    (stage/'provenance/curation_summary.json').write_text(json.dumps(summary,indent=2))
    (stage/'.gitattributes').write_text('*.png filter=lfs diff=lfs merge=lfs -text\n*.jsonl filter=lfs diff=lfs merge=lfs -text\n')
    (stage/'README.md').write_text('''---
pretty_name: arXiv Scientific Figures - Curated Keep Candidates
language:
- en
tags:
- scientific-figures
- tikz
- image-to-code
- curated-candidates
configs:
- config_name: default
  data_dir: images
---
# arXiv scientific figures: curated keep candidates

This private dataset contains **61,215 images** selected from the 80,000-image
collection: 61,214 original images and one reviewed chart-only crop. The mixed
content parent of the crop is excluded. No exclude-candidate or needs-review
image is included in this repository.

These are screening keep candidates, not a fully certified clean dataset.
Automated Qwen screening and reviewed manual overrides were applied. Some
unsuitable images and near duplicates may remain. Only reviewed duplicate
exclusions were applied; the full near-duplicate candidate set is unresolved.
Images are not accepted synthetic training pairs. No generated TikZ is included.
Absence of TikZ indicators in scanned sources does not prove that no TikZ exists.

## Layout and use

`images/<prefix>/<image_id>.png` holds the selected image files, and
`images/metadata.jsonl` has one record per image. Its relative `file_name` field
is compatible with ImageFolder. `provenance/image_checksums.jsonl` records file
sizes and SHA256 hashes. `provenance/curation_summary.json` describes the source
revision and selection. Local absolute filesystem paths are omitted.

```python
from datasets import load_dataset
figures = load_dataset("Uruva/arxiv-scientific-figures-curated",
                       data_dir="images", split="train", token=True)
```

Source: https://huggingface.co/datasets/Uruva/arxiv-scientific-figures-no-tikz
Pinned source revision: `e0ffa84c28c729f5bdcbefed617de6748c55f33d`.
Raw images retain original paper provenance and captions where available. The
reviewed crop has its own identity and requires a crop-specific description.
Original paper/figure rights apply. No blanket redistribution license is inferred;
license URLs may be unavailable and should be checked for downstream use.

The original repository and local collection are retained unchanged.
''')
    small={p.relative_to(stage).as_posix():p for p in stage.rglob('*') if p.is_file()}
    for path,local in small.items():expected[path]=digest(local)
    print('Prepared publication:',json.dumps(config),flush=True)
    print('Listing pinned source objects for hash validation...',flush=True)
    source_tree={e.path:e for e in api.list_repo_tree(SOURCE,repo_type='dataset',revision=SOURCE_REVISION,recursive=True) if isinstance(e,RepoFile)}
    for path in copies:
        if path not in source_tree or not source_tree[path].lfs or not matches(source_tree[path],expected[path]):
            raise ValueError('Remote original does not match verified fingerprint: '+path)
    print('Validated all 61,214 source image sizes and hashes against saved fingerprints.',flush=True)
    api.create_repo(DESTINATION,repo_type='dataset',private=True,exist_ok=True)
    info=api.dataset_info(DESTINATION)
    if not info.private:raise ValueError('Destination must be private')
    existing={e.path:e for e in api.list_repo_tree(DESTINATION,repo_type='dataset',revision=info.sha,recursive=True) if isinstance(e,RepoFile)}
    unexpected=set(existing)-set(expected)
    if unexpected:raise ValueError('Unexpected destination files: '+str(sorted(unexpected)[:10]))
    for path in set(existing)&set(copies):
        if not matches(existing[path],expected[path]):raise ValueError('Existing destination image mismatch: '+path)
    operations=[CommitOperationAdd(path_in_repo=p,path_or_fileobj=str(local)) for p,local in small.items()
                if p not in existing or not matches(existing[p],expected[p])]
    crop_path,crop_local=crop
    if crop_path not in existing or not matches(existing[crop_path],expected[crop_path]):
        operations.append(CommitOperationAdd(path_in_repo=crop_path,path_or_fileobj=str(crop_local)))
    if operations:
        commit=retry(lambda:api.create_commit(DESTINATION,repo_type='dataset',operations=operations,
                      parent_commit=info.sha,commit_message='Add keep-only metadata, provenance and reviewed chart crop'))
        revision=commit.oid
    else:revision=info.sha
    pending=[p for p in sorted(copies) if p not in existing]
    print(f'Images already copied: {len(copies)-len(pending):,}; pending: {len(pending):,}',flush=True)
    for start in range(0,len(pending),500):
        batch=pending[start:start+500]
        # Construct fresh operations on each attempt; the hub client mutates copy state.
        def commit_batch():
            ops=[CommitOperationCopy(src_path_in_repo=p,path_in_repo=p,src_revision=SOURCE_REVISION,
                                     src_repo_id=SOURCE,src_repo_type='dataset') for p in batch]
            return api.create_commit(DESTINATION,repo_type='dataset',operations=ops,parent_commit=revision,
                                     commit_message=f'Copy selected scientific figures {start+1:,}-{start+len(batch):,}')
        commit=retry(commit_batch);revision=commit.oid
        (work/'progress.json').write_text(json.dumps({'revision':revision,'copied_raw_images':len(copies)-len(pending)+start+len(batch),'expected_raw_images':len(copies)},indent=2))
        print(f'Copied {len(copies)-len(pending)+start+len(batch):,}/{len(copies):,} raw images',flush=True)
    print('Verifying complete destination tree at',revision,flush=True)
    remote={e.path:e for e in api.list_repo_tree(DESTINATION,repo_type='dataset',revision=revision,recursive=True) if isinstance(e,RepoFile)}
    verify_tree(remote,expected)
    for i,(path,wanted) in enumerate(expected.items(),1):
        if i%10000==0:print(f'Verified {i:,}/{len(expected):,} files',flush=True)
    if sum(p.endswith('.png') for p in remote)!=COUNT:raise ValueError('Wrong image count')
    final=api.dataset_info(DESTINATION)
    if not final.private or final.sha!=revision:raise ValueError('Destination privacy or revision changed')
    if api.dataset_info(SOURCE).sha!=SOURCE_REVISION:raise ValueError('Original repository revision changed externally')
    for p,h in prior.items():
        if digest(Path(p))['sha256']!=h:raise ValueError('Local source changed: '+p)
    if digest(crop_local)['sha256']!=expected[crop_path]['sha256']:raise ValueError('Local crop changed')
    receipt={'status':'verified','repo_id':DESTINATION,'private':True,'revision':revision,
             'images':COUNT,'verified_files':len(expected),'verified_image_bytes':sum(expected[p]['size'] for p in expected if p.endswith('.png')),
             'source_repo':SOURCE,'source_revision_unchanged':SOURCE_REVISION,
             'local_source_metadata_unchanged':True,'local_images_deleted':0,
             'verification':'Exact file set plus every file size and LFS SHA256 or Git blob SHA1',
             'curation_status':'keep_candidates_not_certified_clean','training_pairs_accepted':0}
    (work/'verification.json').write_text(json.dumps(receipt,indent=2))
    print('SUCCESS',json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    args=parser.parse_args();validate_work(args.root,args.work)
    args.work.mkdir(parents=True,exist_ok=True)
    with (args.work/'.publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish(args.root.resolve(),args.work.resolve())
