"""Build a portable, image-embedded Hugging Face dataset from the canonical export."""
from pathlib import Path
import collections,hashlib,io,json,re,shutil
from datasets import Dataset,Features,Image,Value
from PIL import Image as PILImage
R=Path(__file__).resolve().parent.parent
OUT=R/'hf-upload-datikz-codex-sol-2200-001';REPO='Uruva/DaTikZ-from-Codex-6.1-Sol'
SOURCE=R/'tikz-training-pairs-001-2200.jsonl'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return[json.loads(s)for s in p.read_text().splitlines()if s.strip()]
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 rr=read(SOURCE);assert len(rr)==len({r['image_id']for r in rr})==2200
 assert sorted(r['sample_number']for r in rr)==list(range(1,2201))
 OUT.mkdir(exist_ok=True);(OUT/'data').mkdir(exist_ok=True)
 legacy={m['image_id']:m for m in read(R/'nim-tikz-pilot100-001/manifest.jsonl')}
 manifests={b:({m['image_id']:m for m in read(R/b/'manifest.jsonl')}if(R/b/'manifest.jsonl').exists()else legacy)for b in{r['source_batch']for r in rr}}
 features=Features({'sample_number':Value('int32'),'image_id':Value('string'),'paper_id':Value('string'),'image':Image(),'description':Value('string'),'tikz_code':Value('string'),'rendered_image':Image(),'uncertainty':Value('string'),'source_batch':Value('string'),'authoring_method':Value('string'),'data_provenance':Value('string'),'semantic_cleanup_required':Value('bool'),'visual_review_status':Value('string'),'training_pair_accepted':Value('bool'),'training_selection_basis':Value('string'),'generator_label':Value('string'),'generator_label_verification':Value('string'),'code_sha256':Value('string'),'source_image_sha256':Value('string'),'render_sha256':Value('string'),'compile_status':Value('string')})
 counts=collections.Counter();records=[];repairs=0
 for j in range(0,len(rr),100):
  batch=[]
  for r in rr[j:j+100]:
   o=R/r['source_batch'];f=next((o/'items').glob(f"*-{r['image_id']}"));m=manifests[r['source_batch']][r['image_id']]
   original=R/r['image'];render=R/r['rendered_image']if r.get('rendered_image')else f/'compiled/render.png';repairs+=not bool(r.get('rendered_image'))
   assert(f/'figure.tex').read_text()==r['code']and(f/'description.txt').read_text().strip()==r['description']
   c=json.loads((f/'compiled/compile.json').read_text());assert c.get('status')in['rendered','success']
   codehash=hashlib.sha256(r['code'].encode()).hexdigest()
   if c.get('code_sha256'):assert c['code_sha256']==codehash
   for p in[original,render]:
    with PILImage.open(p)as im:im.verify()
   assert r['training_pair_accepted']is True
   assert not re.search(r'hf_[A-Za-z0-9]{25,}',r['description']+r['code'])
   method=r.get('authoring_method')or'not_recorded';counts[method]+=1
   obj=dict(sample_number=r['sample_number'],image_id=r['image_id'],paper_id=r.get('paper_id')or m.get('paper_id')or m.get('source_metadata',{}).get('paper_id'),image={'bytes':original.read_bytes(),'path':original.name},description=r['description'],tikz_code=r['code'],rendered_image={'bytes':render.read_bytes(),'path':original.stem+'-render.png'},uncertainty=r.get('uncertainty',''),source_batch=r['source_batch'],authoring_method=method,data_provenance=r.get('data_provenance')or'not_recorded',semantic_cleanup_required=r.get('semantic_cleanup_required'),visual_review_status=r.get('visual_review_status')or'not_recorded',training_pair_accepted=True,training_selection_basis='user_requested_all_codex_reconstructions_for_training',generator_label='Codex 6.1 Sol',generator_label_verification='User-selected UI label; backend model identity not independently verified',code_sha256=codehash,source_image_sha256=sha(original),render_sha256=sha(render),compile_status=c['status'])
   batch.append(obj);records.append({k:obj[k]for k in['sample_number','image_id','paper_id','source_batch','code_sha256','source_image_sha256','render_sha256']})
  p=OUT/'data'/f'train-{j//100:05d}-of-00022.parquet';Dataset.from_list(batch,features=features).to_parquet(p)
  print('Packed',j+100,flush=True)
 # Preserve visual sheets and portable compiled PDFs without thousands of remote files.
 import zipfile
 for b in sorted(manifests):
  dest=OUT/'review'/b;dest.mkdir(parents=True,exist_ok=True)
  for p in sorted((R/b/'comparisons').glob('sheet-*.jpg')):shutil.copyfile(p,dest/p.name)
  dest=OUT/'pdfs';dest.mkdir(exist_ok=True)
  with zipfile.ZipFile(dest/(b+'.zip'),'w',zipfile.ZIP_DEFLATED)as z:
   for r in rr:
    if r['source_batch']==b:
     p=next((R/b/'items').glob(f"*-{r['image_id']}/compiled/figure.pdf"));z.write(p,f"{r['sample_number']:04d}-{r['image_id']}.pdf")
 write(OUT/'metadata/sample-provenance.json',records)
 summary=dict(repo_id=REPO,visibility='private',records=2200,unique_image_ids=2200,original_images=2200,rendered_images=2200,compiled_pdfs=2200,comparison_sheets=440,parquet_shards=22,split='train',authoring_methods=dict(counts),resolved_legacy_render_paths=repairs,source_export=SOURCE.name,source_export_sha256=sha(SOURCE),generator_label='Codex 6.1 Sol',generator_label_verified=False,all_pairs_for_training=True,semantic_accuracy_established=False)
 write(OUT/'metadata/validation.json',summary)
 (OUT/'.gitattributes').write_text('*.parquet filter=lfs diff=lfs merge=lfs -text\n*.jpg filter=lfs diff=lfs merge=lfs -text\n*.zip filter=lfs diff=lfs merge=lfs -text\n')
 (OUT/'README.md').write_text('''---
pretty_name: DaTikZ from Codex 6.1 Sol
language:
- en
license: other
license_name: source-specific-rights
license_link: https://huggingface.co/datasets/Uruva/DaTikZ-from-Codex-6.1-Sol/blob/main/README.md#rights-and-provenance
task_categories:
- image-to-text
tags:
- tikz
- latex
- scientific-figures
- synthetic-data
- reconstruction
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
---

# DaTikZ from Codex 6.1 Sol

2,200 scientific-figure reconstruction examples with original images, generated descriptions, editable TikZ/PGFPlots code and rendered reconstructions. This is a private working training dataset. All examples are included for training by the dataset owner's explicit selection; quality notes remain annotations and do not filter examples.

## Contents and use

The `train` split contains all2,200 examples in22 Parquet shards. Both `image` and `rendered_image` are embedded image columns, so no local paths or separate image downloads are needed. `description` and `tikz_code` form the generated text/code pair. IDs, paper IDs, source batch, uncertainty notes, compilation status and content hashes accompany each example. `review/` contains440 five-figure comparison sheets; `pdfs/` contains batch archives of all2,200 compiled PDFs.

```python
from datasets import load_dataset

ds = load_dataset("Uruva/DaTikZ-from-Codex-6.1-Sol", split="train", token=True)
example = ds[0]
example["image"].save("original.png")
example["rendered_image"].save("reconstruction.png")
with open("figure.tex", "w") as f:
    f.write(example["tikz_code"])
print(example["description"])
```

TikZ documents generally use standalone, PGFPlots and standard TikZ libraries. Descriptions describe the reconstruction and may contain approximate coordinate arrays. They are generated supervision, not authoritative original captions or research data. Code compilation was checked locally; a matching render does not establish semantic or scientific accuracy.

## Generation and model attribution

These pairs were authored in Codex during iterative image inspection, native TikZ authoring, compilation and comparison. **“6.1 Sol” is the user-selected UI model label supplied by the dataset owner. Backend model identity was not independently verified.** The repository name records that attribution and is not an independently verified model-release claim.

Recorded construction methods:2,148 structured TikZ reconstructions,32 raster-vector-traced TikZ examples and20 early examples without an explicit method field. Method and review flags are preserved rather than normalized into a quality claim. The first100 examples had omitted render paths in the combined local export; packaging resolves their already-existing render files. No images or generated pairs are omitted.

## Quality and limitations

Many plots use visually estimated values or analytic visual surrogates. Point bins may encode occupied source pixels rather than original observations; matrix-cell colors are not recovered scalar arrays. Dense technical diagrams, formulas, circuits, molecular structures, mechanical assemblies and long workflows can be substantially simplified. Thumbnails or photographs may be represented as labeled schematic blocks. The32 vector-traced examples retain their recorded need for semantic reauthoring. All2200 pairs remain included by the owner's instruction.

Compilation checks verify syntax/renderability. Qualitative comparison notes are not a numerical fidelity score, independent scientific validation or confirmation of suitability for every downstream use. Some examples have recorded cleanup requirements and20 early examples lack explicit review flags. There is only a training split. Image-ID uniqueness is checked; paper-level independence, near-duplicate independence and benchmark decontamination have not been established. Make any downstream holdout by paper and inspect potential overlap.

## Rights and provenance

Original figures come from the owner's curated scientific-figure collection, including the private Hugging Face collection `Uruva/arxiv-scientific-figures-curated`. Per-example paper and image IDs support provenance. The source-pool revision for the additional downloaded pool was `dd1336309b79658664ae1777b2b100556d42fb26`; that revision is not asserted for every historical source batch.

No blanket license for original figures or the complete derived dataset is asserted. Source-specific rights have not been independently verified. This private working copy retains those source-specific rights and limitations. The repository is a reconstruction dataset, not original ground-truth TikZ extracted from the papers and not an official release of any separately published DaTikZ benchmark.

See `metadata/validation.json` for counts and packaging checks and `metadata/sample-provenance.json` for image/code/render hashes. No credentials or local absolute paths are included.
''')
 # Read every packed shard back and verify binary payload hashes and exact supervision.
 original_by_id={r['image_id']:r for r in rr};n=0
 import pyarrow.parquet as pq
 for p in sorted((OUT/'data').glob('*.parquet')):
  for d in pq.read_table(p).to_pylist():
   r=original_by_id[d['image_id']];assert d['description']==r['description']and d['tikz_code']==r['code']
   for key,hashkey in[('image','source_image_sha256'),('rendered_image','render_sha256')]:assert hashlib.sha256(d[key]['bytes']).hexdigest()==d[hashkey]
   n+=1
 assert n==2200
 files=[dict(path=str(p.relative_to(OUT)),size=p.stat().st_size,sha256=sha(p))for p in sorted(OUT.rglob('*'))if p.is_file()and p.name!='files.json']
 write(OUT/'metadata/files.json',files)
 print(json.dumps(summary,indent=2));print('Upload payload MiB:',round(sum(f['size']for f in files)/1024**2,1))
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workspace',type=Path,default=R,help='Workspace containing the canonical 2200-pair export and source batch folders');args=parser.parse_args();R=args.workspace.resolve();OUT=R/'hf-upload-datikz-codex-sol-2200-001';SOURCE=R/'tikz-training-pairs-001-2200.jsonl';main()
