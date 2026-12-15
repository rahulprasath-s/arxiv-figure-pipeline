# DaTikZ from Codex 6.1 Sol

Private dataset: [Uruva/DaTikZ-from-Codex-6.1-Sol](https://huggingface.co/datasets/Uruva/DaTikZ-from-Codex-6.1-Sol).

The dataset packages the canonical local examples 1–2200 as 22 Parquet training shards. Each row includes the original image, generated description, editable TikZ code, rendered image, provenance and quality notes. Both images are embedded, so no local path is needed when loading from the Hub. Batch PDF archives and 440 five-figure comparison sheets are also included.

All 2200 pairs are selected for training by explicit owner instruction. Quality flags do not exclude examples. Recorded authoring methods include 2148 structured TikZ reconstructions, 32 vector-traced examples requiring semantic reauthoring and 20 early examples without a recorded method. Scientific arrays, fine diagram details and code fidelity are often approximate. Compilation is a renderability check, not a semantic-accuracy score.

“6.1 Sol” is the owner-reported UI selection; backend identity was not independently verified. Source-specific figure rights remain unresolved. The dataset remains private and does not assert a blanket figure license or an official benchmark release.

## Load

```python
from datasets import load_dataset
train = load_dataset("Uruva/DaTikZ-from-Codex-6.1-Sol", split="train", token=True)
original = train[0]["image"]
render = train[0]["rendered_image"]
description = train[0]["description"]
code = train[0]["tikz_code"]
```

Only a training split is supplied. Image-ID uniqueness is checked; paper-level and near-duplicate independence have not been established. Construct independent evaluation splits separately.

## Repackage and upload

The full working dataset stays outside this Git checkout. Use a workspace containing `tikz-training-pairs-001-2200.jsonl`, its source batch directories and the legacy 100-image manifest.

```sh
python scripts/pack_sol_dataset.py --workspace /path/to/workspace
python scripts/upload_sol_dataset.py --workspace /path/to/workspace --standard
```

The packer verifies image decoding, matching local text/code, compilation status, render hashes where recorded and every packed binary image on read-back. The first 100 records' omitted render references are resolved from existing compiled files. The uploader creates the fixed private repository, refuses an unrelated existing repository or public visibility, uploads in four resumable stages and checks every remote file size plus LFS SHA256 or Git blob hash. It saves a revision receipt in the working workspace. Credentials are read by huggingface_hub and are never copied into the upload payload.

The packaging environment used datasets 5.2.0, huggingface_hub 2.5.0, pyarrow 26.0.1, Pillow 13.0.0 and hf-xet 1.8.0. These are recorded versions, not a portable dependency lock.

## Local continuation batches

This checkout also includes the generated [2001–2100](../experiments/codex-tikz-batch2001-2100-001/README.md) and [2101–2200](../experiments/codex-tikz-batch2101-2200-001/README.md) batches: 200 pairs, 200 renders and 40 sheets. Per-batch validation and review notes accompany the artifacts. The combined 2200-example export remains in the external workspace and Hugging Face dataset.

The initial Xet pipeline stopped making progress before committing its shard group. A standard HTTP/LFS probe committed the first shard successfully; the continuation uses `--standard`. Existing uploaded content is reused.

The transfer worker was subsequently found waiting on shared locks during multi-worker uploads. The uploader now disables progress bars and uses one worker with small explicit commits, preserving content-hash reuse and remote verification.

To bypass threaded hashing as well as threaded transfers, hashes are computed on the calling thread, each LFS file is preuploaded separately, and the prepared operations are committed in groups of20. The uploader records progress per file and checks the final remote contents.

## Verified publication

Uploaded privately at revision `3cbc4907092d3312b50331433b29b4ea46594711`. All491 remote files matched their staged sizes and LFS SHA256 or Git blob hashes. See [the publication receipt](sol-dataset-publication-receipt.json). The Hub required an absolute HTTPS license link; the published card and packaging script include that correction.
