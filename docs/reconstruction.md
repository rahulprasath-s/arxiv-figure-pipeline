# EdiTikZ reconstruction pilot

These standalone scripts preserve the 20-image development experiment. They do
not implement bulk teacher-data acceptance or TikZilla fine-tuning. The staged
plan is in `configs/reconstruction-workflow.json`.

Use a separate environment with torch 2.7.1, matching torchvision 0.22.1,
Transformers 5.3.0, Accelerate 1.12.0 and Pillow. Match the PyTorch CUDA build to
the allocated GPU. The pilot models are downloaded separately and pinned locally;
model weights and generated artifacts are not stored in this repository.

`run_editikz_pilot.py` runs the 4B baseline;
`run_editikz_9b_pilot.py` runs the selected 9B teacher. The latter requires an
adjacent `EdiTikZ-9B.revision.json` pin file and supports CPU preflight:

```bash
python scripts/run_editikz_9b_pilot.py \
  --manifest /path/to/pilot-001/pilot_manifest.jsonl \
  --raw /path/to/arxiv-curation/raw --model /path/to/models/EdiTikZ-9B \
  --output /path/to/pilot-001/editikz-9b --limit 20 --check-only
```

Remove `--check-only` inside a GPU allocation to generate code. Input image hashes,
model revision and generation settings are checked. Compatible completed artifacts
are reused. The task is `<TASK_RECONSTRUCTION>`, with a square 448-pixel image,
seeded sampling and a 4,096-token output budget. Truncated outputs remain recorded.

For compilation, install Tectonic plus Poppler's `pdftoppm` and `pdfinfo`. The
compiler preserves generated code and invokes Tectonic in untrusted mode with a
timeout. A first run may need network access for TeX packages; `--cached-only`
restricts subsequent runs to cached packages.

```bash
python scripts/compile_editikz_pilot.py --pilot /path/to/tikz-reconstruction/pilot-001 --model editikz-4b
python scripts/compile_editikz_pilot.py --pilot /path/to/tikz-reconstruction/pilot-001 --model editikz-9b
python scripts/compare_editikz_models.py --pilot /path/to/tikz-reconstruction/pilot-001
```

The pilot compiler currently expects the original workspace layout: beside
`tikz-reconstruction/`, `arxiv-curation/review-sample/images.jsonl` and its images
must be available. Pilot manifest rows identify the original review number.
Inference itself uses the supplied `--raw` path. Comparison requires matching
input hashes/settings and both completed compilation result sets.

The recorded 4B baseline compiled 12/20 unchanged outputs, with two truncated;
9B compiled 13/20, with four truncated. These development results do not prove
scientific correctness. Review labels, numerical values, topology and geometry
against the original. Generated code is a synthetic label, not ground truth.
Only accepted, rendered, content-checked pairs should enter future training.

## Curated 100-image continuation

`scripts/run_editikz_curated.py` is a separate standalone runner; the original
20-image baselines remain unchanged. Its `--select-only` mode selects 100 keep
candidates deterministically with seed 42, one per paper and known duplicate
component, excluding papers and duplicate components represented in the previous
pilot. This sampling constraint does not certify the full dataset as deduplicated.
It records candidate-manifest, duplicate-pair and previous-pilot hashes. The sample
is development data, not a held-out evaluation benchmark.

Selection requires `--candidates`, `--duplicate-pairs`, `--exclude-manifest`,
`--manifest`, `--raw`, `--model`, and `--output`. Use `--derived` for the separate
reviewed-crop dataset root (containing `images/`). `--sample-size` defaults to 100.
The model and output arguments identify the next stage; selection imports no
model libraries, loads no weights and copies no images.

Rerun with the same manifest, raw/derived/model/output paths and `--check-only`
to verify every original pixel hash and processor input. Then omit `--check-only`
inside a GPU allocation. Reconstruction uses the same explicit
`<TASK_RECONSTRUCTION>` prompt, 448-pixel bicubic preprocessing, sampling parameters
and 4,096-token budget as the 9B baseline. This stage uses the existing Transformers
environment, not the separate screening vLLM environment.

Each completed generation is checkpointed with artifact hashes. A writer lock
prevents concurrent runs in the same folder. Configuration changes require a new
output. The default 105-minute soft budget stops between images and exports
partial results; rerun the same command in a later allocation to resume. Exports
also run after a Python exception, although abrupt scheduler termination can leave
the exported summary stale; individual checkpoints remain available. Compilation
and scientific-content checks are subsequent stages; the original 20-image-only
compiler must be adapted before using it on this 100-image sample.

## Isolated vLLM reconstruction benchmark

`scripts/benchmark_editikz_vllm.py` imports `run_editikz_curated.py`; keep both
scripts together. It uses the separate vLLM 0.25 environment already used for
screening, with the local pinned EdiTikZ-9B checkpoint. It does not import outputs
into the Transformers baseline or alter that baseline's checkpoints.

The default 16 figures are sampled from verified completed baseline generations,
balancing previously truncated and non-truncated cases when available. Thus this
is a diagnostic speed/quality sample, not an estimate of dataset-wide acceptance.
`--check-only` verifies model revision, baseline task/budget, image hashes and
processor tokenization without GPU inference or output writes. The processor uses
`use_fast=False`: globally passing `backend="pil"` also selects a video backend
that is unavailable in this installed Transformers version.

The GPU run generates the same figures sequentially and in batches of eight on
one allocation, with prefix/multimodal caches disabled and warm-ups measured
separately. It preserves the reconstruction task, 448-pixel bicubic inputs,
4,096-token budget and per-image sampling seeds. Backend/library changes can still
change text; compilation and visual review must compare results before migration.
The 8,192-token context includes both input and output tokens. Context must not be
set equal to the output budget alone.

`configs/benchmark-editikz-vllm.sbatch` records the Alex environment setup. Export
`ARXIV_WORKSPACE` when submitting and set a writable log path with `sbatch --output`.
All outputs go to a new `pilot-100/vllm-benchmark-001` directory, which the script
refuses to overwrite. Compare sequential/batched timings and output token rates
on that GPU. Saved Transformers timings are context only because their hardware
and library stack may differ. Startup and warm-up are reported separately from
measured generation. The original 100-image job can remain queued independently.
