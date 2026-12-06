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

## Original 100-output audit (6 December 2026)

The untouched EdiTikZ-9B baseline produced 100 outputs with a 4,096-token budget.
All original code/raw-text artifact hashes were verified. Of these, 53 compiled
and 47 failed compilation. The failures include all 39 truncated outputs and
eight other compilation failures; these are overlapping technical counts, not
additional disjoint groups.

An assistant visual audit of the 53 compiled renders found one provisional as-is
pass (pilot 76), five near-matches requiring corrections, and 47 major visual or
scientific failures. The provisional pass still requires human confirmation.
Manual repairs, feedback retries and benchmark derivatives were excluded. Common
errors include changed units, wrong values/trends, omitted panels, altered
connections and overlapping text. Successful compilation is not a quality label.

This finding applies to the tested configuration and selected development cases.
It does not establish that EdiTikZ cannot reconstruct any scientific figure or
estimate the usable fraction of all collected images. No automatic 10,000-pair
generation or downstream fine-tuning is justified by this pilot alone.

## Description-first development experiments

The next experiment separates image understanding from TikZ generation. The
[VFIG paper](https://arxiv.org/html/2603.24575v2) describes an image-plus-description
generation pipeline for SVG. Using this approach for TikZ is an experiment, not
a reproduced SVG result or a demonstrated improvement in our setting.

The three new runners are separate stages, not replacements for previous files:

| Runner | Scope | Output |
| --- | --- | --- |
| `describe_reconstruction_figures.py` | 20 cases, 10 plots and 10 diagrams | Full-image descriptions |
| `retry_descriptions_crops.py` | Five development cases; overview plus two focus crops each | 15 structured observations |
| `extract_figure_tasks.py` | The same five cases, narrow independent requests | 16 task-specific extractions |

Keep these scripts and `run_editikz_curated.py` together: they import sibling
helpers. Use the isolated vLLM environment, the pinned local
`Qwen/Qwen2.5-VL-7B-Instruct` checkpoint and its adjacent revision JSON. The
recorded environment used vLLM 0.25.0, PyTorch 2.11.0, Transformers 5.26.0 and
Pillow 13.0.0. These are recorded versions, not a portable dependency lock.

All stages verify original pixel identities and preserve source descriptions.
Description-first sample selection uses seed 20261206, distinct papers and no
audit-verdict-based selection. This is a development subset of the existing
pilot, not a fresh held-out test. The captioner sees dynamically processed RGB
originals rather than the EdiTikZ 448-pixel square representation.

The first description pass saved 20 untruncated outputs. Assistant review found
one provisionally usable with advisories, one needing minor corrections, three
moderate and 15 major corrections. The five-case crop retry saved 15 outputs;
three invalid JSON responses were exactly the three truncated views of image 65.
Review of the remaining 12 found nine with factual errors, one needing revision
and two useful text-only fragments. No complete five-case retry bundle was
accepted as-is. Correct fragments do not make a whole description valid.

The 16-task runner is prepared and unit-tested but has not yet been run on the
GPU or factually evaluated. It requests one curve, one panel's printed bar
values, labels, region geometry or connections per call. Schemas limit array
sizes and omit unnecessary narrative fields; output budgets are 256-1,280 tokens
per request. Shorter structured output may reduce truncation but does not
guarantee accurate values or connections. Crops and selectors are review-guided
development annotations, not an automatic segmentation method. They contain no
manually corrected numerical answers.

### Preflight and preservation

Use `--check-only` before inference. It loads the processor, verifies image and
checkpoint identities, and tokenizes inputs without loading model weights or
writing output files. Remove that flag only inside a suitable BF16 GPU allocation.
On Alex, activate the isolated vLLM environment so `ninja` is on PATH and load the
CUDA toolkit matching that environment's PyTorch build (recorded: CUDA 13.0.2).

For the task-specific runner, use paths outside this Git checkout:

```bash
python scripts/extract_figure_tasks.py \
  --manifest /data/description-first-manifest.jsonl \
  --raw /data/raw \
  --model /models/Qwen2.5-VL-7B-Instruct \
  --previous /data/description-first-001/descriptions \
  --protect /data/description-first-001/descriptions-crops-001 \
  --output /data/description-first-001/extractions-small-001 \
  --check-only
```

Supply `--derived` if selected sources include reviewed crops. Additional
`--protect` arguments pin other previous output directories. New outputs cannot
overlap protected input trees. Each runner uses a writer lock and configuration
hashes; rerun identical settings to resume, and use a new directory when settings
change. Failed/truncated checkpoints remain recorded rather than being silently
replaced. The runtime budget stops between requests, not during a generation.

Completeness and schema validity are technical checks only. Inspect text, units,
numeric values, curve styles, panel layout and connectivity against originals
before using any extraction for generation. No stage generates TikZ, accepts
training pairs or treats assistant correction notes as fully automated output.
Keep manifests, crop recipes, JSON responses, review galleries, rendered images,
model weights and credentials outside Git. Only code, tests and these aggregate
experiment notes belong in the repository.
