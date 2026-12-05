# Accelerated screening with isolated checkpoints

Keep the working Transformers environment intact. The tested separate Linux GPU
environment used vLLM 0.25.0, torch 2.11.0, torchvision 0.26.0 and Transformers
5.26.0. On Alex, load `python/3.12-base` and `cuda/13.0.2`, then **activate** the
separate environment so its `ninja` executable is on PATH. Check `ninja`, `g++`,
`nvcc` and `torch.utils.cpp_extension.CUDA_HOME` before submitting work.

The scripts import sibling helpers; transfer the entire required script set:
`screen_scientific_figures.py`, `benchmark_screening_vllm.py` and
`screen_scientific_figures_vllm.py`.

Benchmark the same images and model revision before migrating production work:

```bash
python scripts/benchmark_screening_vllm.py \
  --raw /path/to/raw --model /path/to/models/Qwen2.5-VL-7B-Instruct \
  --reference /path/to/outputs/transformers-screening \
  --calibration-labels /path/to/manual-labels.jsonl \
  --output /path/to/outputs/vllm-benchmark-new --samples 200 --check-only
```

Remove `--check-only` inside a GPU job. The benchmark compares unconstrained and
structured JSON generation; prefix and multimodal caches are disabled. It records
startup, warm-up, generation and end-to-end timings separately. One A40 run reached
153.79 images/minute for 200 structured-JSON images, excluding 239 seconds of
engine initialization and 4.97 seconds of warm-up. This is measured throughput for
that sample, not a promised full-dataset rate. Reference agreement is not accuracy.

For resumable production screening, use a **new output directory**:

```bash
python scripts/screen_scientific_figures_vllm.py \
  --raw /path/to/raw --model /path/to/models/Qwen2.5-VL-7B-Instruct \
  --reference /path/to/outputs/transformers-screening \
  --calibration-labels /path/to/manual-labels.jsonl \
  --output /path/to/outputs/vllm-screening \
  --limit 0 --request-batch 64 --max-num-seqs 32 \
  --max-runtime-minutes 105 --check-only
```

Preflight does not load weights, write outputs or modify source checkpoints.
Remove `--check-only` for inference. The runner validates source configuration and
copies valid source checkpoints into the new target, recording backend and source
hashes. Invalid source responses are retried. Existing target records are preserved.
It resumes from target records on subsequent identical invocations; source imports
are performed once. A file lock prevents concurrent target writers.

`records/`, `import_receipt.json`, `progress.json`, per-run receipts, `screening.jsonl`
and `summary.json` track progress and provenance. The soft runtime budget permits
export before a two-hour Slurm limit, but each image checkpoint is durable even if
the scheduler kills the job. Raw data and source checkpoints remain unchanged.
Avoid leaving both old and new inference jobs processing the same pending images
after migration is confirmed. Do not share one output between backends.

`screen_scientific_figures_fast.py` is the alternative Transformers wrapper: batch
16 with CUDA out-of-memory fallback down to four, preserving compatible checkpoints.
Neither acceleration path automatically certifies suitability or splits panels.

## Independent index ranges

For parallel jobs, use `--limit 0 --start-index 50000 --end-index 80000` with a
new output directory. This selects positions 50,001–80,000 of the full runner's
deterministic order (calibration IDs first, then seeded shuffled remaining IDs).
It does not mean arXiv paper numbers or alphabetical file order. Keep the same
metadata, seed and calibration labels across jobs. Each bounded output pins its
range and selected-ID hash; rerun the identical command to resume that range.

The original running job does not learn about parallel checkpoints. To avoid
overlap, let its current time-budgeted run finish before position 50,001, then
continue its existing output with `--limit 50000` and no range flags. Default
configuration compatibility is preserved for that continuation. Confirm the
progress first: a full-range job left running past the boundary would duplicate
work. Keep shard outputs separate until a verified image-ID merge checks coverage
and conflicting decisions; do not concatenate summaries and assume completion.
