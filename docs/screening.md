# Screen figures with a vision-language model

Use a separate GPU environment with PyTorch, matching torchvision, Transformers,
Accelerate and Pillow. The working Transformers environment used torch 2.7.1,
torchvision 0.22.1 and Transformers 5.3.0. Do not install the vLLM stack into it.
Download `Qwen/Qwen2.5-VL-7B-Instruct` separately and save its pinned revision in
`Qwen2.5-VL-7B-Instruct.revision.json` alongside the model directory.

Keep `screen_scientific_figures.py` with the other scripts that import it.

```bash
python scripts/screen_scientific_figures.py \
  --raw /path/to/raw --model /path/to/models/Qwen2.5-VL-7B-Instruct \
  --calibration-labels /path/to/manual-labels.jsonl \
  --output /path/to/outputs/suitability-calibration \
  --limit 200 --batch-size 4 --check-only
```

Preflight checks inputs and tokenization on CPU without loading model weights or
writing output. Remove `--check-only` to run inference inside a GPU allocation.
Use `--limit 0` for all images only after calibration and a fresh audit.

Policy version 3 asks for structured figure categories, photographic/UI/render
flags, panel layout and readability. Scientific plots and diagrams remain
eligible even when complex or composed of multiple panels. Missing fields,
invalid JSON and uncertain classifications go to review. Bounded retries apply
to invalid responses. The raw images remain untouched.

Each image has a checkpoint under `records/`; rerun the same command and output
directory to resume compatible work. The runner checks configuration and input
hashes. Do not run simultaneous writers against the same directory.

`screening.jsonl` and `summary.json` are model proposals: `keep_candidate`,
`exclude_candidate`, and `needs_review`. Manual calibration comparisons measure
known errors; model agreement is not accuracy. Keep manual labels separately and
apply them explicitly with the reconciliation step. A proposed keep is not yet a
validated reconstruction/training pair.
