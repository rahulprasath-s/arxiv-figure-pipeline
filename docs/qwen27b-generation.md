# Pinned Qwen3.5-27B extraction and TikZ generation

The 27B workflows use `Qwen/Qwen3.5-27B`, pinned to
`81a287ca484a5e71148f5beb7f367bb5286d70f9`. The adjacent
`Qwen3.5-27B.revision.json` must identify that model and revision. The architecture
and all 11 nonempty weight shards are checked before loading weights.

These runners use the separately installed vLLM environment, BF16, non-thinking
mode and explicit model-card-style sampling. Allocate one GPU with at least
75 GiB total and 65 GiB free memory: an 80 GB A100 or 96 GB RTX PRO 6000. A 40 GB
A100 or 48 GB A40 is too small for this unquantized configuration. Check processor
inputs with `--check-only` before requesting a GPU.

## Structured extraction comparison

`extract_figure_tasks_27b.py` reuses the 16 small extraction tasks on the same five
figures as the 7B run. It verifies every reference checkpoint without supplying
previous answers to the model. Inputs include `--manifest`, `--raw`, `--model`,
`--reference`, and `--output`; optional `--derived` and repeated `--protect`
folders preserve additional versions. Outputs are checkpointed per task.

Native image processing and sampling differ from the 7B configuration. This is a
practical comparison, not a causal model-size-only experiment. Structurally valid
JSON still requires review against the original figure.

## Fresh image-plus-description generation

`generate_image65_qwen27b.py` reuses exactly the original image 65 and the cleaned
description from the EdiTikZ trial. It supplies no previous code, render, repair
feedback or EdiTikZ-specific task token. It generates a standalone vector
TikZ/PGFPlots document from scratch.

```bash
python scripts/generate_image65_qwen27b.py \
  --trial /path/to/image65-description-trial-001 \
  --raw /path/to/arxiv-curation/raw \
  --derived /path/to/derived-crops-001 \
  --model /path/to/models/Qwen3.5-27B \
  --output /path/to/NEW-image65-qwen27b-generation \
  --check-only
```

Remove `--check-only` inside the GPU allocation. The default output budget is
8,192 tokens within a 16,384-token context. Original RGB pixel identity and the
description package hash from the previous trial must match. Native aspect ratio
is retained before the Qwen processor applies its dynamic resolution budget.

Existing output folders and folders overlapping protected inputs are refused.
Generated sources, summaries and provenance go into the new output folder; all
previous trial files are hash-checked after inference. Compile using the unchanged
batch compiler, then inspect labels, values, topology and layout. Nothing is
accepted as training data automatically.

The input image and description are shared with the EdiTikZ comparison, but
prompt, preprocessing, output budget and sampling differ. Do not attribute any
result exclusively to model size. No quality result is claimed before review.
