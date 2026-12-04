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
