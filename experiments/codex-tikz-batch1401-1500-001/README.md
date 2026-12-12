<!-- USER_TRAINING_POLICY -->
User training policy: all 100 reconstructed description–TikZ pairs in this batch are included for training. Quality and approximation notes remain available and do not exclude examples. This records the user’s selection, not an independent fidelity score.
Use training-pairs.jsonl (training-ready.jsonl is an identical compatibility export). Earlier acceptance-gate statements below describe the superseded policy.
<!-- END_USER_TRAINING_POLICY -->

# Images 1401–1500: description–TikZ training pairs

100 previously unused images from the local 1,500-image Alex pool; no image-ID overlap with examples 1–1400. All 100 pairs are included for training by explicit user instruction. Paper-level and near-duplicate independence have not been established.

Open review.html for the comparison gallery. comparisons/ contains 100 original/render PNGs and 20 five-figure JPEG sheets. Each items/ directory contains description.txt, editable figure.tex, uncertainty.txt, authoring.json, a PDF and PNG. training-pairs.jsonl contains full description/code pairs and relative source/render paths; training-ready.jsonl is an identical compatibility export.

All 100 compile and render. They use native editable TikZ/PGFPlots paths, points, bars, matrix cells and labels. No source bitmap is embedded. This batch contains 40 diagrams and 60 plots selected from 200 screened unused source images, not a random benchmark sample.

Coordinates, colors, curves and perspective are visually estimated or sampled from source pixels. Colored stroke medians summarize visible line trends; occupied raster-coordinate bins summarize point distributions, not individual observations. Heatmap palette indices represent visible colors rather than physical measurements. Other curves, uncertainty bands, violin shapes and 3D trajectories can be visual analytic surrogates. Fine labels, insets, line styles and marker classes may be simplified. Original scientific arrays are not recovered. 100 examples retain semantic_cleanup_required=true as quality annotations. All 100 remain included for training. Compilation does not establish semantic accuracy.

See provenance/selection.json and review-candidates.json for selection records, per-item uncertainty.txt and visual-review.json for qualitative notes, and validation.json for artifact integrity checks. Descriptions and code refer to reconstructed visible figures, not verified original research arrays. Backend model identity was not independently verified. No paid external model API was used.

This batch is published under experiments/codex-tikz-batch1401-1500-001 in the arxiv-figure-pipeline repository. Five commits group dataset provenance, source originals, description–TikZ targets, rendered figures/comparison sheets, and review/training exports. Compiler logs and duplicate compiler-input files remain local and are ignored by Git.
