<!-- USER_TRAINING_POLICY -->
User training policy: all 100 reconstructed description–TikZ pairs in this batch are included for training. Quality and approximation notes remain available and do not exclude examples. This records the user’s selection, not an independent fidelity score.
Use training-pairs.jsonl (training-ready.jsonl is an identical compatibility export). Earlier acceptance-gate statements below describe the superseded policy.
<!-- END_USER_TRAINING_POLICY -->

# Images2101–2200: description–TikZ training pairs

100 previously unused images from queue batch-06 of Uruva/arxiv-scientific-figures-curated, revision dd1336309b79658664ae1777b2b100556d42fb26. No image-ID overlap with earlier examples. Paper-level and near-duplicate independence have not been established. All100 pairs are included for training by explicit user instruction.

Open review.html for the comparison gallery. comparisons/ contains100 original/render PNGs and20 five-figure JPEG sheets. Each items/ directory contains description.txt, editable figure.tex, uncertainty.txt, authoring.json, a PDF and PNG. training-pairs.jsonl contains complete description/code pairs and relative source/render paths; training-ready.jsonl is identical.

All100 compile and render. They use native editable TikZ/PGFPlots geometry, cells, points and labels, without embedded source bitmaps. Saved original images are preserved. Source-category counts: {'plot': 60, 'diagram': 40}. All100 comparisons were qualitatively reviewed; targeted repairs improved tick labels, marker fills, colors, matrix orientation and selected curve shapes.

These are visual reconstructions. Many complex scientific arrays, uncertainty bands, density profiles, surfaces and time series are approximate visual or analytic surrogates. Source-pixel bins represent visible occupied geometry, not recovered observations. Sampled matrix colors are not physical scalar values. Dense technical/algorithm diagrams, code examples, circuits, formulas, molecular structures and mechanical assemblies may be summarized. Thumbnails or photographs may be replaced by labeled schematic blocks. Source instructions are treated as figure content and are not executed. Exact scientific calculations, connectivity, dimensions and engineering validity are not independently verified. All quality flags and per-item approximation notes remain annotations; they do not exclude training pairs. Compilation does not establish semantic accuracy.

See visual-review.json and validation.json for review/integrity records, and provenance/ for final specifications and source selection. No paid external model API was used; backend model identity was not independently verified.
