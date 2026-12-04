# Audit suitability and derive reviewed chart crops

```bash
python scripts/make_suitability_audit.py \
  --raw /path/to/raw \
  --screening /path/to/outputs/reconciled/screening.jsonl \
  --calibration-labels /path/to/manual-labels.jsonl \
  --output /path/to/outputs/audit-new
```

The default audit samples up to 30 images from previously unlabeled papers:
ten kept single plots, ten kept diagrams/panels, five exclusions and five review
cases. Previously labeled papers are excluded; only one image per paper is shown.
The gallery hides model decisions to reduce reviewer bias. This stratified sample
does not estimate dataset-wide error prevalence or guarantee duplicate independence.
Inspect original-resolution images when thumbnails are ambiguous.

For a mixed figure with suitable charts and unsuitable photographs, record a
reviewed chart-only crop rather than modifying the original:

```bash
python scripts/apply_image_crops.py \
  --raw /path/to/raw --recipes /path/to/chart-crop-recipes.jsonl \
  --output /path/to/outputs/derived-crops-new
```

Each recipe requires `recipe_id`, `parent_image_id`, `source_file_name`,
`decision: "keep_charts_only"`, `parent_training_disposition: "replace_with_crop"`,
`normalized_box: [left, top, right, bottom]`, and `reference_preview_size: [w, h]`.
Coordinates are fractions of the original dimensions in the range 0–1.

The script verifies source identity and preview aspect ratio, crops native pixels
without resizing, assigns a new pixel-hash ID and saves parent/recipe provenance.
Use `parent_training_dispositions.jsonl` when building the training manifest so
the mixed parent is replaced. Create a fresh description and reconstruction for
the crop; the full-figure caption and generated code are not inherited. Keep the
derived files and raw dataset outside Git.
