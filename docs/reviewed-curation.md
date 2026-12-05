# Apply reviewed decisions to merged screening proposals

Before curation, verify that all screening shards together cover exactly the raw
metadata image IDs, with no gaps, overlaps or mismatched paths. Merge records in
raw-metadata order, preserving each source batch and recording its file hash.
Require a consistent model revision and screening policy. A completed shard is
not proof that the full dataset is covered; count unique IDs across every shard.

The recorded first pass covered 80,000 images exactly once. Its merged proposals
were 61,218 keep candidates, 10,944 exclude candidates and 7,838 review cases.
Screening labels alone do not certify cleanliness or reconstruction suitability.

`scripts/apply_reviewed_curation.py` applies reviewed changes without editing the
source batches or images. Pillow is required to verify the derived crop's pixels;
no model dependencies or GPU allocation are needed.

The script expects these inputs beneath `--root`:

```text
raw/images/metadata.jsonl
outputs/suitability-merged-001/screening.jsonl
outputs/exclusion-plan-001/exclusions.jsonl
outputs/derived-crops-001/parent_training_dispositions.jsonl
outputs/derived-crops-001/images/metadata.jsonl
```

Each referenced raw or derived image must remain accessible. Manual labels default
to `suitability-manual-labels-v2.jsonl`; use `--labels` for a newer reviewed version.
Defaults match the existing staged workflow, not an arbitrary ImageFolder layout.

```bash
python scripts/apply_reviewed_curation.py \
  --root /path/to/workspace/arxiv-curation \
  --labels /path/to/workspace/arxiv-curation/suitability-manual-labels-v3.jsonl \
  --output /path/to/workspace/arxiv-curation/outputs/suitability-curated-002
```

The output directory must be new and outside raw/derived images and source results.
Validation occurs before creating it. The script writes the full `screening.jsonl`,
three decision-specific manifests, and `summary.json` with input hashes. Existing
output directories are refused rather than overwritten.

## Decision precedence and provenance

- Preserve the original `model_decision`; manual keep/exclude labels determine the
  effective suitability decision where available.
- Reviewed duplicate exclusions still apply to suitability-kept images: a figure
  can be suitable but redundant. Duplicate representatives must exist and must not
  also appear in the reviewed exclusion plan.
- A manual keep conflicting with a reviewed unsuitable exclusion becomes
  `needs_review`, with both pieces of evidence retained.
- A reviewed chart-crop replacement excludes the mixed-content parent from
  reconstruction. The original remains in the audit manifest and on disk.
- The derivative has its own verified RGB pixel hash, dimensions and provenance,
  and is a manual keep candidate. It starts without an inherited caption or code.

The full manifest contains 80,001 records because it preserves all 80,000 originals
and adds one derivative. The replaced parent is excluded; both parent and child
must not enter training as independent samples. `image_origin` and `image_path`
distinguish raw and derived image roots. Label flags, including challenging figure
types, remain in the manual-label evidence.

## Recorded v3 audit outcome

The combined manual file has 132 unique original image IDs: 93 keep and 39 exclude
labels. It includes a fresh 30-paper audit with 25 keeps and five exclusions.
Three initially uncertain scientific schematics were explicitly retained with
flags for complex apparatus, perspective/gradients and dense multipanel layout.

The resulting version has 61,215 keep candidates (including the crop), 10,963
exclude candidates and 7,823 review cases, with zero review conflicts. These are
candidate counts, not accepted synthetic training pairs. The counts also do not
mean that all near-duplicate candidates have been resolved. Use a small
reconstruction/compilation/visual-quality experiment before scaling generation.
