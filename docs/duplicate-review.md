# Review duplicate candidates without deleting originals

```bash
python scripts/review_duplicate_pairs.py \
  --raw /path/to/raw \
  --pairs /path/to/outputs/near-duplicates/candidate_pairs.jsonl \
  --output /path/to/outputs/duplicate-review-001
```

The default gallery samples ten pairs from each pHash-distance bucket: 0–1, 2–3,
and 4+. Record image-ID decisions against the generated `sample_pairs.jsonl`:
`duplicate`, `keep_both`, or `exclude_both_unsuitable`. Inspect text, axes, curves
and numerical data; visual similarity alone does not establish duplication.

```bash
python scripts/build_exclusion_plan.py \
  --labels /path/to/duplicate-review-labels.jsonl \
  --sample /path/to/outputs/duplicate-review-001/sample_pairs.jsonl \
  --fingerprints /path/to/outputs/fingerprints/fingerprints.jsonl \
  --output /path/to/outputs/exclusion-plan-001
```

The plan checks sample identity and fingerprints, protects keep-both endpoints,
and holds conflicting duplicate groups for review. Otherwise it prefers pixel
area, then file size, then image ID when choosing a duplicate representative.
Outputs include exclusions, duplicate groups, conflicts and a summary; raw files
are never deleted. Use the exclusion IDs to derive a separate retained manifest.

The first 30-pair review proposed 22 exclusions: ten duplicates and twelve
unsuitable images. This reviewed sample does not clean or certify the other
79,978 images. Suitability screening is a separate dataset-wide step.
