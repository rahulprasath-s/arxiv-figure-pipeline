# Validate a downloaded ImageFolder dataset

Run from the repository root. Keep raw data and every output directory outside Git.
Install the project's `dedup` extra for Pillow and ImageHash. These CPU scripts do
not load a model or edit the raw images.

```bash
python scripts/fingerprint_local.py \
  --raw /path/to/raw --output /path/to/outputs/fingerprints \
  --workers 4 --expected-count 80000

python scripts/find_near_duplicates.py \
  --fingerprints /path/to/outputs/fingerprints/fingerprints.jsonl \
  --output /path/to/outputs/near-duplicates --expected-count 80000
```

The raw directory must contain `images/metadata.jsonl` and the referenced images.
Fingerprinting verifies decoding, metadata dimensions and RGB pixel identity, then
records file SHA-256, pixel SHA-256, pHash and dHash. SQLite checkpoints allow a
repeat invocation to reuse unchanged validated files. Changed configuration or
metadata must not silently reuse incompatible work.

Duplicate search uses indexed pHash candidates, dHash distance and aspect ratio.
Defaults are Hamming distance at most four for each hash and relative aspect
tolerance 0.03. Pair/comparison caps are explicit in `summary.json`; check
`complete` before treating the search as finished. Neither script excludes images.

In the recorded run, all 80,000 images validated; the completed search returned
8,542 candidate pairs involving 6,280 images. Similar-looking charts can contain
different measurements. These counts describe candidates, not verified duplicates.
