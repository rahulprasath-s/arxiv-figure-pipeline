# Near-duplicate fingerprint pilot

Install the optional fingerprint dependencies:

```bash
python -m pip install -e '.[dedup]'
```

Run against the frozen candidates, reusing an existing review sample:

```bash
arxiv-dedup-pilot --manifest /path/to/arxiv-curation/candidates.jsonl \
  --review-sample /path/to/arxiv-curation/review-sample \
  --output /path/to/arxiv-curation/dedup-pilot
```

The defaults select 100 images per archived batch (500 across five batches),
including the existing 100-image review sample, up to five assets per paper.
Related assets are intentionally sampled together to make the pilot useful for
testing repeated layouts and near-duplicates. It is not a representative estimate
of the entire collection's duplicate rate. Selection uses a fixed seed, is saved
once, and refuses changed selection inputs in the same pilot directory.

Existing review originals are reused. Other originals are downloaded one at a
time at their immutable archive commits into a temporary directory. Successful
decoding is checked against the collector's RGB pixel SHA-256 ID. Only pHash/dHash
fingerprints, dimensions, metadata, SQLite checkpoints and thumbnails (at most
600 by 450 pixels) are retained. The temporary original is removed after each
fingerprint. At least 1 GiB free disk space is required before processing another
image; storage/SQLite failures stop rather than being recorded as unsuitable
content. Download or image failures are recorded separately and retried on rerun.

Outputs:

- `selection.jsonl`, `config.json`: fixed cohort and source-manifest fingerprints.
- `fingerprints.sqlite3`, `fingerprints.jsonl`: resumable 64-bit pHash/dHash results.
- `thumbnails/`: small JPEG previews; no retained full-resolution downloads.
- `candidate_pairs.jsonl`: all pairs within the exploratory pHash cutoff.
- `pairs.html`: up to 40 closest candidate pairs, with full-resolution pinned links.
- `summary.json`: successful/failed image counts, candidates and zero automatic exclusions.

The default pHash distance cutoff is 12 out of 64 bits. This is an exploratory
candidate threshold, not a validated duplicate-deletion threshold. dHash distance
and aspect ratio difference help order candidates; neither proves equivalence.
Even pHash distance zero can match plots with different labels, legends or
scientific data. Check those details at full resolution before deciding that one
image can replace another. Low-resolution thumbnails alone can hide differences.

Changing `--max-distance` or `--pair-limit` reranks cached fingerprints without
redownloading successful images. A different seed, cohort quota or source manifest
requires a new output directory. The raw archive, master curation manifest, manual
labels and collector database are never changed by this command.

This pilot compares all pairs only because 500 images is small. Scaling to 80,000
requires an indexed Hamming/embedding search rather than a quadratic all-pairs
comparison. Quality classification and panel splitting are separate tasks.
