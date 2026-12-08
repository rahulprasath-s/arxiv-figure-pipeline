# Publish the keep-candidate subset without changing the source dataset

`publish_keep_candidates.py` publishes the recorded `suitability-curated-002`
manifest to the separate **private** dataset
`Uruva/arxiv-scientific-figures-curated`. It is deliberately scoped to this dataset,
not a generic arbitrary-manifest uploader. It expects exactly 61,215 distinct keep
candidates: 61,214 raw figures and one reviewed chart-only crop.

The pinned original repository is `Uruva/arxiv-scientific-figures-no-tikz` at
`e0ffa84c28c729f5bdcbefed617de6748c55f33d`. The script never commits to that repo,
changes source images or deletes local files. It checks the original repository
revision and source metadata hashes again after publication.

## Requirements and inputs

Use an authenticated Hugging Face environment with cross-repository
`CommitOperationCopy` support, tested with `huggingface_hub==2.5.0`. No model,
GPU, image download or image staging copy is needed. Cross-repo LFS copies require
both repositories to be in the same Hugging Face storage region. Authentication
comes from the existing Hub login; never put tokens in scripts or Git.

The root must contain:

- `outputs/suitability-curated-002/keep_candidate.jsonl` and `summary.json`;
- `outputs/fingerprints/fingerprints.jsonl`;
- `raw/images/metadata.jsonl` and the selected raw image files;
- the selected crop under `outputs/derived-crops-001/images`.

Run from the host holding these files:

```bash
python scripts/publish_keep_candidates.py \
  --root /path/to/arxiv-curation \
  --work /path/to/arxiv-curation/publish-curated-001
```

The work folder must be outside raw data and curation outputs. It stores a lock,
configuration, progress and verification receipts, plus a small metadata package.
Do not run two publishers against the destination simultaneously.

## Publication and verification

Each selected source image must match its recorded valid fingerprint and remote
LFS size/SHA256 at the pinned source revision. Original image bytes are copied
server-side in 500-file commits. Only the derived crop, metadata and dataset card
are uploaded as new data. Local absolute path fields are omitted recursively from
published metadata. Paper provenance, screening decisions and manual overrides
are retained. The source crop parent stays excluded.

The destination has this layout:

```text
README.md
.gitattributes
images/<prefix>/<image_id>.png
images/metadata.jsonl
provenance/image_checksums.jsonl
provenance/curation_summary.json
```

The destination must remain private. Resuming the same work folder skips existing
images only when sizes and hashes match. Unexpected destination files, altered
images or a changed local publication configuration cause an error. Transient
HTTP failures are retried with bounded delays; authorization failures are not.
If a commit response is lost after the server accepts it, rerun the same command
so the remote tree can be inspected before continuing.

Final verification requires the exact planned file set, every file's size and
LFS SHA256 or regular Git blob SHA1, exactly 61,215 PNGs, the expected destination
revision/privacy, and unchanged original source revision/metadata. A local
`verification.json` is written only after these checks pass. The recorded upload
verified 61,220 files, including five metadata/configuration files.

These remain keep candidates, not a certified clean dataset or accepted
image-code training pairs. The repository card states that unresolved near
duplicates and unsuitable examples may remain. No generated TikZ, excludes,
needs-review images, credentials, runtime cache or local paths are published.
Keep publication packages and receipts outside the code repository.
