# Unifying historical upload batches

`arxiv-unify` moves the raw image collection into a conventional ImageFolder
dataset without downloading and re-uploading image payloads. It keeps the
repository private, preserves its original layout with a tag, and verifies all
80,000 image paths, sizes and LFS SHA-256 values before publishing a unified index.

```bash
arxiv-unify --root /path/to/arxiv-reconstruction \
  --work /path/to/reorganization-work \
  --repo Uruva/arxiv-scientific-figures-no-tikz
```

The first invocation only reads remote inventory and prepares a local plan and
small metadata/checkpoint upload. Review `plan.json` and `upload/README.md` in the
work directory. Add `--apply` to execute the checked plan. Keep the work directory
when resuming a partial migration; it holds the base revision, expected content
hashes and completed-commit checkpoint. Do not edit the remote repository while
the migration runs. If an interrupted request committed remotely without a local
checkpoint, the next run re-inventories the live revision rather than guessing.

The main branch ends with:

```text
README.md
images/metadata.jsonl
images/00/<pixel-hash>.png
images/01/<pixel-hash>.png
...
provenance/collection.sqlite3
provenance/images.jsonl
provenance/reports.jsonl
provenance/archive_receipts.json
provenance/collection_summary.json
```

The hash-prefix folders are storage shards, not batches, classes, or dataset
splits. The default ImageFolder config includes only `images/**`; provenance
snapshots are not interpreted as dataset rows. File-name metadata supplies
captions, paper identifiers, source attribution and screening status. All rows
belong to one storage split named `train`; this is not a leakage-safe training
assignment. Create paper/duplicate-group splits after curation.

Original batch snapshots remain available at `raw-upload-batches-v1` and their
immutable recorded commit SHAs. The collector database and curation manifest keep
their existing pinned archive paths, which remain valid after HEAD is reorganized.
History is not squashed. Remote paths are consolidated, not image content or
curation decisions: the raw 80,000 assets still require review and cleaning.

## Rate-limit recovery and loader smoke test

For environments where a migration must wait for the Hub's write quota, use the
portable recovery command instead of the original machine-specific background
script. Install the optional loader dependencies first:

```bash
python -m pip install -e '.[curation]'
caffeinate -i arxiv-unify-recover --work /path/to/reorganization-work \
  --retry-details /path/to/reorganization-work/rate-limit.json
```

`--retry-details` is optional and reads a JSON object with a `headers` dictionary
from a previous failed request. The command honors numeric or HTTP-date
`Retry-After`, accounts for elapsed time since the server's `Date`, and adds a
small buffer. Later 429 responses are handled the same way. Waiting uses sleep
intervals no longer than 30 seconds so interruption remains responsive. The
default bulk batch size is 5,000; payload-related errors can fall back to 1,000.

`background-status.json` records waiting, resuming, loader-check, complete or
failed state. A successful loader check streams metadata with image decoding
disabled to count unique image IDs without downloading all image payloads. It
then decodes three actual images and checks their dimensions. A mismatched row
count cannot produce a success state. `dataset-loader-verification.json` contains
the pinned revision and results. `--skip-loader-check` intentionally performs
only migration/storage verification; it does not claim loader verification.

The reusable command is foreground by default and does not create an app
automation, install a service, or promise notifications. Existing one-time
background processes are not replaced merely by installing this package.
