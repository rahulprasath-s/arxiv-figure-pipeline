# arXiv figure pipeline

Code for collecting scientific figure candidates, reviewing them, and archiving
verified batches on a private Hugging Face dataset. Collection data and credentials
remain outside this repository. The explicitly requested
[reconstruction batch 1401–1500](experiments/codex-tikz-batch1401-1500-001/README.md)
is versioned here with 100 source images, description–TikZ targets, renders and
comparison sheets. All 100 pairs are included for training, with approximation
notes retained.

**No TikZ indicators found is not proof that TikZ never existed.** Source figure
licenses remain unverified, and automatic collection does not imply visual approval.

## Layout

```text
src/arxiv_figures/
  collector.py       # Working collector, pagination recovery, disk limits, checkpoints
  pilot.py           # Small date-filtered paper manifest for a pilot run
  audit.py           # Collection integrity and Parquet missing-TikZ counts
  review.py          # HTML gallery and numbered contact sheets
  staging.py         # Pending-only snapshots, hard links, directory sharding
  upload.py          # Private resumable Hugging Face upload
  verify.py          # Immutable-commit size/hash checks and durable receipt
  archive.py         # Verified archive pointers, backups, confirmed local cleanup
  cleanup.py         # Completed-paper source-cache cleanup (dry run by default)
  unify.py           # Server-side consolidation of historical upload batches
  recovery.py        # Retry-After recovery and unified dataset loader checks
  curation.py        # Metadata-only curation baseline from archived image records
  sample.py          # Small pinned downloads with stable gallery numbering
  labels.py          # Image-ID manual labels, reasons, and difficult-figure flags
  dedup.py           # Bounded-storage perceptual-hash pilot and candidate-pair gallery
  common.py          # JSONL, hashing, and bounded-path helpers
scripts/              # Collection entry point and standalone cluster/pilot runners
configs/              # Recorded reconstruction workflow and planned quality gates
tests/                # Offline temporary-fixture and fake-Hub tests
docs/                 # Runbook, screening limitations, and historical batches
references/supervisor/# Supplied reference scripts; not active pipeline commands
```

## Install and run

Requires Python 3.10+. Use a virtual environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

For the recorded collection environment, first install the versions in
`requirements.snapshot.txt`. This is a top-level dependency snapshot, not a
cross-platform, transitive, hash-locked environment. Parquet inspection additionally
requires `pip install -e '.[audit]'`.

```bash
arxiv-collect --root /path/outside/git/arxiv-reconstruction \
  --start 2026-07-01 --end 2026-11-28 --all \
  --discard-downloaded-sources --max-image-gib 8
```

The original workspace collector is untouched. The packaged copy accepts the same
collection flags and uses the same database, global manifest, pending manifest,
and archived-image format. Do not run two collectors or staging/archive operations
against a collection simultaneously.

See [the complete workflow](docs/workflow.md), [collection limitations](docs/collection.md),
and [recorded archived batches](docs/batch-history.md).
For the post-collection workflow, see [curation calibration](docs/curation.md)
and [migration recovery](docs/unified-layout.md).
The [500-image near-duplicate pilot](docs/dedup-pilot.md) keeps fingerprints and
small thumbnails, not a second local copy of the complete image dataset.

For a complete local dataset, follow [validation and duplicate search](docs/local-validation.md),
[reviewed exclusions](docs/duplicate-review.md), and [VLM suitability screening](docs/screening.md).
Then use [conservative zoom reconciliation](docs/zoom-review.md) and
[independent audits and chart crops](docs/audits-and-crops.md).
Then [apply reviewed labels and crop replacements](docs/reviewed-curation.md)
to new versioned manifests while preserving raw images and model proposals.
The [EdiTikZ pilot](docs/reconstruction.md) records reconstruction and rendering;
[vLLM screening](docs/vllm-screening.md) covers the separate accelerated environment
and checkpoint migration. Keep the scripts together: several import sibling helpers.
For subsequent experiments, see [description and render-feedback trials](docs/image65-description-and-feedback.md)
and [pinned Qwen3.5-27B extraction and generation](docs/qwen27b-generation.md).
Then try [automatic compiler feedback](docs/qwen-compiler-feedback.md),
[two-image visual refinement](docs/qwen-render-feedback.md), and
[compiler repair with retained visual requirements](docs/qwen-visual-compiler-repair.md).
The [keep-only publication workflow](docs/keep-only-publication.md) copies the curated
subset into a separate private Hub dataset and verifies every destination file.
The [reconstruction experiment reports](docs/reports/reconstruction-methods/README.md)
document direct and description-first results with selected figures, audit evidence
and slide outlines. Only the 11 selected report illustrations are included; datasets and generated
experiment directories remain outside Git.

For the API-free SVG experiment, see the [VFIG-8B pilot runbook](docs/vfig-pilot.md)
and [five-image review protocol](docs/vfig-review.md). This uses the authors'
released weights for direct image-to-SVG inference; it is separate from their
Gemini describe-and-generate data pipeline and from our TikZ experiments.
Download and input checks run without a GPU; generation uses a new job-specific
folder. No VFIG output has been accepted as a training pair by these scripts.

## Tests

```bash
PYTHONPATH=src python -B -W error::ResourceWarning -m unittest discover -s tests -v
```

Tests use temporary data and a fake Hugging Face API. They do not use credentials,
upload real data, or clean up an actual collection. No image dataset, SQLite
database, token, or runtime cache is tracked in this Git repository.
The VFIG tests exercise pixel identity, protected paths, shard presence, ambiguous
or malformed SVG responses, truncation flags and preservation of existing output.
They use tiny temporary fixtures, not a downloaded checkpoint or GPU inference.

For the private2,200-example description–TikZ dataset and local continuation batches2001–2200, see [DaTikZ from Codex Sol](docs/sol-reconstruction-dataset.md).
