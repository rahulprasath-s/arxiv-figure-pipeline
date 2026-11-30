# Collection and batch runbook

Run all commands from the installed package environment. Keep collection data and
staging directories outside this Git checkout. Examples below use shell variables;
replace their paths before running.

```bash
DATA_DIR="/path/to/arxiv-reconstruction"
STAGE_DIR="/path/to/hf-upload-batch-004"
REPO="Uruva/arxiv-scientific-figures-no-tikz"
```

## 1. Collect or resume

For the initial small-scale test, create the same kind of 20-paper pilot manifest
used during development:

```bash
arxiv-pilot --output /path/to/pilot_papers.json --limit 20 \
  --start 2026-07-01 --end 2026-11-28
arxiv-collect --root "$DATA_DIR" --pilot-manifest /path/to/pilot_papers.json \
  --max-papers 20 --target 100 --max-image-gib 8
```

For the complete requested date window:

```bash
arxiv-collect --root "$DATA_DIR" --start 2026-07-01 --end 2026-11-28 \
  --all --discard-downloaded-sources --max-image-gib 8
```

On macOS, prefix the command with `caffeinate -i` to prevent idle sleep. The 8 GiB
budget counts only retained local PNGs, including ones not yet archived. A separate
5 GiB free-disk guard may pause collection sooner. Source archives for unknown or
unsupported papers can remain. A budget pause prints its reason and exports the
manifests; it is not a loss of saved image checkpoints.

`--all` is uncapped across the date window. Without it, the defaults are 1,000
total images, 2,000 papers, and eight images per paper. Global counts include
archived images. `--pilot-manifest` processes a JSON array of paper metadata for
a smaller test, and cannot be combined with `--all`.

## 2. Check and review local candidates

```bash
arxiv-audit collection "$DATA_DIR"
arxiv-preview --root "$DATA_DIR" --limit 64
```

Open `gallery.html` in the data directory. Review photographs, clipped or unreadable
figures, duplicate-looking plots, and figure/panel granularity. Preview generation
does not change review labels. Existing archived image paths are intentionally
absent locally; their database records carry remote locations and pinned commits.

The original full TikZ dataset can be inspected without reading image columns:

```bash
arxiv-audit parquet /path/to/DaTikZ-V4-Full/data
```

This counts null, empty and whitespace-only `tikz_code` values. It does not validate
the image field, check whether code compiles, or establish reconstruction quality.

## 3. Stop collection and prepare a new batch

Stop the collector before staging. Reuse neither a previous batch ID nor its
staging directory.

```bash
arxiv-stage --root "$DATA_DIR" --output "$STAGE_DIR" \
  --batch batch-004 --repo "$REPO"
```

Preparation reads unarchived rows from SQLite, creates hard links to images, and
copies metadata/checkpoints as a snapshot. It needs the same filesystem as the
original images; it will not silently duplicate gigabytes across filesystems.
Images and support files are sharded to stay below 10,000 files per folder.
`support_file_map.json` preserves original paths for the sharded support files.
Do not edit or reuse a stage after preparing it.

## 4. Authenticate and upload privately

```bash
hf auth login
hf auth whoami
arxiv-upload --stage "$STAGE_DIR"
```

Use a locally stored token or browser authentication. Never put a token in the
repository, a shell script, or command history. The upload command checks that the
existing dataset is private. The installed `huggingface_hub` 2.5.0 uses
`upload_folder`, with `hf_xet` for streamed multi-commit uploads. Re-running the
same upload skips committed files and deduplicates uploaded data.

## 5. Verify the immutable upload

Copy the full commit SHA printed when upload finishes:

```bash
arxiv-verify --stage "$STAGE_DIR" --revision FULL_40_CHARACTER_COMMIT_SHA
```

Every staged file is checked for remote existence, byte length and content hash.
Git files use Git blob SHA-1; LFS/Xet files use SHA-256. A successful comparison
writes a sibling `STAGE_DIR.verified.json` containing the pinned commit and a
local SHA-256 inventory. A failed re-verification removes a previous receipt.
No image payload is downloaded again for this comparison.

## 6. Archive and explicitly approve local deletion

```bash
arxiv-archive --root "$DATA_DIR" --stage "$STAGE_DIR" --confirm-delete
```

This rechecks verified staged bytes and original images, verifies preserved
metadata exists, backs up SQLite, records remote paths and commit IDs, and exports
manifests before removing local copies. Only the batch images and stage directory
are deleted. Global image rows remain for exact deduplication; pending manifests
exclude archived rows. The verification receipt and batch manifests are retained
under `archives/batch-004/`. Because staging images are hard links, both the stage
and original names must be removed to reclaim the data blocks.

If cleanup is interrupted after the archive receipt is saved, rerun the same
archive command to finish cleanup. If an archive directory or database backup
exists without a usable receipt, the command stops for inspection instead of
guessing which files to delete. The commands above operate on the reusable new
batch format; historical batches 001–003 retain their original manual receipts.

Resume collection with the same bounded-storage command, and use a new batch ID
for the next upload. Restore archived images later using each record's
`archive.repo_id`, `archive.revision` and `archive.path_in_repo`; restore local
flat names using the batch upload manifest's `local_image_file` mapping.

## Source cache recovery

```bash
arxiv-cleanup-sources --root "$DATA_DIR"
```

This is a dry run. Add `--delete` only after reviewing it. Only `.source` files
whose paper checkpoint is `complete` qualify; unknown-paper caches and all images
and metadata remain untouched. Stop collection before running manual cleanup.

## Scaling

All-period collection can produce hundreds of thousands of assets. Image batches
avoid filling the laptop but do not remove repository-wide file-count constraints:
repeated support snapshots and raw image files increase total files and history.
For substantially larger datasets, use Parquet/WebDataset shards and consolidated
support metadata rather than indefinitely adding raw-file batches. Unknown source
licenses and absence-of-TikZ screening are separate issues from storage or upload
verification. These commands implement collection, not the future TikZ
reconstruction-and-refinement experiment.
