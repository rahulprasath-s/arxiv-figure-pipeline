# Curation calibration without downloading the full dataset

Keep raw archived images unchanged. Cleaning initially creates metadata decisions,
not deletions or a new training split. The tools below preserve the one-off pilot
workflow as repeatable commands. Store all manifests and downloaded samples outside
the Git repository; real review labels and image IDs are not shipped with the code.

## Freeze the candidate metadata

```bash
arxiv-curation-init --root /path/to/arxiv-reconstruction \
  --output /path/to/arxiv-curation/candidates.jsonl
```

This verifies the SQLite database and requires pinned archive references for every
image. It adds pending decision, duplicate-group, panel-review and quality-review
fields to a separate manifest. It downloads no images, changes no collector rows,
and refuses to overwrite a previous curation manifest. The candidate count is read
from SQLite rather than hardcoded to 80,000.

## Prepare a limited, reproducible visual sample

```bash
arxiv-review-sample --manifest /path/to/arxiv-curation/candidates.jsonl \
  --output /path/to/arxiv-curation/review-sample --per-batch 20 --seed 42
```

Fresh samples use a stable, sorted image-ID population and seeded shuffle. They
are balanced across historical upload batches, with different papers where
possible; this is a calibration sample, not a statistically representative sample
of every scientific domain. The command fails when it cannot satisfy the paper
diversity quota instead of silently biasing the count.

The saved `selection.jsonl` fixes numbering for future runs. An existing pilot's
`images.jsonl` is adopted without reshuffling, preserving earlier manually reviewed
gallery numbers. Subsequent changes to seed or quota do not renumber an existing
sample; use a different output directory for a new sample. Downloads use each
record's original pinned revision, which remains valid after Hub reorganization.
Only selected images are retained in the sample directory. The command creates
the HTML gallery and numbered contact sheets but does not open a browser itself.

## Save reviewed decisions

Create a separate JSON file mapping gallery numbers to labels, for example:

```json
{
  "1": {"decision": "keep"},
  "2": {"decision": "exclude", "reasons": ["photograph"]},
  "3": {
    "decision": "keep",
    "flags": ["challenging_3d_plot", "caption_alignment_needs_review"]
  },
  "4": {"decision": "needs_review", "reasons": ["mixed_photo_and_diagram"]}
}
```

```bash
arxiv-review-labels --sample-manifest /path/to/review-sample/images.jsonl \
  --output /path/to/arxiv-curation/pilot-review-labels.jsonl \
  --decisions /path/to/decisions.json
```

Labels are keyed by image ID, not only gallery number. A SHA-256 of the sample
manifest prevents merging labels after numbering changes. Existing decisions on
other images are retained; omitted flag fields preserve previous flags. Explicit
empty lists clear flags or reasons. No raw image, collector checkpoint or master
candidate manifest is modified by this command.

## Policy and limits

- Keep clear scientific plots, graphs, schematics, circuits and diagrams.
- Do not reject figures merely because they are uncommon, complex, molecular,
  three-dimensional, or composed of multiple panels.
- Flag caption alignment when a caption describes a whole figure but an extracted
  asset is only one panel.
- Record reasons for photographs, broken/clipped content, unreadability and other
  exclusions. Mixed content and panel handling may require a separate decision.
- Exact rendered-pixel deduplication already occurred during collection. Similar
  axes or layouts do not establish that two plots contain identical scientific
  information.

The pilot labels calibrate a policy; they do not establish a reliable fully
automatic classifier for 80,000 images. A [small perceptual-hash pilot](dedup-pilot.md)
is available for candidate-pair inspection. Full-collection indexed near-duplicate
search, automatic suitability scoring, panel splitting, and training-data export
remain future stages. Any automation should
be checked on uncertain cases and sampled accepts/rejects before applying broad
decisions. Use paper- and duplicate-group-disjoint splits before fine-tuning.
