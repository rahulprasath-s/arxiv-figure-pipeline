# Supplied supervisor reference scripts

These four files are preserved unchanged from the scripts supplied during the
project discussion. They are reference material, not the active no-TikZ-source
collector and not part of this package's installed commands.

- `extractor_diffs_monthly.py`: metadata/source harvesting across paper versions.
- `finder_diffs_monthly.py`: extraction of existing TikZ environments and captions.
- `compile_diffs.py`: compilation/rasterization of existing TikZ examples.
- `deduplicate_diffs.py`: code-hash deduplication across extracted versions.

The active pipeline borrowed the ideas of source inspection, provenance,
checkpointing, rendering, and deduplication, but collects referenced figure
assets from packages with no TikZ/PGF indicators found. It does not invert a
failed TikZ extraction into proof of missing source.

The references require additional dependencies (including the original `datikz`
project and TeX tooling) and contain original assumptions and file paths. Their
archive extraction/compilation behavior is not the bounded, non-executing source
inspection used by the active collector. No new license is assigned to these
supplied files.
