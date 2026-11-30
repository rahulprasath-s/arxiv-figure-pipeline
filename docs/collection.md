# Collection behavior

`src/arxiv_figures/collector.py` preserves the working collector used for the
original batches, including its command-line flags and SQLite schema. The
original workspace script and running collection are not moved or replaced.

The requested initial-submission window is July 1–November 28, 2026 (UTC).
Version 1 is downloaded. Later versions are not searched for missing code.
Discovery is cached in weekly windows, subdivided down to inclusive minute
intervals at a 1,000-result threshold or after exhausted HTTP 500 retries.
Metadata discovery finishes before source downloading starts.

The conservative source-package screen includes package imports and comments.
TikZ, PGF, circuitikz, and .tikz/.pgf indicators exclude the entire package.
Malformed, unreadable, linked, unsupported or oversized packages remain unknown.
Only literal, resolvable includegraphics references in figure/figure* environments
are collected. Complex macros, EPS/SVG assets, and multipage PDF assets are not
supported. A PNG may be one panel or a multipanel figure, rather than one figure.

PNG/JPEG input resolution is preserved; single-page PDFs are rasterized with a
maximum side of 2,500 pixels. Tiny or uniform images are excluded. Pixel SHA-256
deduplication is exact; near-duplicates can remain. Captions are raw LaTeX and
may describe multiple panels. An available caption does not establish semantic
correctness of every included asset.

Collection commits each image to SQLite. The global `images.jsonl` includes
archived records; `pending_images.jsonl` contains only local, unarchived records.
Archived rows remain available for deduplication. Source cleanup removes archives
only after successful paper checkpointing; unknown-paper source caches can remain.
The 8 GiB image budget does not include other files. A separate 5 GiB free-disk
guard protects space for metadata, source downloads, and checkpoints.
