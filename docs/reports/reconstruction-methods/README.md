# Scientific figure reconstruction: experimental reports

Prepared 10 December 2026 for discussion with the research supervisor and later
presentation development.

| Report | Evidence and outcome |
| --- | --- |
| [Method 1: direct image-to-TikZ](01-direct-image-to-tikz.md) | 100 original EdiTikZ-9B outputs; 53 compiled, 1 provisionally usable, 5 needing correction. |
| [Method 2: description-first reconstruction](02-description-first-reconstruction.md) | Description-stage evaluations and an image 65 generation/repair case study; partial improvements but no accepted pair in the reviewed results. |

Each report contains example figures, failure explanations, limitations and a
PowerPoint slide outline. Do not equate compilation with scientific correctness,
or treat development-case counts as independent benchmark accuracy. The latest
follow-up repair is explicitly unreviewed at the report cutoff.

`assets/` contains only the 11 referenced illustrations. `evidence/` contains small
JSON snapshots of the saved audits/configurations with machine-specific path
prefixes removed. Original source-artifact hashes are retained for traceability;
these snapshots are not model outputs, credentials or full datasets. The original
experiment folders remain outside the repository and unchanged.

## Follow-up: local VFIG experiment

The later [VFIG-8B pilot](../../vfig-pilot.md) tests the authors' released SVG
checkpoint on the same five development figures. It does not rerun the
Gemini-3-Pro describe-and-generate pipeline from Appendix A.2. The historical
reports above remain observations about our EdiTikZ/Qwen configurations, not
evidence that VFIG or description-first reconstruction generally fails.
Follow the [separate review protocol](../../vfig-review.md); no VFIG quality
results or accepted training pairs are claimed in this documentation update.

For the subsequent completed 500-case VFIG pilot review, see the
[13 December 2026 quality report](../vfig-pilot-quality-review.md). That report
adds an artifact audit and 33 visual comparisons; it does not retroactively change
the historical results or authorize training.
