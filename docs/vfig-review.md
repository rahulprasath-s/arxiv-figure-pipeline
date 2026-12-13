# VFIG output review and comparison

Protocol prepared 11 December 2026. This is a review plan, not completed results.
See the [pilot runbook](vfig-pilot.md) for generation and experiment boundaries.

## Preserve the experiment

Keep the original model, manifest, images and `run-JOBID` directory unchanged.
Record the job state and read `summary.json` plus `results.jsonl`. A successful
Slurm exit means the process completed; `complete` means five generations were
saved. Neither certifies a correct reconstruction. Record truncated responses and
malformed XML as failures rather than silently fixing them for the baseline.
If the run was killed, retain the partial artifacts and identify completed cases
from their per-image records before deciding what to rerun.

Download only the small generation folder to the Mac. Use a new comparison
directory outside Git. Check each raw-response and SVG SHA-256 against its record
before rendering and again after the comparison. The raw `.txt` is model output;
the `.svg` is an extracted document, not a hand-corrected version. Never replace
either with a repaired program.

## Render separately

The generation runner checks XML but does not render SVG. A separate rendering
step is still required. Use a renderer configured to deny network requests,
external files and scripting, with a timeout and bounded raster dimensions.
Generated SVG is untrusted: inspect/reject scripts, external references, embedded
raster images and `foreignObject` content before rendering. XML well-formedness
alone does not enforce these rules. Do not open unreviewed SVG directly in a
browser that can fetch resources. Keep renderer logs and failures alongside the
new previews, without rewriting the source SVG to make it pass.

Use the full original image beside the new rendered image, preserving aspect
ratio. Record the renderer/version, output dimensions and any scaling. Missing
fonts or unsupported SVG features are rendering limitations and should be noted.
Do not treat this as Tectonic compilation: SVG and LaTeX use different renderers.
No automated SVG renderer or review gallery is included in this pilot yet.

## Factual checks for the same five originals

| Case | Check against original | Current documentation status |
| --- | --- | --- |
| 17 | Curve identities, legend colors/styles, axis scales, trends and sampled visible values | Not reviewed here |
| 30 | Both panels, geometry, labels and spatial relationships | Not reviewed here |
| 62 | Node/group labels, directed connections, arrow endpoints and grouping | Not reviewed here |
| 65 | Both bar-chart panels, six displayed values, ticks, category labels and clipping | Not reviewed here |
| 91 | Region boundaries, arrow direction/attachment and formula labels | Not reviewed here |

Assign each case `usable`, `needs_correction`, or `failed`, with concrete
observations and reviewer identity. Keep generation validity, rendering success
and factual review as separate fields. For curves, distinguish visible values
estimated from a raster from unavailable underlying data; never claim an exact
recovery of data not present in the image. For diagrams, verify each visible edge
rather than relying on overall image similarity.

Compare with unchanged earlier renders where available, recording which model,
backend, image preprocessing and output budget produced each one. The experiments
have different output languages and settings; five reviewed development cases
cannot establish general benchmark superiority. Manual repairs belong in a new
branch with a source hash and must be excluded from automated baseline counts.

## Before any training-data use

Successful SVGs are image-SVG candidates, not image-TikZ pairs. SVG-to-TikZ
conversion would require a separately evaluated method. Any future TikZ training
pair still needs compilation, a render, scientific review and traceable provenance.
Keep development figures and paper/duplicate-related examples out of held-out
evaluation data. Revisit licensing before redistribution. No 10k-pair scaling or
TikZilla fine-tuning is authorized or implemented by this documentation change.

## Completed review: 500-case pilot and six-case retry

The [13 December 2026 quality report](reports/vfig-pilot-quality-review.md)
audits the later 500-case pilot and targeted 16k retry, including 33 visual
comparisons, illustrated failures, limitations and the fine-tuning recommendation.
It is a separate completed review; the five-case protocol above remains the
original review plan.
