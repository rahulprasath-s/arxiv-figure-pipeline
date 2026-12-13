# VFIG pilot quality review: suitability for fine-tuning

**Review date:** 13 December 2026
**Experiments:** `vfig-pilot-500-001` and `vfig-retry-six-16k-001`
**Decision:** Do not use the unfiltered outputs as fine-tuning targets.

## 1. Main finding

The pilot demonstrates that VFIG can produce complete, renderable SVG documents,
but rendering success often hides incorrect scientific content. In a visual
spot-check of 30 already-rendered baseline outputs, 23 were rejected, six needed
correction, and one was a promising candidate requiring final verification.
None was accepted as a training pair in this review.

The evidence supports further curation and a small controlled experiment after
validation. It does not support a full fine-tune using the raw generated batch.
For DaTikZ/TikZilla training, there is an additional gap: the generated targets
are SVG, not TikZ. Correct TikZ targets, compilation and render validation would
still be required.

## 2. What was tested

This was **inference with the released VFIG-8B checkpoint**, not a fine-tuning
experiment. The model was asked to reconstruct an original figure as SVG.

| Setting | Baseline pilot | Targeted retry |
| --- | --- | --- |
| Model revision | `e77b35e0b88eaa2a339a49424d282ba6855e4f9f` | Same |
| Planned inputs | 500 figures | Six selected baseline cases: 15, 18, 20, 43, 52, 54 |
| Selection | Uniform sample without replacement from 61,215 keep candidates; seed `20261211` | Targeted cases, not a new random sample |
| Output budget | 8,192 new tokens per figure | 16,384 new tokens per figure |
| Decoding | Greedy, `do_sample=false` | Same |
| Precision / attention | BF16 / SDPA | Same |
| Output language | SVG | SVG |

The prompt was `Convert this figure into valid SVG code.` The baseline used ten
shards of 50 images, with a two-hour limit per job. Its manifest contains 396
figures classified as plots and 104 as diagrams; those classifications come from
the existing screening metadata, not a new manual category audit.

This review uses the saved records, responses, SVGs, original PNGs, render reports
and PNG previews copied from the cluster. It did not modify the source experiment,
repair generated code, rerun GPU inference or launch training. The original
[pilot runbook](../vfig-pilot.md) and [review protocol](../vfig-review.md) describe
the experiment boundaries.
