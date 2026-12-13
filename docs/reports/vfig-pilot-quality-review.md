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


## 3. Completion and artifact audit

### Overall counts

| Check | 500-case baseline | Six-case 16k retry |
| --- | ---: | ---: |
| Planned inputs | 500 | 6 |
| Saved generation records | 371 | 6 |
| Inputs without a saved generation | 129 | 0 |
| Generations reaching the token limit | 125 | 3 |
| Complete extracted SVG documents | 246 | 3 |
| Extracted SVGs with valid XML | 246 | 3 |
| Existing successful PNG previews | 197 | 3 |
| Original-image pixel hashes checked | 300 | 6 |
| Original-image pixel-hash mismatches | 0 | 0 |

For the baseline, **125/371 saved generations (33.7%)** hit the token limit and
had no complete extracted SVG. This is separate from the 129 inputs without a
saved generation. Generation records marked `success` mean inference returned
and saved a response; they do not mean the response was complete or correct.

### Per-shard accounting

The Slurm states below are from `sacct` for array job `5170792`. Counts describe
the saved artifact snapshot, including partial work in unfinished shards.

| Shard | Job state | Saved / 50 | Token limit reached | Complete SVGs | Saved PNG previews |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | COMPLETED | 50 | 18 | 32 | 32 |
| 1 | COMPLETED | 50 | 18 | 32 | 32 |
| 2 | TIMEOUT | 22 | 9 | 13 | 0 |
| 3 | COMPLETED | 50 | 16 | 34 | 34 |
| 4 | COMPLETED | 50 | 23 | 27 | 27 |
| 5 | COMPLETED | 50 | 16 | 34 | 34 |
| 6 | COMPLETED | 50 | 12 | 38 | 38 |
| 7 | TIMEOUT | 24 | 7 | 17 | 0 |
| 8 | NODE_FAIL | 0 | 0 | 0 | 0 |
| 9 | TIMEOUT | 25 | 6 | 19 | 0 |
| **Total** | | **371** | **125** | **246** | **197** |

The six completed shards cover 300 inputs: **197/300 rendered (65.7%)**, while
103 stopped at the token limit. Partial shards add 71 saved generations,
including **49 complete SVGs without saved render reviews**. These 49 are
unrendered candidates, not demonstrated render failures. No acceptance rate
should use them as failures merely because their preview is missing.

The separate retry job `5174701` completed in 25m 57s. Three of its six cases
rendered; the other three again exhausted the output budget. These six inputs
overlap the baseline, so their outputs must not be added as six new independent
examples or used to estimate a general 16k success rate.

### Integrity checks and their limits

All 249 extracted SVGs across both runs matched the SVG document in their saved
raw response and parsed as XML. Static inspection found no scripts, embedded
raster images, external references or event-handler attributes in these SVGs.
All 306 available original-image copies matched their recorded RGB pixel IDs.

The review used the existing PNG renders. It did not independently rerender the
SVGs, establish numeric ground truth from the original papers, or reconstruct
historical hashes absent from the generation records. The saved SVG snapshot
hashes identify the files inspected here; they do not independently certify the
original GPU execution or scientific correctness.


## 4. Visual review method and results

### Selection and rubric

Five already-rendered examples were sampled from each completed baseline shard
(0, 1, 3, 4, 5 and 6), using random seed `20261213`: **30 baseline comparisons**.
The selection contained 24 plots and six diagrams. All three rendered 16k retry
outputs were also inspected, giving **33 visual comparisons** in total.

Original and generated PNGs were compared side by side for visible series,
curve trends, panels, labels, operators, diagram connections, uncertainty marks,
and clipping. These are qualitative visual judgments, not automated similarity
scores or exact recovery of underlying data.

| Classification | Meaning |
| --- | --- |
| Promising candidate | Broad content is visibly retained; exact text/edge checks and final acceptance remain necessary. |
| Needs correction | Some useful structure survives, but identified errors prevent use as-is. Repair effort is not estimated. |
| Reject | Missing or altered scientific content, topology, or extensive layout damage makes the current output unsuitable as a faithful target. |

### Results

| Reviewed group | Promising candidate | Needs correction | Reject | Total |
| --- | ---: | ---: | ---: | ---: |
| Baseline, already-rendered sample | 1 | 6 | 23 | 30 |
| All rendered 16k retries | 0 | 1 | 2 | 3 |

The baseline classifications are:

- **Promising candidate:** 245.
- **Needs correction:** 79, 84, 158, 215, 252, 259.
- **Reject:** 11, 29, 36, 47, 49, 53, 61, 71, 151, 154, 169, 187, 203,
  233, 240, 264, 284, 292, 301, 308, 314, 317, 334.

For the retry, case 18 needs correction; cases 52 and 54 were rejected. A larger
token budget rescued complete documents in three selected cases, but none of
those three was accepted as-is after inspection.

This is a **conditional, stratified spot-check of already-rendered cases**, not a
representative estimate for all 500 inputs. Equal sampling per completed shard
also differs from weighting by each shard's render count. The one promising
example must not be reported as a measured 1/30 whole-pilot accuracy or used to
extrapolate how many accepted examples a larger run will produce.
