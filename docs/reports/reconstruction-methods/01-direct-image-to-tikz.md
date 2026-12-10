# Method 1: Direct image-to-TikZ reconstruction with dedicated models

**Project:** Scientific-figure reconstruction for synthetic TikZ training data

**Report date:** 10 December 2026

**Primary evaluated model:** `nllg/EdiTikZ-9B`

**Status:** The tested direct-generation configuration did not produce sufficiently reliable pairs for bulk dataset construction.

## 1. Executive conclusion

The supervisor's first suggestion was to use a dedicated inverse-graphics model to reconstruct scientific figures directly into TikZ. We tested EdiTikZ, with the original 100-image EdiTikZ-9B reconstruction pilot providing the main quantitative evidence.

Of the **100 untouched original outputs, 53 compiled**. An assistant visual/scientific audit judged **1 provisionally usable**, **5 in need of correction**, and **47 compiled outputs unsuitable**. Another **47 did not compile**, including 39 outputs that hit the token limit. The provisional pass still needs human confirmation. Manual repairs and later regeneration attempts are excluded from these baseline counts. [M1-S1]

> **Suggested supervisor/PPT wording:** “Direct EdiTikZ-9B reconstruction was unsuccessful as a reliable automatic pair-generation pipeline in our 100-image pilot. Although 53 outputs compiled, only one was provisionally usable without correction. We therefore did not scale this configuration to the planned 10,000 training pairs.”

This is evidence about the tested checkpoint, inputs, decoding and evaluation. It does **not** establish that every dedicated image-to-TikZ model, a larger token budget, or the general inverse-graphics approach cannot work. DeTikZify alternatives suggested by the supervisor were not all evaluated in this report.

## 2. Research objective and dataset context

The target is approximately **10,000 scientifically faithful image–TikZ pairs**, followed by LoRA fine-tuning of the TikZilla model and a separate evaluation of whether reconstruction improves. No fine-tuning improvement has been demonstrated in these experiments.

The source collection contains 80,000 candidate assets from arXiv. Screening and reviewed overrides produced a published subset of 61,215 keep candidates, including one chart-only crop. These are candidate figures, not certified clean images or accepted image–code pairs. No TikZ indicators were found in the scanned sources, which does not prove that TikZ is unavailable everywhere. The source figures do not provide ground-truth TikZ targets for this reconstruction evaluation. [M1-S5]

## 3. Proposed method and actual implementation

```text
Original scientific figure
    -> dedicated EdiTikZ reconstruction model
    -> generated standalone TikZ/PGFPlots
    -> compilation
    -> rendered reconstruction
    -> original-versus-render visual/scientific review
    -> accept, revise, or reject
```

Exploratory 20-image runs with EdiTikZ-4B and EdiTikZ-9B preceded the main pilot. Their saved-generation counts are not treated here as equivalent quality measurements. The primary baseline is the explicitly recorded **100-image reconstruction-mode run**. [M1-S2]

| Setting | Main 100-image baseline |
| --- | --- |
| Model | `nllg/EdiTikZ-9B` |
| Pinned revision | `3068aa294b354af4c589a7f5067d3ea5368baa8e` |
| Task | Reconstruction; `<TASK_RECONSTRUCTION>` workflow |
| Input processing | Verified original RGB pixels, then 448 × 448 bicubic resize |
| Maximum output | 4,096 new tokens |
| Decoding | Sampling; temperature 0.2, top-p 0.9, top-k 50, repetition penalty 1.0 |
| Precision/backend | BF16, Transformers with SDPA |
| Evaluation denominator | All 100 original generations, including failed/truncated outputs |
| Excluded from baseline | Human/assistant code repairs, subsequent retries and repaired renders |

The square resize and output cap are experimental limitations. We have not isolated their effects through controlled ablations. The reproducible settings are in the baseline run configuration. [M1-S2]

## 4. Evaluation criteria

An output had to satisfy more than syntax:

1. A complete, untruncated program that compiles.
2. Essential panels, series, shapes and diagram connections preserved.
3. Correct scientific labels, units and scales.
4. No major numerical, trend, uncertainty or formula errors.
5. No severe overlap, clipping or missing essential content.

Font/style differences alone were tolerated. Review was an assistant raster audit against the originals, not recovery of underlying scientific data or an independently human-validated benchmark. [M1-S1]

## 5. Quantitative results

### Technical outcome

| Measure | Count | Fraction of the 100-image pilot |
| --- | ---: | ---: |
| Original generations saved | 100 | 100% |
| Compiled | 53 | 53% |
| Compilation failed | 47 | 47% |
| Hit output-token limit | 39 | 39% |

**Do not add truncations to compilation failures:** all 39 truncated outputs are already included in the 47 failed compilations. [M1-S1, M1-S2]

### Mutually exclusive final audit categories

| Outcome | Count | Meaning |
| --- | ---: | --- |
| Rejected: truncated | 39 | Incomplete output; not usable as-is |
| Rejected: other compilation failure | 8 | Nontruncated program still failed compilation |
| Rejected: visual/scientific errors | 47 | Compiled, but essential content or readability was wrong |
| Needs correction | 5 | IDs 40, 49, 69, 75 and 98; not accepted as-is |
| Provisionally usable | 1 | ID 76; independent human confirmation still pending |
| **Total** | **100** | No failed outputs removed from the denominator |

“1/100 provisionally usable” is a pilot audit result, **not a validated model accuracy score or a guaranteed production yield**. [M1-S1]

## 6. Example A: Image 65 — bar charts reconstructed incorrectly

**Target:** Two three-category bar charts. Left values: 28.9%, 44.1%, 60.0%. Right values: 2.91, 3.04, 3.75. Categories are `Qwen + Search`, `VA (w/o GRPO)` and `VA (Full)`.

**Original**

![Original image 65: two bar-chart panels](assets/image065-original.jpg)

**Untouched direct EdiTikZ baseline**

![Direct EdiTikZ image 65 baseline](assets/image065-direct-editikz.png)

The left bars became a connected line, while the right panel was largely an annotated empty axis. Method labels were corrupted, numerical display changed and the titles/axis labels overlapped. This output **compiled**, but did not preserve the figure's scientific presentation. It was rejected. [M1-S3, image 65]

**Slide takeaway:** A successful LaTeX build can still encode the wrong figure type and labels.

## 7. Example B: Image 91 — missing mathematical factors

**Original**

![Original image 91 with rho factors](assets/image091-original.jpg)

**Untouched direct EdiTikZ baseline**

![Direct EdiTikZ image 91 missing rho factors](assets/image091-direct-editikz.png)

The original arrow labels include `(H/2)ρ` and `(W/2)ρ`. The generated labels omitted **ρ** from both expressions. Geometry and legend placement also differed. This compiled output was rejected for scientific-content errors, not merely aesthetic differences. [M1-S3, image 91]

**Slide takeaway:** Small missing symbols can change scientific meaning even when the broad diagram looks recognizable.

## 8. Positive control: Image 76

**Original**

![Original image 76](assets/image076-original.jpg)

**Untouched direct EdiTikZ baseline**

![Provisionally usable direct EdiTikZ image 76](assets/image076-direct-editikz.png)

The audit judged this example provisionally usable because the three series, sampled rejection rates, bandwidth labels, title and nominal alpha reference were preserved. Style differed and a minor unlabeled guide line was omitted. It remains provisional, with human confirmation pending. Including it prevents the report from implying that all 100 outputs failed identically. [M1-S3, image 76]

## 9. Failure patterns and interpretation

| Observed problem | Consequence for a synthetic training pair |
| --- | --- |
| Truncation | No complete target program |
| Syntax/library/backend failure | No reliable rendered target until resolved |
| Wrong chart type or missing panels | Code supervises a different figure from the input |
| Changed formulas, values, units or legends | Scientifically incorrect supervision |
| Severe overlap or clipped labels | Essential content cannot be read faithfully |
| Superficial resemblance | Can hide missing series or incorrect structure |

Not all failures are purely model-reasoning failures. For example, the baseline image 62 attempted a `quantikz2` TikZ library that the compiler could not find, and image 68 encountered a shading/backend error. These count as unusable in the tested end-to-end setup; they are not proof that no compatible environment could compile the source. [M1-S3]

Increasing the token budget might reduce truncation, but would not by itself fix the 47 rendered outputs with visual/scientific errors. That is a hypothesis for future testing, not an already demonstrated remedy.

## 10. Decision and next research direction

We did not use this direct-generation configuration to produce 10,000 training targets. We moved to description-first conditioning to test whether explicit values, labels and structure could improve fidelity. Any manual repairs remain useful debugging examples but cannot be counted as untouched model successes.

**Defensible conclusion:** The current direct EdiTikZ-9B pipeline failed our reliability target for automatic dataset creation. We do not conclude that EdiTikZ is universally incapable of reconstruction or that the supervisor's entire first suggestion has been exhausted.

## 11. Suggested PowerPoint sequence

| Slide | Main message | Evidence/visual |
| --- | --- | --- |
| 1 | Goal: faithful synthetic image–TikZ pairs | Pipeline and 10k target |
| 2 | Direct reconstruction experiment | Model/settings table |
| 3 | Compilation is insufficient | 53 compiled vs 1 provisional pass |
| 4 | Chart-content failure | Image 65 original vs baseline |
| 5 | Scientific-symbol failure | Image 91 original vs baseline |
| 6 | Limited success and caveats | Image 76 and audit limitations |
| 7 | Decision: change the pipeline before scaling | Bridge to Method 2 |

## 12. Evidence and reusable assets

- **M1-S1:** [Baseline audit summary](evidence/tikz-reconstruction--pilot-100--baseline-usability-audit-001--summary.json).
- **M1-S2:** [Original run configuration](evidence/tikz-reconstruction--pilot-100--baseline-mirror--run_config.json) and [generation summary](evidence/tikz-reconstruction--pilot-100--baseline-mirror--summary.json).
- **M1-S3:** [Per-image audit records](evidence/tikz-reconstruction--pilot-100--baseline-usability-audit-001--audit.json).
- **M1-S4:** [Untouched baseline compilation results](evidence/tikz-reconstruction--pilot-100--validation-baseline-100--compilation_results.json) and [illustrated failure examples](01-direct-image-to-tikz.md).
- **M1-S5:** [Keep-only publication verification](evidence/arxiv-curation--publish-curated-001--verification.json).
- Images are byte-identical copies in this report folder's `assets/` directory. [Asset provenance](asset-provenance.json) records their original locations and hashes.

The images and audits document the tested configuration. They are not ground-truth recovered data, and they should not be presented as a general benchmark of every suggested model.
