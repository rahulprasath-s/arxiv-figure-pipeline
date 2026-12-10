# Method 2: Description-first image-to-TikZ reconstruction

**Project:** Scientific-figure reconstruction for synthetic TikZ training data

**Report date:** 10 December 2026

**Models tested:** Qwen2.5-VL-7B, Qwen3.5-27B and EdiTikZ-9B

**Status:** The tested pipeline has not yet produced a reviewed, accepted end-to-end training pair. Some description and code-repair steps improved, but the reliability target was not met.

## 1. Executive conclusion

The supervisor's second suggestion was to describe a figure first, then use the **original image plus that description** to generate its reconstruction code. We tested this idea through full-figure descriptions, crop-based observations, smaller extraction tasks, a stronger 27B VLM and an image-plus-description code-generation case study.

The description stage often introduced wrong numbers, orientations, geometry or connections. Smaller tasks and the stronger model improved some fragments, particularly diagram topology and the bar-chart extraction for image 65. On that image, description conditioning improved EdiTikZ's numerical/textual content, and Qwen27B plus automatic compiler feedback eventually produced a compiling program. However, the rendered result still omitted category labels and clipped bars. The next visual-refinement attempt regressed into a program that failed compilation. [M2-S1–M2-S8]

> **Suggested supervisor/PPT wording:** “Our tested description-first pipeline did not yet yield reliable, accepted image–TikZ pairs. Structured descriptions improved some labels and values, but factual extraction errors, code-generation failures and visual regressions prevented scaling. We observed partial progress, not a complete failure of every component.”

**Important reporting boundary:** The last follow-up compiler-repair job, **5165232**, was submitted, but its output has not been supplied and reviewed in the evidence used here. Its outcome is **unverified**, not counted as another failure. This report must be updated after that result is compiled and inspected.

## 2. What the method means

```text
Original figure
    -> VLM description / structured observations
    -> original image + description
    -> code generator
    -> standalone TikZ/PGFPlots
    -> compile and render
    -> compare with original
```

The description should make labels, values, layout and connections explicit. It is an intermediate specification, not automatically ground truth. If it is wrong, the generator may reproduce or amplify the error.

The supervisor also suggested an SVG-based paper, VFIG, as motivation. This experiment targets TikZ, uses different models and does not replicate that paper's full method or benchmark. Its reported SVG results are not used as evidence for our TikZ outcome.

We later added compiler-error repair and render-based feedback. Those steps overlap with the supervisor's **fourth suggestion, test-time refinement**. Their results should be distinguished from the initial description-first generation rather than presented as a pure two-stage baseline.

## 3. Scope: what was actually tested

| Stage | Evaluation scope | What it establishes |
| --- | --- | --- |
| Full-image descriptions | 20 development figures, reviewed individually | Description-stage factual quality |
| Crop-based structured observations | Five figures, 15 views | Whether focused views recover useful information |
| Small task-specific extraction, 7B | Same five figures, 16 tasks | Completeness and accuracy of narrower requests |
| Same small tasks, 27B | Five figures, 16 tasks | Practical stronger-model comparison |
| Image + description → TikZ | Image 65, with multiple generator/repair branches | A worked end-to-end development case |

**We did not run and review description-conditioned TikZ generation on all 20 figures or all five extraction figures.** The detailed end-to-end result is one figure, not a dataset-wide success rate. These are development cases from an already inspected pilot, not a held-out evaluation. Review judgments are assistant assessments; independent human validation remains pending. [M2-S1–M2-S4]

## 4. Full-figure descriptions: technically complete, often factually wrong

All 20 Qwen2.5-VL-7B descriptions were saved and reviewed. Their semantic status was:

| Description verdict | Count |
| --- | ---: |
| Major revision needed | 15 |
| Moderate revision needed | 3 |
| Minor revision needed | 1 |
| Ready with advisories | 1 |
| **Total** | **20** |

Image 91 was provisionally suitable for a description-conditioned experiment with advisories; this was **not** acceptance of an image–TikZ pair. Image 65 was the minor-revision case. [M2-S1]

### Example: Image 17 — a description can invert the scientific trend

![Image 17 original curve plot](assets/image017-original.jpg)

The first description invented seven samples per series instead of the three visible x positions, reversed solid/dashed parameter mapping, and described positive increasing values for solid curves that were negative and decreasing overall. An apparently detailed caption would therefore guide reconstruction toward scientifically incorrect curves. Review correction notes contain visual estimates, not recovered original numerical data. [M2-S1, image 17]

### Example: Image 62 — text recognition is not correct topology

![Image 62 original scientific workflow](assets/image062-original.jpg)

The initial description placed Classical/Quantum groups left/right instead of top/bottom, miscounted boxes, omitted explicit fan-out/fan-in connections and expanded acronyms using unsupported interpretations. Correct box text alone was insufficient for faithful reconstruction. [M2-S1, image 62]

## 5. Focused crops and smaller extraction tasks

The five development figures were IDs **17, 30, 62, 65 and 91**.

### Crop-based observations: 15 views

| Outcome | Count |
| --- | ---: |
| Factual errors | 9 |
| Usable fragments | 2 |
| Needs revision | 1 |
| Truncated/invalid | 3 |

All three image-65 views were truncated. Useful fragments included a legend detail and one formula crop; **no complete figure-description bundle was accepted**. These crops were review-guided annotations, not automatically detected panels. [M2-S2]

### Small task-specific observations: 16 tasks with 7B

| Outcome | Count |
| --- | ---: |
| Pass for the requested task | 2 |
| Pass with advisory | 1 |
| Needs revision | 5 |
| Factual errors | 8 |

All 16 outputs were structurally valid and untruncated. That solved a formatting/completeness problem, but not the main factual problem. The bar values for image 65 were correct, yet both panels were still described as horizontal rather than vertical. Curve samples and several diagram connections remained wrong. **No complete image description was accepted as-is.** [M2-S3]

Task-level pass fractions across the crop and compact-task runs are not directly comparable: the tasks, schemas and number of requests changed together.

## 6. Stronger VLM: Qwen3.5-27B

The pinned model revision was `81a287ca484a5e71148f5beb7f367bb5286d70f9`. It processed the same 16 small tasks. Native vision processing and non-thinking sampling differed from the 7B run, so this was not a model-size-only causal comparison. [M2-S4]

| 27B task verdict | Count |
| --- | ---: |
| Pass for the task | 5 |
| Pass with advisory | 2 |
| Needs revision | 5 |
| Factual errors | 3 |
| Truncated/invalid | 1 |
| **Total** | **16** |

The failed task was **`091-regions`**, which reached its 768-token output limit; it was one failure counted as both invalid and truncated, not two failures.

The stronger model improved box placement and the main connections in image 62. It corrected image 65's orientation to vertical and retained all six printed values. Nevertheless, **neither model produced an accepted curve-value extraction for image 17: 0/4 curve tasks for each**. Some reduced factual-error counts reflected abstention/placeholders rather than recovered coordinates. No full set of five reconstruction specifications was accepted. [M2-S4]

## 7. Image 65: exact description used for generation

This two-panel bar chart was selected because its printed values were reliably extracted.

| Method | External Link Validity | Neutrality Score |
| --- | ---: | ---: |
| Qwen + Search | 28.9% | 2.91 |
| VA (w/o GRPO) | 44.1% | 3.04 |
| VA (Full) | 60.0% | 3.75 |

The 27B output wrapped three right-panel strings as `data_values: [number]`. A separate mechanical transformation removed **only those wrappers**. It did not change numerical spelling, categories, orientation or other fields. The original extraction records were preserved. [M2-S5]

![Image 65 original target](assets/image065-original.jpg)

## 8. Controlled description-conditioning trial with EdiTikZ

A fresh image-only control and an image-plus-description arm used the same EdiTikZ revision, vLLM backend, seed 107, temperature 0.2, top-p 0.9, top-k 50 and 4,096-token budget. Both received the same 448 × 448 image. The guided prompt appended the cleaned description. This fresh control is distinct from the original 100-image baseline. [M2-S5]

### Fresh image-only control

![Fresh EdiTikZ image-only control](assets/image065-fresh-editikz-image-only.png)

### Image plus description

![EdiTikZ with cleaned description](assets/image065-editikz-with-description.png)

| Property | Fresh image-only control | Image plus description |
| --- | --- | --- |
| Compilation | Passed | Passed |
| Six underlying values | Left values altered; right annotations rounded | All six values preserved in source |
| Category strings/right y-axis title | Corrupted categories; wrong axis title | Correct strings and Neutrality Score |
| Layout | Titles overlap; duplicate left bar | Titles overlap; duplicate/clipped bars |
| Essential category labels | Incomplete | Right third category label missing |
| Accepted training pair | No | No |

Description conditioning **helped** content fidelity in this example. The failure was that the resulting figure still did not meet the full correctness/legibility threshold. It would be inaccurate to say the description had no benefit. [M2-S5]

## 9. Qwen27B as the code generator

We reused the original image and identical description with Qwen3.5-27B. This fresh run supplied **no previous TikZ or feedback**. Native aspect ratio, prompt, non-thinking sampling and an 8,192-token budget differed from EdiTikZ, so this is a practical generator comparison rather than an isolated model ablation. [M2-S6]

The first program preserved the six source values and labels but failed PGFPlots compilation in the second panel. It also left the left highlight gray and omitted the Method labels. **No render exists for that first Qwen generation.** [M2-S6]

### Automatic compiler-error repair: partial success

The model then received the original image, description, previous code and compiler diagnostics. The successful eager-mode retry, job 5161178, completed in 3m19s and produced a program that compiled without manual TikZ edits.

![Qwen27B automatic compiler repair](assets/image065-qwen27b-compiler-repair.png)

What improved:

- The previous compiler error was resolved.
- Both numeric triples were preserved.
- Exactly three bars per panel remained, with an orange-red third bar.
- Titles and y-axis labels were correct and did not overlap.

What remained wrong:

- `VA (Full)` was missing from both x-axes.
- Outer bars were clipped and offset from their category ticks.
- Both Method labels were absent.
- Left annotations omitted percent signs and the `60.0%` formatting.
- Right tick labeling and minor styling differed from the target.

**Result:** compiling and substantially more recognizable, but still not accepted for training. [M2-S7]

## 10. Render feedback: a regression rather than a new rendered success

Job 5165171 supplied the original image, the previous render, previous code, description and targeted visual feedback. It completed without truncation. However:

1. The raw `.tex` contained an explanation and Markdown fences. Our legacy extractor did not remove the prefix, so raw compilation failed.
2. A separate copy of the exact LaTeX block was tested without changing any code inside it.
3. That copy also failed: a whitespace-delimited table split `Qwen + Search`, leaving the undefined symbolic coordinate `Qwen`.
4. The source retained abandoned alternative plotting attempts and introduced risks of duplicate bars and metadata-driven `0/1` annotations.

**There is no new rendered image for this visual-refinement stage.** In a presentation, show a compiler-error panel rather than reusing the previous render and labeling it as the new output. [M2-S8]

Representative compiler diagnostic:

```text
Package pgfplots Error: the input coordinate `Qwen' has not been defined
with symbolic x coords={Qwen + Search, VA (w/o GRPO), VA (Full)}.
```

This stage failed to improve upon the earlier compiling program. The earlier version was preserved. A subsequent compiler repair with retained visual requirements was prepared and submitted as job 5165232; its unreviewed output is outside this report's conclusions.

## 11. Failure categories: keep model quality separate from infrastructure

| Category | Observed example | Interpretation |
| --- | --- | --- |
| Perception/extraction | Invented curve samples; wrong orientation/connections | Intermediate specification is unreliable |
| Code synthesis | Invalid coordinates/table syntax; multiple alternative plots | Correct descriptions do not guarantee executable programs |
| Formatting/extraction pipeline | Prose and fences retained in `.tex` | Our parser also needs robust response handling |
| Visual layout | Missing ticks, clipping, absent annotations | Compiling does not guarantee faithful supervision |
| Feedback regression | New refinement fails after previous program compiled | Retain best validated version; do not blindly take latest |
| Runtime/cluster | Startup timeouts on a2843; queue delays | Infrastructure delays, not evidence that description-first reasoning failed |
| Local TeX setup | Cache access/missing format resources | Environment failures; resolved before judging the successful compiler repair |

Eager mode alone did not resolve the startup stall on a2843; the later run succeeded on a2143. The root cause was not established. These delays should not be added to model semantic-error counts.

## 12. What we can and cannot conclude

**Supported:** The tested workflow has not yet delivered a reviewed accepted pair or demonstrated scalable reliability. We should not use it to create 10,000 unverified labels for LoRA training.

**Also supported:** Structured descriptions and a stronger VLM improved some factual components. Automatic compiler feedback repaired a real syntax failure. These improvements are useful engineering evidence even though the full target was not reached.

**Not supported:** “Description-first reconstruction can never work,” “VFIG's result is disproven,” “the 27B model cannot code,” or “we measured zero accuracy on 20 generated TikZ figures.” We did not perform those experiments.

We did not run a full independent VLM-judge acceptance pipeline, MCTS/tree search or a multi-agent reconstruction system. The feedback attempts here are a limited extension toward test-time refinement, not a complete evaluation of the supervisor's remaining suggestions.

**Current decision:** Mark Method 2 as **unsuccessful for the current automatic dataset-generation objective**, preserve all versions and document the outstanding follow-up. No 10k-pair dataset or TikZilla fine-tuning gain has been demonstrated by this method.

## 13. Suggested PowerPoint sequence

| Slide | Main message | Evidence/visual |
| --- | --- | --- |
| 1 | Why add a description? | Two-stage pipeline |
| 2 | Description quality bottleneck | 20-description verdict table |
| 3 | Structured crops/tasks help only partly | 15-view and 16-task results |
| 4 | Stronger VLM improves fragments | Image 62 topology and image 65 values |
| 5 | Description conditioning helps content | Image 65 fresh control vs guided EdiTikZ |
| 6 | Automatic compiler repair can work | Qwen27B successful repair render |
| 7 | Visual feedback can regress | Compiler-error excerpt; explicitly no new render |
| 8 | Why we did not scale | No accepted pair; experimental limits; follow-up unverified |

## 14. Evidence and presentation assets

- **M2-S1:** [20-description summary](evidence/tikz-reconstruction--description-first-001--description-review-001--summary.json) and [per-image findings](evidence/tikz-reconstruction--description-first-001--description-review-001--review.json).
- **M2-S2:** [Five-image crop review](evidence/tikz-reconstruction--description-first-001--crop-review-001--summary.json).
- **M2-S3:** [Small-task 7B review](evidence/tikz-reconstruction--description-first-001--small-task-review-001--summary.json).
- **M2-S4:** [Same-task 27B comparison](evidence/tikz-reconstruction--description-first-001--review-27b-001--summary.json).
- **M2-S5:** [Image 65 normalized description](evidence/tikz-reconstruction--description-first-001--image65-description-trial-001--inputs--image65-description.json), [ablation configuration](evidence/tikz-reconstruction--description-first-001--image65-description-trial-001--run-001--run_config.json) and [comparison findings](evidence/tikz-reconstruction--description-first-001--image65-description-trial-001--review-001--review.json).
- **M2-S6:** [Fresh Qwen27B generation review](evidence/tikz-reconstruction--description-first-001--image65-qwen27b-review-001--review.json) and [generation configuration](evidence/tikz-reconstruction--description-first-001--image65-qwen27b-generation-001--run_config.json).
- **M2-S7:** [Successful automatic compiler-repair review](evidence/tikz-reconstruction--description-first-001--image65-qwen27b-repair003-review-001--review.json) and [render comparison](02-description-first-reconstruction.md).
- **M2-S8:** [Visual-refinement regression review](evidence/tikz-reconstruction--description-first-001--image65-qwen27b-visual-review-001--review.json) and [failure walkthrough](02-description-first-reconstruction.md).
- [Asset provenance](asset-provenance.json) lists byte-identical original/render copies for later PowerPoint construction.

**Presentation caution:** Do not call a generation successful merely because the GPU job exited with code 0. Generation completion, compilation, factual fidelity and training-pair acceptance are separate checks.
