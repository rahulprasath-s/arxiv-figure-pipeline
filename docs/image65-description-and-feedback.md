# Versioned image 65 description and render-feedback trials

These scripts investigate reconstruction failures on a development example. Saved
code is not ground-truth TikZ, and successful compilation is not scientific
validation. No output is automatically accepted as a training pair.

## Description conditioning

`trial_image65_description.py` derives a description package from the reviewed
27B left/right bar extractions. It strips only unambiguous `data_values: [number]`
wrappers, preserving numerical spelling and every other field. Wrong orientations
or ambiguous values fail validation rather than being silently corrected.

Use `--manifest`, `--raw`, `--derived` if required, `--model`, `--extractions`,
`--baseline`, `--description`, and a separate `--output`. The description must
exactly match the package mechanically derived from those source records. Pass
`--check-only` before inference. All sibling helper scripts must remain available.

The image-only and image-plus-description arms share a prompt prefix, seed,
backend and sampling settings. Both use the EdiTikZ reconstruction task token and
448x448 bicubic image preprocessing. The additional description is experimental
conditioning, not a guarantee of official training support.

## Render feedback

For fresh, image-grounded retries of reviewed pilot cases, use
`retry_editikz_feedback.py` and `configs/retry-editikz-feedback.sbatch`.
Each feedback JSONL record identifies `pilot_number`, `image_id`,
`baseline_tex_sha256`, and nonempty `feedback`. The runner checks these against
the original 100-case manifest and reference checkpoints before inference.
Run with `--check-only` first; this verifies inputs without loading weights.
The Slurm template requires `ARXIV_WORKSPACE` pointing to the cluster workspace;
transfer this runner alongside `run_editikz_curated.py` and its sibling helpers.
Choose a new `--output` for every retry. The default template output is a single
version and must be changed before resubmitting after an earlier attempt.
The runner saves raw responses, extracted LaTeX, prompts and provenance. Its
completion flag means generation finished, not that any training pair passed
compilation or factual review. This historical retry path is separate from the
VFIG SVG experiment.

`refine_image65_render.py` accepts `--trial`, `--inputs`, `--raw`, `--model`,
`--output`, optional `--derived`, and `--check-only`. It expects a versioned trial
with `inputs/image65-description.json`, `run-001/run_config.json`, and the guided
arm under `run-001/image_plus_description`.

The input folder contains `feedback.json` and `previous-render.png`. The feedback
package records `row`, `description`, `parent_tex_sha256`,
`parent_config_sha256`, `render_sha256`, and a list of `feedback` strings. Source
hashes and the unchanged trial description must match before inference. The
original target is image 1; the erroneous previous render is image 2. Both are
448x448 model inputs. The previous program and explicit error list are supplied
as text. This two-image conditioning is experimental.

The output must be a NEW folder outside all protected input folders. Never repair
a generated program in place. If a failed attempt leaves files behind, choose a
new output version. Source snapshots are checked again after generation.

## Compile unchanged programs

Use `compile_reconstruction_batch.py` with `--generated`, a separate `--output`,
`--originals` (the numbered original previews), and `--expected-count`:

```bash
python scripts/compile_reconstruction_batch.py \
  --generated /path/to/new-generation \
  --output /path/to/new-compilation \
  --originals /path/to/original-previews \
  --expected-count 1 --workers 1
```

Tectonic and Poppler must be on PATH. Cached TeX packages are used by default;
`--allow-package-downloads` explicitly permits fetching missing packages. The
compiler copies source code unchanged, checks identity/hashes and creates PDFs,
PNG previews, logs and a gallery. It never certifies visual quality.

In the recorded development trial, the description corrected numerical and label
content but the generated layout still had duplicate/clipped bars and overlapping
titles. The feedback retry removed required color definitions and otherwise
repeated the previous program, so it failed compilation. Neither result was
accepted. These observations concern one example and configuration, not a general
claim that description-first reconstruction cannot work.

Keep all input packages, generated programs, images, galleries and receipts
outside Git. Unit tests use temporary fixtures without GPUs or model weights.
