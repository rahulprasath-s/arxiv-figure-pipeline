# Compiler repair while retaining visual refinement requirements

`repair_qwen27b_visual_compile.py` repairs a failed visual-refinement program. It
supplies the original image, unchanged reviewed description, failed program,
compiler errors and the previously reviewed visual requirements. It asks for one
coherent implementation and exactly three bars per panel for this image 65
experiment. No corrected TikZ is written by hand.

## Provenance package

The reference can be a new input package containing the exact generated LaTeX
block, copied verbatim from the raw response. Keep its raw model answer,
checkpoint, `results.jsonl`, normalization receipt and a new run config with the
parent generation/config hashes. Never modify the original raw output or an
existing reference directory to add these records.

Feedback must bind the reference code/configuration hashes to its actual failed
compilation, identify the figure and contain nonempty `compiler_errors` and
`visual_requirements` lists. Keep raw-wrapper diagnostics distinct from errors
reported for the extracted program; a normalized source has its own SHA256.

Arguments are `--trial`, `--reference`, `--feedback`, `--raw`, `--model`, a NEW
`--output`, optional `--derived` and repeated `--protect`. Run `--check-only`
before inference. GPU requirements, pinned weights and eager execution follow
the [compiler-feedback workflow](qwen-compiler-feedback.md). This repair uses
only the original image; the last render's reviewed requirements are provided as
text, rather than pretending that the failed program produced a new image.

## Strict response extraction

The runner preserves the complete raw answer before attempting document
extraction. It accepts a single complete standalone document, with optional
surrounding prose or one `latex`/`tex` fence. The selected substring is copied
verbatim; no LaTeX commands, numbers or plotting logic are edited by extraction.
Multiple code blocks, multiple documents or an incomplete document are rejected.

If extraction fails, the raw answer remains available, but no successful results
manifest or summary is written. Keep that folder as an interrupted/failed version
and choose a new output directory for another attempt. Do not interpret absence
of a results record as permission to overwrite the raw answer.

After generation, compile the unchanged extracted document and inspect all PDF
pages against the original and the previous render. Compiler repair, visual
accuracy and training-pair acceptance remain separate statuses. No outcome for a
newly submitted repair is claimed until these checks finish.

Unit tests cover wrapper handling, verbatim extraction, ambiguity/incompleteness,
retained visual requirements, input preservation, fake inference output hashes,
and retention of a raw answer when extraction fails. No credentials, original
images, model outputs or real feedback packages belong in Git.
