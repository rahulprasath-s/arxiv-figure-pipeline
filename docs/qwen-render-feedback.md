# Qwen27B refinement from an original and its rendered reconstruction

`refine_qwen27b_render.py` supplies two images to the pinned Qwen3.5-27B model:

1. The original target, which is authoritative.
2. The previous rendered reconstruction, which contains reviewed errors.

The prompt also includes the previous code, the unchanged description and a list
of reviewed visual corrections. It asks for a full standalone vector program,
not a patch or raster embedding. Eager mode is enabled, image aspect ratios are
preserved, and vLLM is configured for two images per prompt. Image count, order,
shape and processor tokenization must be checked before submitting the job.

## Inputs

Arguments include `--trial`, `--reference`, `--feedback`, `--render`, `--raw`,
`--model` and a NEW `--output`, plus optional `--derived` and repeated `--protect`
folders. The reference must identify the previously compiled program. Feedback
contains `pilot_number`, `image_id`, `source_sha256`,
`reference_config_sha256`, `status: compiled`, `render_sha256`,
`render_dimensions`, and a nonempty `feedback` list.

The script checks parent-code/configuration hashes, description identity, render
bytes and dimensions, original RGB pixels and the model pin. Status fields are
provenance, not an independent compilation check; the caller must first compile
the parent program and review the render it actually produced. The saved source
and render must correspond. `--check-only` performs no output writes or inference.

## Review and regressions

Keep previous generations and renders outside the new output folder. Do not
select the latest generation automatically. The image 65 development refinement
completed without truncation but regressed: it included prose and fences in the
raw source and retained several abandoned alternative plotting attempts. Even a
separate verbatim code-block copy failed PGFPlots compilation because a
whitespace-delimited table split a multiword symbolic category into cells.

The earlier compiling program therefore remained the better baseline, despite
its missing labels and clipped bars. No training pair was accepted. This is one
reviewed development example, not a reconstruction success-rate estimate.

The legacy source extractor strips a fence only when it wraps the entire answer.
Do not treat a wrapper failure alone as a failure of the code inside. Test a
separate, documented verbatim code-block copy when appropriate, then preserve
both raw and extracted versions and their compiler results. A subsequent visual compiler-repair stage can retain the reviewed targets while
repairing syntax, using strict document extraction and preserving raw answers
when extraction is unsafe.

Tests verify actual request image order and native dimensions, eager/two-image
engine settings, parent/render tamper rejection, preflight nonmutation, protected
folder checks and recorded nonacceptance using a fake engine.
