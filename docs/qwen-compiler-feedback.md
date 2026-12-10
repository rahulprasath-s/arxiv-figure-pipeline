# Automatic Qwen27B compiler-feedback repair

`repair_qwen27b_compile.py` and its separate eager-mode version,
`repair_qwen27b_compile_eager.py`, repair a previously generated program using the
original image, the unchanged reviewed description, the failed code and saved
compiler diagnostics. No hand-edited replacement program is supplied.

The original runner is retained for reproducing the initial configuration. Use
the eager runner for the current single-figure experiments. Eager mode disables
`torch.compile` and CUDA graphs; lower-level kernels may still JIT-compile.

## Inputs and preflight

Keep these scripts next to the tracked `generate_image65_qwen27b.py` and its
sibling helpers. Both use the same pinned Qwen3.5-27B revision and memory checks
as the generation workflow: one BF16 GPU with at least 75 GiB total and 65 GiB
free memory, such as a 96 GB RTX PRO 6000 or an 80 GB A100. Do not select the 40 GB
A100 models or 48 GB A40 cards for this configuration.

Required arguments are `--trial`, `--reference`, `--feedback`, `--raw`, `--model`
and `--output`; `--derived` supplies the chart-crop root where needed. Additional
previous-run directories can be included with repeated `--protect` arguments.
Run with `--check-only` before requesting a GPU.

The trial supplies the previously reviewed description. The reference directory
must contain the generation checkpoint, its source/raw files and run config.
The feedback JSON records the image ID, pilot number, failed source SHA256,
reference config SHA256, `status: compilation_failed`, `compiler_errors` and
optional `compiler_context`. Those identities and artifact hashes must agree.

The preflight loads the processor, verifies the original RGB identity, prepares
the image/prompt and checks the context budget. It does not load model weights,
write outputs or initialize the vLLM engine. Keep the default native-aspect image
processing and non-thinking sampling recorded in the run configuration.

## Version preservation

Outputs must go into a NEW directory outside all protected input paths. An
existing directory is refused, including one left by an interrupted startup.
Choose a new numbered output version when retrying, and protect the earlier
folder. Source hashes are checked after successful generation. Generated code is
recorded as uncompiled, visually unreviewed and not accepted for training.

Compile the new program unchanged with `compile_reconstruction_batch.py`, then
review the rendered figure against the original. Never replace the best compiling
version merely because a newer generation completed.

## Runtime observation

Two recorded attempts stalled during startup on `a2843`, including one with eager
mode enabled. A subsequent eager run on `a2143` completed and produced a repair
that compiled. This supports investigating a node-specific runtime issue; it does
not establish its cause or prove that graph compilation was responsible. Preserve
logs, inspect accounting with `sacct`, and do not keep extending time limits or
resubmitting the same stalled configuration without diagnosis. Use unambiguous
Slurm walltime strings such as `00:20:00`.

Tests use temporary originals, provenance fixtures and a fake GPU/processor
engine. They verify the full preflight and output path without network access,
model weights or real GPU allocation.
