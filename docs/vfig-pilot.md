# VFIG five-image pilot

This experiment uses the authors' released
[VFIG-8B SFT+RL checkpoint](https://huggingface.co/XunmeiLiu/VFIG-8B)
for direct image-to-SVG generation. We did not train this checkpoint.
The model name is 8B; Hugging Face's total parameter display rounds to 9B.
Neither a paid Gemini API nor a new model-training job is needed for inference.

## Separate experiments

The [paper's Appendix A.2](https://arxiv.org/html/2603.24575v2#A1.SS2)
describes a Gemini-3-Pro describe-and-generate pipeline used to construct training
data. Running the released VFIG model is a different experiment, not a
reproduction of those two API stages. The
[official inference script](https://github.com/RAIVNLab/VFig/blob/4874af7d7d8276ea73567f751139c4a76acd5b1d/inference/inference.py)
uses direct image-to-SVG generation. The model card supplies the prompt used here.
SVG is not TikZ; no SVG-to-TikZ conversion or TikZilla training is implemented here.
The paper focuses on diagrams and explicitly excludes dense plots from its target
distribution. Our mixed five-case development set is a diagnostic test, not its benchmark.

## Download and read-only preflight

Use the existing separate Alex environment, with Transformers, PyTorch, Pillow,
Accelerate and huggingface_hub. Do not upgrade a working environment during an
active job. Transfer the scripts together; they import `vfig_inputs.py`.
On Alex, set `ARXIV_WORKSPACE` to your workspace directory outside this Git checkout.

```bash
python -B scripts/download_vfig.py \
  --model "$ARXIV_WORKSPACE/tikz-reconstruction/models/VFIG-8B"
```

Already downloaded models do not need another download. The downloader refuses
an existing directory and records one immutable revision before fetching files.
An interrupted download leaves that directory behind; do not delete it or resolve
`main` again to resume. Complete the same recorded revision with the Hub client.
`download_revision.txt` is provenance, not an independent cryptographic audit of weights.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B scripts/check_vfig_inputs.py \
  --model "$ARXIV_WORKSPACE/tikz-reconstruction/models/VFIG-8B" \
  --manifest "$ARXIV_WORKSPACE/tikz-reconstruction/description-first-manifest.jsonl" \
  --raw "$ARXIV_WORKSPACE/arxiv-curation/raw"
```

The preflight checks shard presence, architecture and recorded revision, then
verifies dimensions and RGB pixel hashes for cases **17, 30, 62, 65 and 91**.
It tokenizes all five original images without loading weights or writing outputs.
It does not prove that GPU inference will fit or complete. Previous models,
descriptions, repairs and original figures remain read-only inputs.
