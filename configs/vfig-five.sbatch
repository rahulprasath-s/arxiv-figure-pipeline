#!/bin/bash -l
#SBATCH --job-name=vfig-8b-five
#SBATCH --partition=a40,a100,rtxpro6k
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

set -euo pipefail
: "${ARXIV_WORKSPACE:?Export ARXIV_WORKSPACE to the workspace outside Git}"
: "${SLURM_JOB_ID:?Submit through sbatch}"
module load python/3.12-base
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

runner_root="$ARXIV_WORKSPACE/tikz-reconstruction"
"$ARXIV_WORKSPACE/arxiv-curation/.venv-vllm/bin/python" -B -u \
  "$runner_root/run_vfig_pilot.py" \
  --model "$runner_root/models/VFIG-8B" \
  --manifest "$runner_root/description-first-manifest.jsonl" \
  --raw "$ARXIV_WORKSPACE/arxiv-curation/raw" \
  --output "$runner_root/vfig-five-001/run-$SLURM_JOB_ID" \
  --max-new-tokens 8192
