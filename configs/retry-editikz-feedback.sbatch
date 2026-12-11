#!/bin/bash -l
#SBATCH --job-name=editikz-feedback-4
#SBATCH --partition=a40,a100
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00

set -euo pipefail
: "${ARXIV_WORKSPACE:?Export ARXIV_WORKSPACE when submitting this job}"

module load python/3.12-base
module load cuda/13.0.2
source "$ARXIV_WORKSPACE/arxiv-curation/.venv-vllm/bin/activate"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MAX_JOBS=4
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_NO_USAGE_STATS=1
export VLLM_CACHE_ROOT="$ARXIV_WORKSPACE/arxiv-curation/.cache/vllm"
export CUDA_CACHE_PATH="$ARXIV_WORKSPACE/arxiv-curation/.cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$ARXIV_WORKSPACE/arxiv-curation/.cache/torchinductor"
mkdir -p "$VLLM_CACHE_ROOT" "$CUDA_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR"

command -v ninja
command -v nvcc

python -u "$ARXIV_WORKSPACE/tikz-reconstruction/retry_editikz_feedback.py" \
  --manifest "$ARXIV_WORKSPACE/tikz-reconstruction/pilot-100/pilot_manifest.jsonl" \
  --raw "$ARXIV_WORKSPACE/arxiv-curation/raw" \
  --derived "$ARXIV_WORKSPACE/arxiv-curation/outputs/derived-crops-001" \
  --model "$ARXIV_WORKSPACE/tikz-reconstruction/models/EdiTikZ-9B" \
  --reference "$ARXIV_WORKSPACE/tikz-reconstruction/pilot-100/editikz-9b" \
  --feedback "$ARXIV_WORKSPACE/tikz-reconstruction/feedback.jsonl" \
  --output "$ARXIV_WORKSPACE/tikz-reconstruction/pilot-100/feedback-retry-001" \
  --max-new-tokens 8192
