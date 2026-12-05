#!/bin/bash
# Retrieval ablation on one GPU: build the chunks and the vector index, then run
# python -m sfcode.eval.ablation over the three question sets.
#
# Submit from the repository root, after the one-time setup in hpc/README.md:
#   sbatch hpc/ablation.sbatch
# Results: build/eval/ablation/report.md (and summary.json, per_question.jsonl, cache.json).
#
# courses-gpu is the partition for course work on the Explorer cluster. Its GPUs are P100s
# and V100s (sinfo -p courses-gpu -N -o "%N %G"); the job asks for a V100, since latency
# depends on the GPU. The A100s are in the shared gpu partition (--gres=gpu:a100:1).

#SBATCH --job-name=sfcode-ablation
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=hpc/logs/%x-%j.out

# Python 3.13 from the cluster's modules (before set -u: the module scripts use unset
# variables); uv must not download its own
module load python/3.13.5

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

export UV_PYTHON_DOWNLOADS=never
# models were downloaded on the login node (hpc/README.md); compute nodes stay offline
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch/$USER/uv-cache}"
export UV_LINK_MODE=copy  # the cache (scratch) and .venv (course folder) are on different file systems
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

nvidia-smi --query-gpu=name,memory.total --format=csv
git rev-parse --short HEAD

# --no-sync: keep the CUDA 12 torch installed by hpc/README.md (the lock has a CUDA 13 build,
# which the cluster's driver, CUDA 12.3, cannot run)
run() { uv run --no-sync --env-file .env --group ml "$@"; }
# a real computation, since an older GPU this torch build has no kernels for still counts as available
run python -c "import torch; x = torch.ones(64, 64, device='cuda'); print(torch.cuda.get_device_name(0), (x @ x).sum().item())"

# 1. chunks from this commit, so the run does not depend on chunks built elsewhere
# (skip with SKIP_INGEST=1 when build/chunks is up to date)
if [ "${SKIP_INGEST:-0}" != "1" ]; then
  run python -m sfcode.ingest
fi

# 2. vectors and the Qdrant index (skip with SKIP_EMBED=1 when build/qdrant is up to date)
if [ "${SKIP_EMBED:-0}" != "1" ]; then
  run python -m sfcode.retrieval.dense embed
  run python -m sfcode.retrieval.dense index
fi

# 3. the ablation: six methods, the settings sweep, intervals and latency.
# ABLATION_ARGS adds options, e.g. ABLATION_ARGS=--reuse-cache to time the retrievers again
# without retrieving and reranking every question (needs build/eval/ablation/cache.json).
# shellcheck disable=SC2086  # ABLATION_ARGS is split into words on purpose
run python -m sfcode.eval.ablation ${ABLATION_ARGS:-} \
  --questions data/eval/model_questions \
              data/eval/studio_style_questions.jsonl \
              data/eval/studio_questions.jsonl \
  --latency 100
