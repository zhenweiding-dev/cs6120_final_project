#!/bin/bash
# Retrieval ablation on one GPU: build the chunks and the vector index, then run
# python -m sfcode.eval.ablation over the three question sets.
#
# Submit from the repository root, after the one-time setup in hpc/README.md:
#   sbatch hpc/ablation.sbatch
# Results: build/eval/ablation/report.md (and summary.json, per_question.jsonl, cache.json).
#
# courses-gpu is the partition for course work on the Explorer cluster (8 hours at most).
# It gives whichever GPU is free; the log starts with its name. For an A100 only, list the
# type names with: sinfo -p courses-gpu -o "%N %G" and request it, e.g. --gres=gpu:a100:1.

#SBATCH --job-name=sfcode-ablation
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=hpc/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# models were downloaded on the login node (hpc/README.md); compute nodes stay offline
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch/$USER/uv-cache}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

nvidia-smi --query-gpu=name,memory.total --format=csv
git rev-parse --short HEAD

run() { uv run --env-file .env --group ml "$@"; }

# 1. chunks from this commit, so the run does not depend on chunks built elsewhere
run python -m sfcode.ingest

# 2. vectors and the Qdrant index (skip with SKIP_EMBED=1 when build/qdrant is up to date)
if [ "${SKIP_EMBED:-0}" != "1" ]; then
  run python -m sfcode.retrieval.dense embed
  run python -m sfcode.retrieval.dense index
fi

# 3. the ablation: five methods, the settings sweep, intervals and latency
run python -m sfcode.eval.ablation \
  --questions data/eval/model_questions \
              data/eval/studio_style_questions.jsonl \
              data/eval/studio_questions.jsonl \
  --latency 100
