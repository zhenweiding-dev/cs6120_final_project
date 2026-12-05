#!/bin/bash
# Rerank + dense fusion sweep (python -m sfcode.eval.fusion) on the ablation's cache.json.
# No model runs and no GPU is needed: it only reorders cached rankings and computes metrics,
# so it asks for a CPU in the sharing partition. Run hpc/ablation.sbatch first.
#
# Submit from the repository root:
#   sbatch hpc/fusion.sbatch
# Results: build/eval/fusion/report.md and summary.json.

#SBATCH --job-name=sfcode-fusion
#SBATCH --partition=sharing
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=hpc/logs/%x-%j.out

module load python/3.13.5  # before set -u, as in ablation.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

export UV_PYTHON_DOWNLOADS=never
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch/$USER/uv-cache}"
export UV_LINK_MODE=copy

git rev-parse --short HEAD
uv run --no-sync --env-file .env python -m sfcode.eval.fusion \
  --questions data/eval/model_questions \
              data/eval/studio_style_questions.jsonl \
              data/eval/studio_questions.jsonl
