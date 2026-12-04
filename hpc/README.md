# Running on the school HPC

Batch jobs for the GPU work: vectors and the retrieval ablation. The HPC does not serve the
public demo; that runs on GCP.

The cluster is Explorer (`ssh <username>@login.explorer.northeastern.edu`). Jobs use the
course partition `courses-gpu`, which allows 8 hours per job. `/home` has a 75 GB quota, so
the model and package caches go to `/scratch/$USER`, which is purged on the first Tuesday of
every month; they download again if they are gone. Outbound traffic goes through the
cluster's proxy, which `HTTP_PROXY` and `HTTPS_PROXY` already point to.

## One-time setup (on a login node)

1. Clone the repository into the course folder and put the team's `data/` folder at its
   root (copy it from your machine with `rsync -av data/ <username>@login.explorer.northeastern.edu:<repo>/data/`):

   ```bash
   cd /courses/CS6120.202630/students/$USER
   git clone https://github.com/zhenweiding-dev/cs6120_final_project.git
   ```

2. Install uv, then the dependencies with the `ml` group, keeping the caches on scratch:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   export UV_CACHE_DIR=/scratch/$USER/uv-cache HF_HOME=/scratch/$USER/hf
   uv sync --group ml
   ```

3. Download the two models once, so the jobs can run offline:

   ```bash
   uv run --group ml python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-m3'); CrossEncoder('BAAI/bge-reranker-v2-m3')"
   ```

4. `cp .env.example .env` and set `DATA_DIR` and `CHUNKS_DIR` if they are not the defaults.
5. `mkdir -p hpc/logs`

To try commands on a GPU first, open a shell on one (`nvidia-smi` shows which GPU it is):

```bash
srun -p courses-gpu --gres=gpu:1 --time=2:00:00 --mem=16GB --cpus-per-task=4 --pty /bin/bash
```

## Retrieval ablation

```bash
sbatch hpc/ablation.sbatch
```

It builds the chunks, the vectors and the Qdrant index, then runs
`python -m sfcode.eval.ablation` on the model, studio-style and studio questions. On one
A100 it should take well under the 3 hours it asks for. When `build/qdrant` is already up to
date, `SKIP_EMBED=1 sbatch hpc/ablation.sbatch` skips the vectors. `squeue -u $USER` shows
the job; its output is in `hpc/logs/`.

`courses-gpu` gives whichever GPU is free, and latency depends on it; the log starts with
its name. To ask for an A100 only, see the comment at the top of `ablation.sbatch`.

Results are in `build/eval/ablation/`: `report.md` has the tables. To recompute the tables
without a GPU (for example after changing a metric), copy `cache.json` back and run
`python -m sfcode.eval.ablation --questions … --reuse-cache --latency 0`.
