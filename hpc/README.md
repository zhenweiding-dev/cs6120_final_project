# Running on the school HPC

Batch jobs for the GPU work: vectors and the retrieval ablation. The HPC does not serve the
public demo; that runs on GCP.

The cluster is Explorer (`ssh <username>@login.explorer.northeastern.edu`, key-based login:
download the key from Open OnDemand). Login nodes are for editing and submitting jobs; they
kill heavy processes such as installs and model downloads, so those run as jobs below.
`/home` has a 75 GB quota, so the model and package caches go to `/scratch/$USER`, which is
purged on the first Tuesday of every month; they download again if they are gone.

## One-time setup

1. Put the repository in the course folder and the team's `data/` folder at its root (from
   your machine: `rsync -av data/ <username>@login.explorer.northeastern.edu:<repo>/data/`):

   ```bash
   cd /courses/CS6120.<term>/students/$USER   # ls /courses shows the term, e.g. 202710
   git clone https://github.com/zhenweiding-dev/cs6120_final_project.git
   ```

2. Install uv on the login node (small): `curl -LsSf https://astral.sh/uv/install.sh | sh`

3. Install the dependencies on a compute node. The course folder is network storage that
   creates small files slowly, and uv must use the cluster's Python, not download its own:

   ```bash
   srun -p sharing --cpus-per-task=4 --mem=8G --time=1:00:00 --pty /bin/bash
   module load python/3.13.5
   export UV_CACHE_DIR=/scratch/$USER/uv-cache UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
   uv sync --group ml --python "$(which python3)"
   ```

   `uv.lock` has a CUDA 13 build of torch, which the cluster's driver (CUDA 12.3) cannot run:
   torch then falls back to the CPU without an error. Replace it with a CUDA 12.6 build; the
   jobs use `uv run --no-sync`, so it stays:

   ```bash
   uv pip install --python .venv/bin/python "torch==2.14.1+cu126" --extra-index-url https://download.pytorch.org/whl/cu126
   ```

4. Download the two models once, in the same kind of shell, so the jobs can run offline:

   ```bash
   HF_HOME=/scratch/$USER/hf uvx --from huggingface_hub python -c "from huggingface_hub import snapshot_download as d; [d(m, ignore_patterns=['onnx/*', '*.onnx*']) for m in ('BAAI/bge-m3', 'BAAI/bge-reranker-v2-m3')]"
   ```

5. `cp .env.example .env` (set `DATA_DIR` and `CHUNKS_DIR` if they are not the defaults) and
   `mkdir -p hpc/logs`.

## Retrieval ablation

```bash
sbatch hpc/ablation.sbatch
```

It builds the chunks, the vectors and the Qdrant index, then runs
`python -m sfcode.eval.ablation` on the model, studio-style and studio questions; on a V100
the ablation itself takes about 40 minutes. `SKIP_INGEST=1` and `SKIP_EMBED=1` skip the
chunks and the vectors when `build/chunks` and `build/qdrant` are up to date.
`squeue -u $USER` shows the job; its output is in `hpc/logs/`, and the log starts with the
GPU's name and a test computation on it.

The job asks for a V100 in `courses-gpu`, since latency depends on the GPU. When that queue
is long, let Slurm pick the first free GPU in several partitions (the log says which one):

```bash
SKIP_INGEST=1 SKIP_EMBED=1 sbatch -p gpu-short,courses-gpu,gpu --gres=gpu:1 --time=02:00:00 hpc/ablation.sbatch
```

Results are in `build/eval/ablation/`: `report.md` has the tables. After a change that does
not change rankings (for example a faster retriever), time the retrievers again without
retrieving and reranking every question: `ABLATION_ARGS=--reuse-cache sbatch …`. To recompute
the tables without a GPU, copy `cache.json` back and run
`python -m sfcode.eval.ablation --questions … --reuse-cache --latency 0`.

## Rerank + dense fusion

`sbatch hpc/fusion.sbatch` runs `python -m sfcode.eval.fusion` on the ablation's
`cache.json`: no model and no GPU, about a minute in the `sharing` partition. Results are in
`build/eval/fusion/report.md`.
