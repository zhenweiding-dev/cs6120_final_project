# sfcode

A question-answering system for California and San Francisco building regulations. It
splits the regulation files into chunks, one per numbered section, retrieves the chunks
relevant to a question and answers from them. Every sentence of an answer cites the chunk it
came from, with the document, section, page and a link to the text online.

## Run with Docker

The API and the web page run in two containers from one image; the model runs on its own
server, such as vLLM, with an OpenAI-compatible API. The first build takes about 20 minutes.
For about 30 seconds after a start the page says "No API" while the API loads, and the first
question takes about a minute while the embedding model downloads.

```bash
tar -xzf sfcode-data-2026-12-04.tar.gz  # the data package: creates build/chunks and build/qdrant
cp .env.example .env                    # set LLM_BASE_URL and LLM_MODEL; empty gives placeholder replies
docker compose up --build               # then open http://localhost:8501
```

A model server on the same machine is `http://host.docker.internal:8000/v1`. On a machine
with an NVIDIA GPU (NVIDIA Container Toolkit, driver 580 or newer), run
`docker compose -f compose.yaml -f compose.gpu.yaml up --build` so the API also reranks. Its
embedding and reranking models then take about 6 GB of GPU memory, so a vLLM server on the
same 24 GB GPU needs `--gpu-memory-utilization 0.7`. The API's log
(`docker compose logs api`) says what it runs without.

## Data

The answers come from 23,009 chunks of 135 documents: the San Francisco Planning Code; the
2025 California Building, Wildland-Urban Interface, Energy and Green Building Standards
Codes, with the San Francisco amendments to the building and green building codes; the 2010
ADA Standards; and the information sheets and administrative bulletins of the SF Department
of Building Inspection. They are not in this repository. The data package (link in the
Gradescope submission, or from a team member) holds the chunks and the vector index. With the
team's `data/` folder, they are built with:

```bash
uv run --group ml --env-file .env python -m sfcode.ingest                 # chunks, 7 min
uv run --group ml --env-file .env python -m sfcode.retrieval.dense embed  # vectors, 71 min
uv run --group ml --env-file .env python -m sfcode.retrieval.dense index  # vector index
```

## Run without Docker

For development: the API and the web page run in two terminals.

1. Install uv: <https://docs.astral.sh/uv/getting-started/installation/>
2. Install Python 3.13, the dependencies and the dev tools: `uv sync`
3. Copy the environment file: `cp .env.example .env`
4. Put the team's shared `data/` folder at the repository root, or point `DATA_DIR` in `.env`
   to where it is.

| What | Command |
|---|---|
| Tests | `uv run pytest` |
| Tests on your machine, with the real data | `uv run --env-file .env pytest -rs` (`-rs` lists skipped tests and why) |
| Lint | `uv run ruff check` |
| Format | `uv run ruff format` |
| Start the API (needs the chunks and the vector index) | `uv run --group ml --env-file .env uvicorn sfcode.api.app:create_app --factory` |
| Start the web page (in a second terminal, while the API runs) | `uv run --group ui streamlit run src/sfcode/ui/app.py` |
| Evaluate one retriever (`bm25`, `dense`, `hybrid`, `bm25-rerank`, `dense-rerank`, `hybrid-rerank`, `dense-rerank-fusion`) | `uv run --env-file .env --group ml python -m sfcode.eval.retrieval --retriever hybrid --questions data/eval/model_questions` |
| Retrieval ablation with latency (GPU; on the HPC see `hpc/README.md`) | `uv run --env-file .env --group ml python -m sfcode.eval.ablation --questions data/eval/model_questions data/eval/studio_style_questions.jsonl data/eval/studio_questions.jsonl` |
| Rerank + dense fusion sweep (after the ablation, no GPU) | `uv run --env-file .env python -m sfcode.eval.fusion --questions data/eval/model_questions data/eval/studio_style_questions.jsonl data/eval/studio_questions.jsonl` |

## Layout

```
pyproject.toml             project metadata, dev tools, lint and test settings
uv.lock                    exact versions of all dependencies
.python-version            Python version used by uv
.env.example               environment variables; copy to .env
Dockerfile                 one image for the API and the web page: the code and its libraries, no data
compose.yaml               runs the API and the web page; mounts build/ into the API
compose.gpu.yaml           added on a GPU machine: gives the API the GPU for reranking
.dockerignore              keeps data/, build/ and .env out of the image
.github/workflows/ci.yml   lint, format check and tests on every pull request and push to main
src/sfcode/
  config.py                settings read from environment variables (the only place that reads them)
  manifest.py              reads data/manifest.csv and data/not_accepted_by_state.csv
  schema.py                Chunk and Citation, the allowed labels, reading and writing chunk files
  ingest/
    __main__.py            python -m sfcode.ingest: manifest rows -> parsers -> chunk files
    validate.py            checks every chunk must pass before it is written
    tokens.py              token counting shared by all parsers
    parsers/               one parser per manifest format
      common.py            format-independent helpers shared by all parsers
  retrieval/
    base.py                Hit, the Retriever interface and the text every method indexes
    bm25.py                keyword retrieval
    dense.py               bge-m3 vectors from build/qdrant, searched in memory
    hybrid.py              hybrid retrieval (BM25 + vectors) and reranking
  generation/
    answer.py              answer one question from its retrieved chunks, with citations
  eval/
    retrieval.py           scores a retrieval method on a question file or folder
    ablation.py            all retrieval methods and settings, with nDCG, intervals and latency
    fusion.py              adds the dense rank to the reranker score, on the ablation's cache
    answer.py              checks the answers to a question file and prepares their judging
  api/
    app.py                 POST /ask: answer, citations, refused, notes and the cited chunks;
                           POST /feedback: appends wrong-answer reports to build/feedback.jsonl
  ui/
    app.py                 Streamlit chat page; each source number (❶) in a reply opens its
                           source in a popup, fixed notes show under the answer, a ⋯ menu at
                           the end of each reply sends a wrong-answer report, and a "Try
                           asking" box above the input holds example questions
    style.css              styles of the chat page and the popups
    cubes.svg              one tile of the faint cube pattern behind the chat
hpc/                       Slurm jobs for the school HPC (vectors, retrieval ablation, fusion)
tests/
```

## Development rules

- Work on a branch. Merge to `main` through a pull request that at least one other member
  has reviewed and that passes CI.
- Changes to the shared files (`config.py`, `manifest.py`, `schema.py`, `ingest/__main__.py`,
  `ingest/validate.py`, `ingest/tokens.py`, `ingest/parsers/__init__.py`,
  `ingest/parsers/common.py`, `retrieval/base.py`) need review by the whole team, because
  every other module depends on them.
- Add dependencies with `uv add` and commit `uv.lock`. If `uv.lock` conflicts when merging,
  keep the merged `pyproject.toml` and run `uv lock` again instead of editing the lock file.
- Model libraries (tokenizers, torch and the like) go in the `ml` dependency group:
  `uv add --group ml <package>`. CI does not install that group, so import them inside the
  functions that use them, not at the top of a module. The web page's libraries (streamlit,
  httpx) follow the same rule in the `ui` group.
- Commit messages are one English line that describes the change in behavior.
- Never commit `data/`, `docs/`, `build/` or `.env`.
- Tests use small synthetic samples only: no real regulation text and no personal
  information. Tests that need the real files use `load_settings().data_dir` and are skipped
  when `manifest.csv` is not found there.
