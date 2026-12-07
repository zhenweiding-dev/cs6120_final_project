# sfcode

A question-answering system for California and San Francisco building regulations. It
splits the regulation files into chunks, one per numbered section, retrieves the chunks
relevant to a question and answers from them. Every sentence of an answer cites the chunk it
came from, with the document, section, page and a link to the text online.

## Run with Docker

A model server with an OpenAI-compatible API writes the answers; the API and the web page run
in two containers from one image. On a machine with a 24 GB NVIDIA GPU (driver 580 or newer,
NVIDIA Container Toolkit):

1. Start the model server on port 8000. The first start downloads the model and takes about
   7 minutes, until it prints `Application startup complete`.

   ```bash
   pip install vllm==0.34.0
   vllm serve google/gemma-4-12B-it-qat-w4a16-ct --max-model-len 32768 --gpu-memory-utilization 0.62 \
     --default-chat-template-kwargs '{"enable_thinking": false}'
   ```

   `--gpu-memory-utilization 0.62` leaves about 8 GB of the GPU for the API's embedding and
   reranking models, enough to answer three questions at once.

2. In a second terminal, from the repository root:

   ```bash
   tar -xzf sfcode-data-2026-12-04.tar.gz  # the data package: creates build/chunks and build/qdrant
   cp .env.example .env                    # then set the three values below
   docker compose -f compose.yaml -f compose.gpu.yaml up --build  # then open http://localhost:8501
   ```

   ```
   LLM_BASE_URL=http://host.docker.internal:8000/v1
   LLM_MODEL=google/gemma-4-12B-it-qat-w4a16-ct
   MAX_CONCURRENT_QUESTIONS=3
   ```

The first build takes about 20 minutes. For about 30 seconds after a start the page says
"No API" while the API loads, and the first question takes about a minute while the
embedding and reranking models download. With more than three questions at once, the others
wait for a turn, and after 60 seconds the page says other questions are being answered.
Without a GPU, `docker compose up --build` runs the API with vector search only, and with
`LLM_BASE_URL` empty the replies are placeholders; `docker compose logs api` says what the
API runs without.

## Data

The answers come from 23,009 chunks of 135 documents. The chunks and the vector index are
not in this repository; the data package (link in the Gradescope submission) holds them.

| Documents | Published by |
|---|---|
| San Francisco Planning Code; San Francisco amendments to the building and green building codes; DBI administrative bulletins | American Legal Publishing |
| DBI information sheets | [SF Department of Building Inspection](https://www.sf.gov/resource/2022/information-sheets-dbi) |
| 2025 California Energy Code (Title 24, Part 6) and its reference appendices | [California Energy Commission](https://www.energy.ca.gov/programs-and-topics/programs/building-energy-efficiency-standards/2025-building-energy-efficiency) |
| 2010 ADA Standards for Accessible Design | [U.S. Department of Justice](https://www.ada.gov/law-and-regs/design-standards/2010-stds/) |
| 2025 California Building, Wildland-Urban Interface and Green Building Standards Codes (Title 24, Parts 2, 7 and 11) | California Building Standards Commission |

With the regulation files in `data/` (listed in `data/manifest.csv`), the chunks and the
vector index are rebuilt with:

```bash
uv run --group ml --env-file .env python -m sfcode.ingest                 # chunks, 7 min
uv run --group ml --env-file .env python -m sfcode.retrieval.dense embed  # vectors, 71 min
uv run --group ml --env-file .env python -m sfcode.retrieval.dense index  # vector index
```

## Development

The API and the web page run in two terminals.

1. Install uv: <https://docs.astral.sh/uv/getting-started/installation/>
2. Install Python 3.13, the dependencies and the dev tools: `uv sync`
3. Copy the environment file: `cp .env.example .env`
4. Put the team's shared `data/` folder at the repository root, or point `DATA_DIR` in `.env`
   to where it is.

| What | Command |
|---|---|
| Tests | `uv run pytest` |
| Tests with the real data | `uv run --env-file .env pytest -rs` (`-rs` lists skipped tests and why) |
| Lint and format | `uv run ruff check`, `uv run ruff format` |
| Start the API (needs the chunks and the vector index) | `uv run --group ml --env-file .env uvicorn sfcode.api.app:create_app --factory` |
| Start the web page (while the API runs) | `uv run --group ui streamlit run src/sfcode/ui/app.py` |

## Evaluation

The question sets are in the team's `data/eval/`, not in this repository. `--retriever`
takes `bm25`, `dense`, `hybrid`, `bm25-rerank`, `dense-rerank`, `hybrid-rerank` or
`dense-rerank-fusion`, the one the API uses on a GPU.

| What | Command |
|---|---|
| One retriever | `uv run --env-file .env --group ml python -m sfcode.eval.retrieval --retriever dense-rerank-fusion --questions data/eval/model_questions` |
| Retrieval ablation with latency (GPU) | `uv run --env-file .env --group ml python -m sfcode.eval.ablation --questions data/eval/model_questions data/eval/studio_style_questions.jsonl data/eval/studio_questions.jsonl` |
| Rerank + dense fusion sweep (after the ablation, no GPU) | `uv run --env-file .env python -m sfcode.eval.fusion --questions data/eval/model_questions data/eval/studio_style_questions.jsonl data/eval/studio_questions.jsonl` |
| Answers (needs the model server) | `uv run --env-file .env --group ml python -m sfcode.eval.answer run --retriever dense-rerank-fusion --questions data/eval/model_questions` |
| Sections the model cites without retrieval, against ChatGPT and the system (needs the model server) | `uv run --env-file .env python -m sfcode.eval.baselines closed` |

The answer evaluation and the baseline comparison go on with judging steps, listed at the top
of `eval/answer.py` and `eval/baselines.py`.

## Layout

```
pyproject.toml, uv.lock    dependencies and tool settings, managed by uv
Dockerfile                 one image for the API and the web page: the code and its libraries, no data
compose.yaml               runs the API and the web page; compose.gpu.yaml gives the API the GPU
.env.example               environment variables; copy to .env
.github/workflows/ci.yml   lint, format check and tests on every pull request and push to main
src/sfcode/
  config.py                settings read from environment variables (the only place that reads them)
  manifest.py, schema.py   the file list in data/manifest.csv; Chunk and Citation, chunk files
  ingest/                  python -m sfcode.ingest: manifest rows -> one parser per format -> chunks
  retrieval/               BM25, bge-m3 vectors, hybrid retrieval and reranking
  generation/answer.py     answers one question from its retrieved chunks, with citations
  eval/                    retrieval and answer evaluation, ablation, fusion sweep, baselines
  api/app.py               POST /ask returns the answer and its sources; POST /feedback
  ui/                      Streamlit chat page; each source number in a reply opens its source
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
