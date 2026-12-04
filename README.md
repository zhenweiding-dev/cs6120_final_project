# sfcode

A question-answering system for California and San Francisco building regulations. It
splits the regulation files into chunks, one per numbered section, retrieves the chunks
relevant to a question and answers from them. Every sentence of an answer cites the chunk it
came from, with the document, section, page and a link to the text online.

## Status

## Setup

1. Install uv: <https://docs.astral.sh/uv/getting-started/installation/>
2. Install Python 3.13, the dependencies and the dev tools: `uv sync`
3. Copy the environment file: `cp .env.example .env`
4. Put the team's shared `data/` folder at the repository root, or point `DATA_DIR` in `.env`
   to where it is.

## Commands

| What | Command |
|---|---|
| Build chunks (planned) | `uv run --env-file .env python -m sfcode.ingest` |
| Tests | `uv run pytest` |
| Tests on your machine, with the real data | `uv run --env-file .env pytest -rs` (`-rs` lists skipped tests and why) |
| Lint | `uv run ruff check` |
| Format | `uv run ruff format` |
| Start the API (needs the chunks) | `uv run --env-file .env uvicorn sfcode.api.app:create_app --factory` |
| Start the web page (in a second terminal, while the API runs) | `uv run --group ui streamlit run src/sfcode/ui/app.py` |
| Evaluate one retriever (`bm25`, `dense`, `hybrid`, `bm25-rerank`, `hybrid-rerank`) | `uv run --env-file .env --group ml python -m sfcode.eval.retrieval --retriever hybrid --questions data/eval/model_questions` |
| Retrieval ablation with latency (GPU; on the HPC see `hpc/README.md`) | `uv run --env-file .env --group ml python -m sfcode.eval.ablation --questions data/eval/model_questions data/eval/studio_style_questions.jsonl data/eval/studio_questions.jsonl` |

Without `LLM_BASE_URL` and `LLM_MODEL` in `.env`, the API does not call a model: every reply
says "No model is connected yet" and lists the top retrieved passages. When a vector index
exists at `build/qdrant` (next to `CHUNKS_DIR`), the API uses hybrid retrieval and needs the
`ml` group (`uv run --group ml --env-file .env uvicorn ...`); without one it uses BM25 only.
The API's terminal says which of these it chose at startup.

## Layout

```
pyproject.toml             project metadata, dev tools, lint and test settings
uv.lock                    exact versions of all dependencies
.python-version            Python version used by uv
.env.example               environment variables; copy to .env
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
    dense.py               bge-m3 vectors in Qdrant
    hybrid.py              RRF fusion of several retrievers, and cross-encoder reranking
  eval/
    retrieval.py           Hit@k, MRR and coverage of one retriever on a question file or folder
    ablation.py            all retrieval methods and settings, with nDCG, intervals and latency
  api/
    app.py                 POST /ask: answer, citations, refused, notes and the cited chunks;
                           POST /feedback: appends wrong-answer reports to build/feedback.jsonl
  ui/
    app.py                 Streamlit chat page; each source number (❶) in a reply opens its
                           source in a popup, fixed notes show under the answer, and a flag
                           under each reply sends a wrong-answer report
    style.css              styles of the chat page and the popups
hpc/                       Slurm jobs for the school HPC (vectors, retrieval ablation)
tests/
```

Answer generation, evaluation questions and deployment scripts get their own folders when
work on them starts.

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
