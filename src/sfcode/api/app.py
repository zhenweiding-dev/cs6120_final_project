"""HTTP API: answer one question and return the chunks the answer cites.

Run from the repository root::

    uv run --group ml --env-file .env uvicorn sfcode.api.app:create_app --factory

``POST /ask`` takes ``{"question": "..."}`` and returns ``answer``, ``citations``,
``refused`` and ``notes`` from answer generation, plus ``sources``: the full chunk of each
citation, in the same order. Each request is one question on its own; earlier questions are
not sent. ``POST /feedback`` appends a reader's report that an answer is wrong to
``feedback.jsonl`` next to the chunk folder (``build/feedback.jsonl`` by default), one JSON
object per line. FastAPI also serves a page for trying the API at ``/docs``.

At startup the API picks what it can run. Retrieval is dense, reranked with the dense rank
added (``dense-rerank-fusion`` in ``sfcode.eval.retrieval``) when a CUDA GPU is available,
and dense alone otherwise; both read the vector index (``build/qdrant``), so the API does not
start without it. Answers come from the model when ``LLM_BASE_URL`` and ``LLM_MODEL`` are
set, a placeholder otherwise. Both choices are logged.

At most ``MAX_CONCURRENT_QUESTIONS`` questions (default 1) are answered at the same time,
since the retrieval models share the GPU with the model server; the others wait up to a
minute for a turn, then get a 503. A question that runs the GPU out of memory gets a 503 too,
and the next question runs as usual.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from openai import APIConnectionError, APIError, APITimeoutError
from pydantic import BaseModel, Field

from sfcode.config import Settings, load_settings
from sfcode.generation.answer import answer
from sfcode.retrieval.base import Retriever
from sfcode.retrieval.bm25 import BM25Retriever
from sfcode.retrieval.hybrid import DENSE_WEIGHT, RerankRetriever
from sfcode.schema import Chunk, chunk_to_dict, load_chunks

try:
    from torch import OutOfMemoryError  # ml group, so it is missing in CI and in a plain `uv sync`
except ImportError:

    class OutOfMemoryError(Exception):
        """Stand-in for torch's error: without torch there is no GPU to run out of."""


K = 5  # chunks the placeholder lists
# seconds a question waits for a turn; with 8 questions at once the slowest reply came after
# 90 s, before the page gives up at 120
WAIT = 60
# uvicorn prints this logger's messages, so the choices show in the API's terminal
_log = logging.getLogger("uvicorn.error")

# what writes the answer: question, retriever, chunks -> {"answer", "citations", "refused", ...}
Generate = Callable[[str, Retriever, Mapping[str, Chunk]], dict[str, Any]]


class Question(BaseModel):
    """Request body of ``POST /ask``."""

    question: str = Field(min_length=1)  # an empty question gets HTTP 422


class Answer(BaseModel):
    """Response body of ``POST /ask``: the generation's fields plus the cited chunks."""

    answer: str  # "[n]" refers to citations[n - 1]
    citations: list[str]  # chunk_id of each cited chunk, in order
    refused: bool  # True when the evidence is not enough; citations is then empty
    notes: list[str] = []  # fixed notes such as "[2]: Advisory text ..."; empty if none given
    sources: list[dict[str, Any]]  # chunk_to_dict() of each citation, in the same order


class Feedback(BaseModel):
    """Request body of ``POST /feedback``: a reader's report that an answer is wrong."""

    question: str
    answer: str
    citations: list[str]
    refused: bool
    comment: str = Field(min_length=1)  # what the reader says is wrong


def placeholder_answer(
    question: str, retriever: Retriever, chunks: Mapping[str, Chunk]
) -> dict[str, Any]:
    """Stand in for answer generation when no model is set: cite the top chunks, no model."""
    hits = retriever.search(question, K)
    if not hits:
        return {"answer": "", "citations": [], "refused": True}
    markers = " ".join(f"[{n}]" for n in range(1, len(hits) + 1))  # "[1] [2] [3]"
    return {
        "answer": "No model is connected yet, so there is no written answer. "
        f"The top retrieved passages are {markers}.",
        "citations": [hit.chunk_id for hit in hits],
        "refused": False,
    }


def default_retriever(chunks: Mapping[str, Chunk], qdrant_path: Path) -> Retriever:
    """Return dense-rerank-fusion on a GPU, dense alone otherwise.

    Without a GPU the reranker takes 25-39 seconds a question, too slow for the chat page.
    """
    if not qdrant_path.is_dir():
        # a log message and exit code 1, not a traceback: the cause is known, the fix is below
        _log.error(
            "No vector index at %s, so the API cannot start. Either extract the data package "
            "at the repository root:\n"
            "    tar -xzf sfcode-data-2026-12-04.tar.gz\n"
            "or build the index from the chunks (embed takes about 71 minutes; skip it if "
            "%s exists):\n"
            "    uv run --group ml --env-file .env python -m sfcode.retrieval.dense embed\n"
            "    uv run --group ml --env-file .env python -m sfcode.retrieval.dense index",
            qdrant_path,
            qdrant_path.parent / "vectors" / "bge-m3.npz",  # the file `dense embed` writes
        )
        raise SystemExit(1)
    # imported here: the vectors need the ml group, which CI does not install
    from sfcode.retrieval.dense import DenseRetriever

    dense = DenseRetriever(qdrant_path)
    if not has_gpu():
        _log.warning("No CUDA GPU, so retrieval is dense only, without reranking.")
        return dense
    _log.info("Retrieval: dense, reranked on the GPU, plus the dense rank (dense-rerank-fusion).")
    # built the same way as `python -m sfcode.eval.retrieval --retriever dense-rerank-fusion`
    return RerankRetriever(dense, chunks, base_weight=DENSE_WEIGHT)


def free_gpu_cache() -> None:
    """Give back the GPU memory PyTorch keeps cached but unused, after a question runs out."""
    try:
        import torch  # ml group, so it is missing in CI and in a plain `uv sync`
    except ImportError:
        return
    torch.cuda.empty_cache()  # does nothing when CUDA was never used


def has_gpu() -> bool:
    """Return True when torch is installed and sees a CUDA GPU."""
    try:
        import torch  # ml group, so it is missing in CI and in a plain `uv sync`
    except ImportError:
        return False
    return torch.cuda.is_available()


def default_generate(settings: Settings) -> Generate:
    """Return answer generation when a model is set, the placeholder otherwise."""
    if settings.llm_base_url and settings.llm_model:
        return answer
    _log.warning("LLM_BASE_URL or LLM_MODEL is not set, so answers are placeholders.")
    return placeholder_answer


def create_app(
    chunks: Mapping[str, Chunk] | None = None,
    feedback_file: Path | None = None,
    generate: Generate | None = None,
) -> FastAPI:
    """Build the API over ``chunks``, read from ``CHUNKS_DIR`` when not given.

    The chunks, the retriever and the model choice are set up once here and shared by every
    request. Chunks passed in get BM25, since a vector index belongs to ``CHUNKS_DIR``.
    """
    settings = load_settings()
    if chunks is None:
        chunks = load_chunks(settings.chunks_dir)
        retriever = default_retriever(chunks, settings.chunks_dir.parent / "qdrant")
    else:
        retriever = BM25Retriever(chunks.values())
    if feedback_file is None:
        feedback_file = settings.chunks_dir.parent / "feedback.jsonl"  # ./build/feedback.jsonl
    if generate is None:
        generate = default_generate(settings)
    # each request runs in its own thread; the ones over the limit wait here for a turn
    turns = threading.BoundedSemaphore(settings.max_concurrent_questions)
    app = FastAPI(title="sfcode")

    # the decorator registers ask() as the handler of POST /ask
    @app.post("/ask")
    def ask(request: Question) -> Answer:
        """Answer one question when a turn is free; failures get a status the page can show."""
        if not turns.acquire(timeout=WAIT):  # False when no turn came within WAIT seconds
            raise HTTPException(503, "Other questions are being answered. Try again in a minute.")
        try:
            result = generate(request.question, retriever, chunks)
        except APITimeoutError as error:  # a subclass of APIConnectionError, so caught first
            raise HTTPException(504, "The model took too long to answer. Try again.") from error
        except APIConnectionError as error:
            detail = f"Cannot reach the model at {settings.llm_base_url}. Is it running?"
            raise HTTPException(502, detail) from error
        except APIError as error:  # the model server answered with an error
            raise HTTPException(502, f"The model server returned an error: {error}") from error
        except OutOfMemoryError as error:
            free_gpu_cache()
            _log.warning("Out of GPU memory: %s", error)
            raise HTTPException(503, "The server ran out of GPU memory. Try again.") from error
        finally:  # runs whether the answer worked or failed, so the turn is always given back
            turns.release()
        sources = [chunk_to_dict(chunks[chunk_id]) for chunk_id in result["citations"]]
        return Answer(**result, sources=sources)  # **: unpack the dict into keyword arguments

    @app.post("/feedback")
    def feedback(report: Feedback) -> dict[str, bool]:
        """Append one report to the feedback file, with the time it arrived."""
        record = {"time": datetime.now(UTC).isoformat(timespec="seconds"), **report.model_dump()}
        feedback_file.parent.mkdir(parents=True, exist_ok=True)
        with feedback_file.open("a", encoding="utf-8") as f:  # "a": add to the end
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {"saved": True}

    return app
