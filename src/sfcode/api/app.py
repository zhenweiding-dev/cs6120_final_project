"""HTTP API: answer one question and return the chunks the answer cites.

Run from the repository root::

    uv run --env-file .env uvicorn sfcode.api.app:create_app --factory

``POST /ask`` takes ``{"question": "..."}`` and returns the answer generation's
``{"answer", "citations", "refused"}`` plus ``sources``: the full chunk of each citation, in
the same order. Each request is one question on its own; earlier questions are not sent.
FastAPI also serves a page for trying the API at ``/docs``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from sfcode.config import load_settings
from sfcode.retrieval.base import Retriever
from sfcode.retrieval.bm25 import BM25Retriever
from sfcode.schema import Chunk, chunk_to_dict, load_chunks

K = 5  # chunks the placeholder lists


class Question(BaseModel):
    """Request body of ``POST /ask``."""

    question: str = Field(min_length=1)  # an empty question gets HTTP 422


class Answer(BaseModel):
    """Response body of ``POST /ask``: the generation's three fields plus the cited chunks."""

    answer: str  # "[n]" refers to citations[n - 1]
    citations: list[str]  # chunk_id of each cited chunk, in order
    refused: bool  # True when the evidence is not enough; citations is then empty
    sources: list[dict[str, Any]]  # chunk_to_dict() of each citation, in the same order


def placeholder_answer(
    question: str, retriever: Retriever, chunks: Mapping[str, Chunk]
) -> dict[str, Any]:
    """Stand in for answer generation until it exists: cite the top chunks, call no model.

    Same arguments and return value as the generation function will have, so swapping it in
    changes one line in ``create_app``.
    """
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


def create_app(chunks: Mapping[str, Chunk] | None = None) -> FastAPI:
    """Build the API over ``chunks``, read from ``CHUNKS_DIR`` when not given.

    The chunks and the index are built once here and shared by every request.
    """
    if chunks is None:
        chunks = load_chunks(load_settings().chunks_dir)
    retriever = BM25Retriever(chunks.values())
    app = FastAPI(title="sfcode")

    # the decorator registers ask() as the handler of POST /ask
    @app.post("/ask")
    def ask(request: Question) -> Answer:
        """Answer one question; ``sources`` holds the cited chunks in citation order."""
        # swap this line for answer generation: answer(question, retriever, chunks)
        result = placeholder_answer(request.question, retriever, chunks)
        sources = [chunk_to_dict(chunks[chunk_id]) for chunk_id in result["citations"]]
        return Answer(**result, sources=sources)  # **: unpack the dict into keyword arguments

    return app
