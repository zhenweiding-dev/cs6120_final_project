"""HTTP API: answer one question and return the chunks the answer cites.

Run from the repository root::

    uv run --env-file .env uvicorn sfcode.api.app:create_app --factory

``POST /ask`` takes ``{"question": "..."}`` and returns the answer generation's
``{"answer", "citations", "refused"}`` plus ``sources``: the full chunk of each citation, in
the same order. Each request is one question on its own; earlier questions are not sent.
``POST /feedback`` appends a reader's report that an answer is wrong to ``feedback.jsonl``
next to the chunk folder (``build/feedback.jsonl`` by default), one JSON object per line.
FastAPI also serves a page for trying the API at ``/docs``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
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


def create_app(
    chunks: Mapping[str, Chunk] | None = None, feedback_file: Path | None = None
) -> FastAPI:
    """Build the API over ``chunks``, read from ``CHUNKS_DIR`` when not given.

    The chunks and the index are built once here and shared by every request. Reports go to
    ``feedback_file``, by default ``feedback.jsonl`` next to ``CHUNKS_DIR``.
    """
    settings = load_settings()
    if chunks is None:
        chunks = load_chunks(settings.chunks_dir)
    if feedback_file is None:
        feedback_file = settings.chunks_dir.parent / "feedback.jsonl"  # ./build/feedback.jsonl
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

    @app.post("/feedback")
    def feedback(report: Feedback) -> dict[str, bool]:
        """Append one report to the feedback file, with the time it arrived."""
        record = {"time": datetime.now(UTC).isoformat(timespec="seconds"), **report.model_dump()}
        feedback_file.parent.mkdir(parents=True, exist_ok=True)
        with feedback_file.open("a", encoding="utf-8") as f:  # "a": add to the end
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {"saved": True}

    return app
