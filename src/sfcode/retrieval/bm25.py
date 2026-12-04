"""Keyword retrieval: BM25 over the text ``index_text`` builds."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from operator import attrgetter

from rank_bm25 import BM25Okapi

from sfcode.retrieval.base import Hit, index_text
from sfcode.schema import Chunk

# letters and digits, with dots and hyphens inside: "1011.5.2", "11b-404.2.3", "fire-resistance"
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_DIGIT = re.compile(r"\d")
_HEADING_WEIGHT = 3  # the section number and title count this many times


class BM25Retriever:
    """BM25 over all chunks, with each chunk's section number and title weighted."""

    def __init__(self, chunks: Iterable[Chunk], heading_weight: int = _HEADING_WEIGHT) -> None:
        """``heading_weight``: how many times the section number and title count (1 = once)."""
        if heading_weight < 1:
            raise ValueError("heading_weight must be at least 1")
        self._ids: list[str] = []
        self._groups: list[str] = []
        documents = []
        for chunk in chunks:
            tokens = _tokens(index_text(chunk))  # has the section and title once already
            if chunk.section is not None:
                heading = _tokens(f"{chunk.section} {chunk.section_title}")
                for _ in range(heading_weight - 1):
                    tokens.extend(heading)
            documents.append(tokens)
            self._ids.append(chunk.chunk_id)
            self._groups.append(chunk.group)
        if not documents:
            raise ValueError("No chunks to index")
        self._bm25 = BM25Okapi(documents)

    def search(self, query: str, k: int, groups: Sequence[str] | None = None) -> list[Hit]:
        """Return up to ``k`` hits for ``query``, best first; only chunks with a query word."""
        scores = self._bm25.get_scores(_tokens(query))
        hits = []
        for index, score in enumerate(scores):
            if score <= 0:
                continue
            if groups is not None and self._groups[index] not in groups:
                continue
            hits.append(Hit(self._ids[index], float(score)))
        hits.sort(key=attrgetter("score"), reverse=True)
        return hits[:k]


def _tokens(text: str) -> list[str]:
    """Split text into lowercase words; words with digits stay whole (``11b-404.2.3``)."""
    tokens = []
    for token in _TOKEN.findall(text.lower()):
        if "-" in token and _DIGIT.search(token) is None:
            tokens.extend(token.split("-"))  # "fire-resistance" -> "fire", "resistance"
        else:
            tokens.append(token)
    return tokens
