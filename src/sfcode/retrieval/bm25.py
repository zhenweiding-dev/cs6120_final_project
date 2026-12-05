"""Keyword retrieval: BM25 over the text ``index_text`` builds.

``rank_bm25`` computes the idf of every word, but its ``get_scores`` loops in Python over all
23,009 chunks for each query word (168 ms per query on the HPC, build/eval/ablation
2026-12-04). So the search uses an inverted index instead: for each word, the chunks that
contain it and the BM25 term of each. A query then touches only those chunks, and the scores
are the same numbers ``get_scores`` returns, computed with the same operations.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np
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
        self._postings = _postings(BM25Okapi(documents))
        self._group_array = np.array(self._groups)

    def search(self, query: str, k: int, groups: Sequence[str] | None = None) -> list[Hit]:
        """Return up to ``k`` hits for ``query``, best first; only chunks with a query word."""
        scores = np.zeros(len(self._ids))
        for token in _tokens(query):  # a repeated query word counts again, as in rank_bm25
            if token in self._postings:
                rows, terms = self._postings[token]
                scores[rows] += terms  # rows holds each chunk once, so += adds every term
        keep = scores > 0
        if groups is not None:
            keep &= np.isin(self._group_array, list(groups))
        rows = np.flatnonzero(keep)  # chunk order, so the stable sort keeps ties in that order
        rows = rows[np.argsort(-scores[rows], kind="stable")][:k]
        return [Hit(self._ids[row], float(scores[row])) for row in rows]


def _postings(bm25: BM25Okapi) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Map each word to the rows of the chunks that contain it and its BM25 term in each.

    The term is the expression ``BM25Okapi.get_scores`` adds for a word, written the same
    way, so the sums match it exactly.
    """
    k1, b = bm25.k1, bm25.b
    doc_len = np.array(bm25.doc_len)
    norm = k1 * (1 - b + b * doc_len / bm25.avgdl)  # per chunk, as in get_scores
    rows: dict[str, list[int]] = {}
    freqs: dict[str, list[int]] = {}
    for row, frequencies in enumerate(bm25.doc_freqs):
        for word, freq in frequencies.items():
            rows.setdefault(word, []).append(row)
            freqs.setdefault(word, []).append(freq)
    postings = {}
    for word, word_rows in rows.items():
        index = np.array(word_rows)
        tf = np.array(freqs[word])
        idf = bm25.idf.get(word) or 0
        postings[word] = (index, idf * (tf * (k1 + 1) / (tf + norm[index])))
    return postings


def _tokens(text: str) -> list[str]:
    """Split text into lowercase words; words with digits stay whole (``11b-404.2.3``)."""
    tokens = []
    for token in _TOKEN.findall(text.lower()):
        if "-" in token and _DIGIT.search(token) is None:
            tokens.extend(token.split("-"))  # "fire-resistance" -> "fire", "resistance"
        else:
            tokens.append(token)
    return tokens
