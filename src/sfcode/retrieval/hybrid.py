"""Hybrid retrieval and reranking, built on top of the other retrievers.

- ``HybridRetriever`` merges the results of several retrievers (BM25 and dense) with
  reciprocal rank fusion (RRF). RRF uses only each hit's rank, not its score: BM25 scores
  and cosine similarities are on different scales and cannot be added.
- ``RerankRetriever`` takes the top ``CANDIDATES`` hits of any retriever and orders them
  again with a cross-encoder, which reads the query and each chunk's ``index_text``
  together. BM25 + rerank and hybrid + rerank are both this class with a different base.

All four methods of the ablation (BM25, dense, hybrid, hybrid + rerank) implement
``Retriever.search``, so evaluation swaps them by changing one argument.

Reranker: ``BAAI/bge-reranker-v2-m3``, built on bge-m3 like the dense vectors. Its inputs
are cut at ``MAX_LENGTH`` tokens: with 1024-token chunks the longest ``index_text`` is
1,356 tokens, so the 512 tokens of most rerankers would cut off the end of the text.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import cache
from operator import attrgetter

from sfcode.retrieval.base import Hit, Retriever, index_text
from sfcode.schema import Chunk

RRF_K = 60  # the usual constant from Cormack et al. (2009); larger flattens rank differences
CANDIDATES = 50  # hits taken from each retriever before fusing, and before reranking
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 1536  # tokens of query + chunk text the reranker reads (todo.md, 11-15)
BATCH_SIZE = 16  # pairs scored at once; 50 pairs of up to 1,536 tokens fit an A100 easily

# scores (query, texts) -> one relevance score per text, higher is more relevant
type Scorer = Callable[[str, Sequence[str]], Sequence[float]]


def rrf(rankings: Sequence[Sequence[Hit]], k: int = RRF_K) -> list[Hit]:
    """Merge ranked hit lists: each chunk scores the sum of ``1 / (k + rank)``, best first.

    ``rank`` is 1-based within each list. A chunk found by several retrievers adds up its
    terms, so agreement between them lifts it. Ties keep the order of first appearance.
    """
    scores: dict[str, float] = {}  # dicts keep insertion order, which breaks ties
    for hits in rankings:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1 / (k + rank)
    fused = [Hit(chunk_id, score) for chunk_id, score in scores.items()]
    fused.sort(key=attrgetter("score"), reverse=True)  # sort is stable: ties keep their order
    return fused


class HybridRetriever:
    """Reciprocal rank fusion of several retrievers, usually BM25 and dense."""

    def __init__(
        self, retrievers: Sequence[Retriever], depth: int = CANDIDATES, rrf_k: int = RRF_K
    ) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self._retrievers = list(retrievers)
        self._depth = depth  # how many hits each retriever contributes
        self._rrf_k = rrf_k  # the k of rrf(): larger flattens the gaps between ranks

    def search(self, query: str, k: int, groups: Sequence[str] | None = None) -> list[Hit]:
        """Return up to ``k`` fused hits; each retriever applies ``groups`` itself."""
        depth = max(self._depth, k)  # never fuse fewer hits than were asked for
        rankings = [retriever.search(query, depth, groups) for retriever in self._retrievers]
        return rrf(rankings, self._rrf_k)[:k]


class RerankRetriever:
    """The top ``depth`` hits of a base retriever, ordered again by a cross-encoder."""

    def __init__(
        self,
        base: Retriever,
        chunks: Mapping[str, Chunk],
        depth: int = CANDIDATES,
        scorer: Scorer | None = None,
    ) -> None:
        """``chunks`` maps every chunk id the base can return to its chunk.

        ``scorer`` defaults to the bge reranker; tests pass a plain function instead.
        """
        self._base = base
        self._chunks = chunks
        self._depth = depth
        self._scorer = scorer or rerank_scores

    def search(self, query: str, k: int, groups: Sequence[str] | None = None) -> list[Hit]:
        """Return up to ``k`` hits, best first, scored by the reranker."""
        candidates = self._base.search(query, max(self._depth, k), groups)
        if not candidates:
            return []
        texts = [index_text(self._chunks[hit.chunk_id]) for hit in candidates]
        scores = self._scorer(query, texts)
        hits = [
            Hit(hit.chunk_id, float(score)) for hit, score in zip(candidates, scores, strict=True)
        ]
        # stable sort: equal reranker scores keep the base retriever's order
        hits.sort(key=attrgetter("score"), reverse=True)
        return hits[:k]


@cache
def _load_reranker():
    """Load here to avoid importing sentence-transformers at module import time and failing CI."""
    from sentence_transformers import CrossEncoder

    # device: CUDA on the HPC, Apple's MPS on a Mac, else the CPU; chosen by the library
    return CrossEncoder(RERANK_MODEL, max_length=MAX_LENGTH)


def rerank_scores(query: str, texts: Sequence[str]) -> list[float]:
    """Score each text against ``query`` with the bge reranker; higher is more relevant."""
    pairs = [(query, text) for text in texts]
    scores = _load_reranker().predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)
    return [float(score) for score in scores]
