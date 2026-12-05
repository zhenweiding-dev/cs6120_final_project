"""Tests for hybrid retrieval and reranking.

Fusion and the rerank plumbing are tested with stub retrievers and a stub scorer. The test
with the real bge reranker is skipped without the ml group or when the model cannot be
downloaded.
"""

import pytest

from sfcode.retrieval.base import Hit
from sfcode.retrieval.hybrid import (
    DENSE_WEIGHT,
    FUSION_K,
    RRF_K,
    HybridRetriever,
    RerankRetriever,
    rerank_order,
    rerank_scores,
    rrf,
)
from sfcode.schema import Chunk, Citation

CITATION = Citation(url="https://example.org/sample.pdf#page=1", pdf_page=1, printed_page=None)


def make_chunk(chunk_id, section, title, text, group="G04"):
    return Chunk(
        chunk_id=chunk_id,
        group=group,
        file_id=f"{group}.1",
        source_path=f"in_use/{group}_sample/sample.pdf",
        doc_title="Sample Code",
        jurisdiction="CA",
        doc_type="code",
        version="2025",
        section=section,
        section_title=title,
        heading_path=(),
        text=text,
        citation=CITATION,
        labels=(),
        tokens=len(text.split()),
    )


class Stub:
    """A retriever that returns a fixed list and records what it was asked."""

    def __init__(self, ids, group_of=None):
        self.ids = ids
        self.group_of = group_of or {}
        self.calls = []

    def search(self, query, k, groups=None):
        self.calls.append((query, k, groups))
        ids = self.ids
        if groups is not None and self.group_of:  # filter only when groups were set up
            ids = [i for i in ids if self.group_of.get(i) in groups]
        return [Hit(chunk_id, 1.0 / n) for n, chunk_id in enumerate(ids[:k], start=1)]


def test_rrf_sums_reciprocal_ranks():
    fused = rrf([[Hit("a", 9.0), Hit("b", 5.0)], [Hit("b", 0.9), Hit("c", 0.8)]])
    assert [hit.chunk_id for hit in fused] == ["b", "a", "c"]  # b is found by both
    assert fused[0].score == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))
    assert fused[1].score == pytest.approx(1 / (RRF_K + 1))


def test_rrf_ignores_raw_scores_and_keeps_first_order_on_ties():
    # BM25-sized and cosine-sized scores: only the ranks matter
    fused = rrf([[Hit("a", 100.0)], [Hit("b", 0.01)]])
    assert [hit.chunk_id for hit in fused] == ["a", "b"]
    assert rrf([]) == []


def test_hybrid_fuses_each_retriever_and_passes_groups():
    keyword = Stub(["a", "b", "c"])
    dense = Stub(["c", "d"])
    hybrid = HybridRetriever([keyword, dense], depth=50)
    hits = hybrid.search("stairs", k=2, groups=["G04"])
    assert [hit.chunk_id for hit in hits] == ["c", "a"]  # c is 3rd and 1st, so it wins
    assert keyword.calls == [("stairs", 50, ["G04"])]
    assert dense.calls == [("stairs", 50, ["G04"])]


def test_hybrid_asks_for_at_least_k():
    keyword = Stub([str(n) for n in range(100)])
    hits = HybridRetriever([keyword], depth=5).search("q", k=20)
    assert len(hits) == 20
    assert keyword.calls[0][1] == 20


def test_hybrid_needs_a_retriever():
    with pytest.raises(ValueError):
        HybridRetriever([])


CHUNKS = {
    "G04.1:1011.5.2:0": make_chunk(
        "G04.1:1011.5.2:0", "1011.5.2", "Riser height", "Riser heights shall be 7 inches."
    ),
    "G04.1:1011.6:0": make_chunk("G04.1:1011.6:0", "1011.6", "Landings", "Landings are flat."),
    "G04.1:1012.2:0": make_chunk("G04.1:1012.2:0", "1012.2", "Ramp slope", "Ramps are 1:12."),
}


def test_rerank_orders_the_candidates_by_the_scorer():
    seen = []

    def scorer(query, texts):
        seen.append((query, list(texts)))
        return [1.0 if "Riser" in text else 0.0 for text in texts]

    base = Stub(["G04.1:1011.6:0", "G04.1:1012.2:0", "G04.1:1011.5.2:0"])
    reranker = RerankRetriever(base, CHUNKS, depth=50, scorer=scorer)
    hits = reranker.search("how tall can a riser be", k=2)
    assert [hit.chunk_id for hit in hits] == ["G04.1:1011.5.2:0", "G04.1:1011.6:0"]
    assert hits[0].score == 1.0
    query, texts = seen[0]
    assert query == "how tall can a riser be"
    assert texts[0].startswith("Sample Code > 1011.6 Landings\n")  # the index_text of each


def test_rerank_passes_groups_and_handles_no_candidates():
    base = Stub(["G04.1:1011.6:0"], group_of={"G04.1:1011.6:0": "G04"})
    reranker = RerankRetriever(base, CHUNKS, scorer=lambda q, texts: [0.0] * len(texts))
    assert reranker.search("q", k=5, groups=["G13"]) == []
    assert base.calls[0][2] == ["G13"]


def test_real_reranker_puts_the_matching_chunk_first():
    pytest.importorskip("sentence_transformers")
    try:
        texts = [
            "Sample Code > 1012.2 Ramp slope\nRamps shall have a running slope not steeper "
            "than 1 unit vertical in 12 units horizontal.",
            "Sample Code > 1011.5.2 Riser height\nStair riser heights shall be 7 inches "
            "maximum and 4 inches minimum.",
        ]
        scores = rerank_scores("What is the maximum height of a stair riser?", texts)
    except OSError:
        pytest.skip("bge reranker could not be downloaded")
    assert scores[1] > scores[0]


def test_hybrid_passes_its_rrf_k_to_the_fusion():
    first, second = Stub(["a", "b"]), Stub(["b", "c"])
    hits = HybridRetriever([first, second], rrf_k=10).search("q", 3)
    assert hits[0].chunk_id == "b"
    assert hits[0].score == pytest.approx(1 / 12 + 1 / 11)


def test_rerank_order_weighs_in_the_base_rank():
    base_ids = ["a", "b", "c"]  # base order
    scores = {"a": 0.1, "b": 0.9, "c": 0.5}  # reranker order: b, c, a
    assert rerank_order(base_ids, scores) == [("b", 0.9), ("c", 0.5), ("a", 0.1)]
    # k=1, weight 1: b = 1/2 + 1/3, c = 1/3 + 1/4, a = 1/4 + 1/2
    order = rerank_order(base_ids, scores, base_weight=1.0, k=1)
    assert [c for c, _ in order] == ["b", "a", "c"]
    assert order[0][1] == pytest.approx(1 / 2 + 1 / 3)


def test_rerank_with_base_weight_matches_the_fusion_sweep():
    from sfcode.eval.fusion import Fusion, fused

    ids = list(CHUNKS)
    values = {"G04.1:1011.5.2:0": 0.2, "G04.1:1011.6:0": 0.9, "G04.1:1012.2:0": 0.5}
    reranker = RerankRetriever(
        Stub(ids),
        CHUNKS,
        scorer=lambda q, texts: [values[c] for c in ids],  # the base returns ids in order
        base_weight=DENSE_WEIGHT,
        fusion_k=FUSION_K,
    )
    got = [hit.chunk_id for hit in reranker.search("q", k=3)]
    assert got == fused(ids, values, Fusion("rrf", DENSE_WEIGHT, FUSION_K))
