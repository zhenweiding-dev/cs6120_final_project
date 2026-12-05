"""Tests for the retrieval ablation, with stub retrievers and a stub reranker.

The rankings the ablation builds offline must equal what HybridRetriever and RerankRetriever
return, and its metrics must equal those of eval.retrieval where both define them.
"""

import math
from pathlib import Path

import pytest

from sfcode.eval import ablation
from sfcode.eval.ablation import Config, Prepared, question_metrics
from sfcode.eval.retrieval import RETRIEVERS, _make_retriever, evaluate
from sfcode.retrieval.base import Hit
from sfcode.retrieval.hybrid import HybridRetriever, RerankRetriever
from sfcode.schema import Chunk, Citation

CITATION = Citation(url="https://example.org/sample.pdf#page=1", pdf_page=1, printed_page=None)


def make_chunk(chunk_id, section="1", text="sample text", file_id="G04.3"):
    return Chunk(
        chunk_id=chunk_id,
        group=file_id.split(".")[0],
        file_id=file_id,
        source_path="in_use/sample/sample.pdf",
        doc_title="Sample Code",
        jurisdiction="CA",
        doc_type="code",
        version="2025",
        section=section,
        section_title="Title",
        heading_path=(),
        text=text,
        citation=CITATION,
        labels=(),
        tokens=len(text.split()),
    )


class Stub:
    """A retriever that returns the same ranked ids for every query."""

    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k, groups=None):
        return [Hit(chunk_id, 1.0 / n) for n, chunk_id in enumerate(self.ids[:k], start=1)]


def stub_scorer(query, texts):
    """Deterministic scores with some ties, from the text alone."""
    return [float(sum(map(ord, text)) % 7) for text in texts]


# 120 chunks, ids c000..c119, with distinct text so the stub scorer tells them apart
IDS = [f"c{n:03d}" for n in range(120)]
CHUNKS = {
    i: make_chunk(i, section=str(n), text=f"text {n} " * (n % 5 + 1)) for n, i in enumerate(IDS)
}
BM25_IDS = IDS[:100]  # c000 first
DENSE_IDS = list(reversed(IDS))[:100]  # c119 first
LISTS = {"bm25 w=3": BM25_IDS, "dense": DENSE_IDS}


def test_metrics_of_the_worked_example():
    # three relevant chunks, one per gold entry, ranked 2nd, 5th and 9th
    ranking = ["x1", "a", "x2", "x3", "b", "x4", "x5", "x6", "c", "x7"]
    gold_sets = [frozenset({"a"}), frozenset({"b"}), frozenset({"c"})]
    metrics = question_metrics(ranking, gold_sets)
    dcg = 1 / math.log2(3) + 1 / math.log2(6) + 1 / math.log2(10)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert metrics["hit@1"] == 0.0
    assert metrics["hit@5"] == 1.0
    assert metrics["mrr@10"] == pytest.approx(0.5)
    assert metrics["ndcg@10"] == pytest.approx(dcg / idcg)  # about 0.62
    assert metrics["coverage@10"] == 1.0
    assert metrics["all_gold@10"] == 1.0
    assert metrics["gold_coverage@10"] == 1.0


def test_finding_one_of_three_gold_entries_is_a_hit_but_not_all_gold():
    ranking = ["a"] + [f"x{n}" for n in range(60)]
    gold_sets = [frozenset({"a"}), frozenset({"b"}), frozenset({"c"})]
    metrics = question_metrics(ranking, gold_sets)
    assert metrics["hit@1"] == 1.0
    assert metrics["mrr@10"] == 1.0
    assert metrics["all_gold@10"] == 0.0
    assert metrics["gold_coverage@10"] == pytest.approx(1 / 3)
    assert metrics["coverage@10"] == pytest.approx(1 / 3)
    assert metrics["ndcg@10"] == pytest.approx(1 / (1 + 1 / math.log2(3) + 1 / math.log2(4)))


def test_hit_at_50_looks_past_the_top_10():
    ranking = [f"x{n}" for n in range(30)] + ["a"]
    metrics = question_metrics(ranking, [frozenset({"a"})])
    assert metrics["hit@10"] == 0.0
    assert metrics["mrr@10"] == 0.0
    assert metrics["ndcg@10"] == 0.0
    assert metrics["hit@50"] == 1.0


def test_coverage_divides_by_at_most_10():
    relevant = frozenset(f"r{n}" for n in range(20))
    metrics = question_metrics(sorted(relevant), [relevant])
    assert metrics["coverage@10"] == 1.0
    assert metrics["ndcg@10"] == pytest.approx(1.0)


def test_metrics_agree_with_eval_retrieval():
    chunks = {i: make_chunk(i, section=s) for i, s in [("a", "1"), ("b", "2"), ("c", "2.1")]}
    chunks |= {f"x{n}": make_chunk(f"x{n}", section=f"9{n}") for n in range(12)}
    ranking = ["x0", "x1", "c", "x2", "b", "x3", "x4", "x5", "x6", "x7", "a"]
    question = {
        "id": "q",
        "type": "lookup",
        "question": "?",
        "gold": [{"file_id": "G04.3", "section": "2"}],
    }
    _, results = evaluate(Stub(ranking), [question], chunks)
    old = results[0]
    prepared = ablation.prepare("set", [question], chunks)[0]
    new = question_metrics(ranking, prepared.gold_sets)
    assert old["status"] == prepared.status == "scored"
    assert new["hit@1"] == float(old["rank"] <= 1)
    assert new["hit@5"] == float(old["rank"] <= 5)
    assert new["mrr@10"] == pytest.approx(1 / old["rank"])
    assert new["coverage@10"] == pytest.approx(old["coverage"])


def test_prepare_sets_statuses():
    chunks = {"a": make_chunk("a", section="1")}
    questions = [
        {
            "id": "1",
            "type": "lookup",
            "question": "?",
            "gold": [{"file_id": "G04.3", "section": "1"}],
        },
        {"id": "2", "type": "refuse", "question": "?", "gold": []},
        {
            "id": "3",
            "type": "lookup",
            "question": "?",
            "gold": [{"file_id": "G04.3", "section": "7"}],
        },
        {
            "id": "4",
            "type": "cross",
            "question": "?",
            "gold": [{"file_id": "G04.3", "section": "1"}, {"file_id": "G09.1", "section": "1"}],
        },
    ]
    prepared = ablation.prepare("set", questions, chunks)
    assert [p.status for p in prepared] == ["scored", "refuse", "gold_not_in_chunks", "scored"]
    assert prepared[3].gold_sets == [frozenset({"a"})]  # the entry in no chunk is left out
    assert prepared[0].key == "set/1"


@pytest.mark.parametrize("depth", [20, 50, 100])
@pytest.mark.parametrize("rrf_k", [10, 60])
def test_offline_hybrid_equals_hybrid_retriever(depth, rrf_k):
    config = Config("h", "hybrid", depth=depth, rrf_k=rrf_k)
    real = HybridRetriever([Stub(BM25_IDS), Stub(DENSE_IDS)], depth=depth, rrf_k=rrf_k)
    expected = [hit.chunk_id for hit in real.search("q", 10)]
    assert ablation.ranked(config, LISTS)[:10] == expected


@pytest.mark.parametrize("method", ["bm25-rerank", "dense-rerank", "hybrid-rerank"])
@pytest.mark.parametrize("rerank_depth", [20, 50, 100])
def test_offline_rerank_equals_rerank_retriever(method, rerank_depth):
    config = Config("r", method, rerank_depth=rerank_depth)
    base = Stub(BM25_IDS)
    if method == "dense-rerank":
        base = Stub(DENSE_IDS)
    if method == "hybrid-rerank":
        base = HybridRetriever([Stub(BM25_IDS), Stub(DENSE_IDS)])
    real = RerankRetriever(base, CHUNKS, depth=rerank_depth, scorer=stub_scorer)
    expected = [hit.chunk_id for hit in real.search("q", 10)]

    question = Prepared("set/q", "set", "q", "lookup", "q", "scored", [frozenset({"c000"})])
    scores = ablation.score_pairs([question], {"set/q": LISTS}, [config], CHUNKS, stub_scorer)
    assert ablation.ranked(config, LISTS, scores["set/q"])[:10] == expected


def test_score_pairs_scores_each_chunk_once_per_question():
    calls = []

    def counting_scorer(query, texts):
        calls.append(len(texts))
        return stub_scorer(query, texts)

    configs = [Config(f"r{d}", "hybrid-rerank", rerank_depth=d) for d in (20, 50, 100)]
    configs.append(Config("b", "bm25-rerank"))
    configs.append(Config("d", "dense-rerank"))
    question = Prepared("set/q", "set", "q", "lookup", "q", "scored", [frozenset({"c000"})])
    scores = ablation.score_pairs([question], {"set/q": LISTS}, configs, CHUNKS, counting_scorer)
    assert len(calls) == 1  # one reranker call per question, shared by every configuration
    assert calls[0] == len(scores["set/q"])  # and no chunk is scored twice
    for config in configs:  # every configuration finds its candidates' scores
        assert set(ablation.candidates(config, LISTS)) <= set(scores["set/q"])


def test_mcnemar_and_interval():
    assert ablation.mcnemar([1, 1, 1, 1, 1], [0, 0, 0, 0, 0]) == pytest.approx(2 / 32)
    assert ablation.mcnemar([1, 0], [1, 0]) == 1.0
    values = [0.0, 1.0] * 50
    low, high = ablation.interval(values, ablation.resamples(len(values), 200))
    assert low <= 0.5 <= high
    assert 0.3 < low < high < 0.7


def test_summary_statistics_and_report(tmp_path):
    questions = [
        Prepared(
            f"s/{n}",
            "s",
            str(n),
            "lookup" if n % 2 else "paraphrase",
            "q",
            "scored",
            [frozenset({IDS[n]})],
        )
        for n in range(10)
    ]
    lists = {q.key: LISTS for q in questions}
    configs = ablation.MAIN
    scores = ablation.score_pairs(questions, lists, configs, CHUNKS, stub_scorer)
    results = ablation.score_configs(questions, lists, scores, configs)
    summary = ablation.summarize(questions, results)
    assert set(summary["s"]["bm25"]) == {"all", "lookup", "paraphrase"}
    assert summary["s"]["bm25"]["all"]["n"] == 10
    assert summary["s"]["bm25"]["all"]["hit@10"] == 1.0  # c000..c009 are bm25's top 10
    stats = ablation.statistics(questions, results, rounds=50)
    assert len(stats["s"]["comparisons"]) == len(ablation.COMPARISONS)

    timing = ablation.latency(
        questions[:3],
        {name: _retriever_for(name) for name in ("bm25", "dense")},
        {"noop": lambda q: None},
        results,
    )
    assert timing["retrievers"]["bm25"]["top10_differs"] == 0
    assert timing["retrievers"]["bm25"]["n"] == 3

    data = {
        "meta": {"commit": "abc"},
        "configs": [{"name": c.name} for c in configs],
        "counts": {"s": {"scored": 10, "refuse": 0, "gold_not_in_chunks": 0}},
        "summary": summary,
        "statistics": stats,
        "latency": timing,
        "setup_seconds": {"bm25 index": 1.0},
    }
    report = tmp_path / "report.md"
    ablation.write_report(report, data)
    text = report.read_text()
    assert "## s: methods" in text
    assert "ndcg@10" in text
    assert "| bm25 | dense |" in text  # a paired comparison row
    assert "## Latency" in text


def _retriever_for(name):
    return Stub(BM25_IDS if name == "bm25" else DENSE_IDS)


def test_make_retriever_knows_every_option():
    chunks = {**CHUNKS, "a": make_chunk("a", text="escalator")}
    assert _make_retriever("bm25", chunks, None).search("escalator", 1)[0].chunk_id == "a"
    assert isinstance(_make_retriever("bm25-rerank", chunks, None), RerankRetriever)
    # every ablation method can be run alone; the fusion is measured by eval.fusion instead
    assert set(RETRIEVERS) == {c.method for c in ablation.MAIN} | {"dense-rerank-fusion"}
    with pytest.raises(ValueError):
        _make_retriever("nope", chunks, None)


def test_dense_rerank_fusion_weighs_in_the_dense_rank(monkeypatch):
    from sfcode.retrieval import dense
    from sfcode.retrieval.hybrid import DENSE_WEIGHT

    monkeypatch.setattr(dense, "DenseRetriever", lambda path: Stub(DENSE_IDS))  # no Qdrant
    plain = _make_retriever("dense-rerank", CHUNKS, Path("build"))
    fused = _make_retriever("dense-rerank-fusion", CHUNKS, Path("build"))
    assert plain._base_weight == 0 and fused._base_weight == DENSE_WEIGHT
