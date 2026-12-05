"""Tests for the rerank + dense fusion sweep, on made-up rankings and scores (no model)."""

import json

import pytest

from sfcode.eval import fusion
from sfcode.eval.ablation import Prepared
from sfcode.eval.fusion import Fusion, fused

DENSE = [f"c{n}" for n in range(6)]  # dense order: c0 first
# the reranker disagrees: c5 best, then c3, ...; c1 and c2 tie
SCORES = {"c0": 0.2, "c1": 0.5, "c2": 0.5, "c3": 0.8, "c4": 0.1, "c5": 0.9}


def test_alpha_zero_is_dense_rerank():
    expected = ["c5", "c3", "c1", "c2", "c0", "c4"]  # the tie keeps the dense order
    assert fused(DENSE, SCORES, Fusion("rrf", 0.0)) == expected
    assert fused(DENSE, SCORES, Fusion("linear", 0.0)) == expected


@pytest.mark.parametrize("mode", ["rrf", "linear"])
def test_large_alpha_tends_to_the_dense_order(mode):
    assert fused(DENSE, SCORES, Fusion(mode, 1000.0)) == DENSE


def test_rrf_value_by_hand():
    # k=1, alpha=1: c5 = 1/2 + 1/7, c3 = 1/3 + 1/5, c0 = 1/6 + 1/2, c1 = 1/4 + 1/3
    ranking = fused(DENSE, SCORES, Fusion("rrf", 1.0, k=1))
    assert ranking[:3] == ["c0", "c5", "c1"]  # 0.667, 0.643, 0.583


def test_only_the_top_depth_dense_hits_are_used():
    assert set(fused(DENSE, SCORES, Fusion("rrf", 0.5), depth=3)) == {"c0", "c1", "c2"}


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        fused(DENSE, SCORES, Fusion("nope", 0.5))


def test_baseline_is_named_like_the_ablation_method():
    assert fusion.BASELINE.name == "dense-rerank"
    names = [setting.name for setting in fusion.SETTINGS]
    assert len(names) == len(set(names))  # every setting has its own row


def test_sweep_chooses_on_the_first_file_and_writes_a_report(tmp_path):
    questions = [
        Prepared(f"{source}/{n}", source, str(n), "lookup", "q", "scored", [frozenset({gold})])
        for source in ("dev", "test")
        for n, gold in enumerate(["c0", "c1", "c5"])
    ]
    lists = {q.key: {"dense": DENSE} for q in questions}
    scores = {q.key: SCORES for q in questions}
    results = fusion.evaluate(questions, lists, scores, fusion.SETTINGS)
    assert results["dense-rerank"]["dev/2"]["hit@1"] == 1.0  # c5 is the reranker's first

    summary = fusion.ablation.summarize(questions, results)
    chosen = fusion.choose(summary, "dev")
    best = max(summary["dev"][s.name]["all"]["ndcg@10"] for s in fusion.SETTINGS)
    assert summary["dev"][chosen]["all"]["ndcg@10"] == best

    data = {
        "cache": "cache.json",
        "dev": "dev",
        "chosen": chosen,
        "summary": summary,
        "comparison": fusion.compare(questions, results, chosen, rounds=50),
    }
    json.dumps(data)  # summary.json must be writable
    report = tmp_path / "report.md"
    fusion.write_report(report, data)
    text = report.read_text()
    assert "## dev (n=3)" in text and "## test (n=3)" in text
    assert "(chosen)" in text
