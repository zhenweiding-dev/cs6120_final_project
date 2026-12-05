"""Rerank + dense fusion: does adding the dense rank to the reranker's order help?

dense-rerank orders the top ``CANDIDATES`` dense hits by the reranker alone. Here the final
score also counts each chunk's dense rank, with weight ``alpha``, in two forms:

- ``rrf``: ``1 / (k + rerank rank) + alpha / (k + dense rank)``, reciprocal rank fusion
  with a weight. Uses only ranks, so the scales of the two scores do not matter.
- ``linear``: the reranker score scaled to 0-1 within the question (min-max) plus
  ``alpha`` times the dense rank scaled to 0-1 (1 for the first hit, 0 for the last).

``alpha = 0`` is plain dense-rerank in both forms. The dense scores themselves are not in
the cache, only the dense order, so both forms use the dense rank.

No model runs: everything comes from the ``cache.json`` that ``eval.ablation`` writes. The
setting is chosen on the first question file (``--questions``, the model questions) by
ndcg@10; the other files only report it, so they are not used to pick it.

Usage::

    uv run --env-file .env python -m sfcode.eval.fusion \\
        --questions data/eval/model_questions data/eval/studio_style_questions.jsonl \\
        data/eval/studio_questions.jsonl

Writes ``build/eval/fusion/report.md`` and ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sfcode.config import load_settings
from sfcode.eval import ablation
from sfcode.eval.retrieval import load_questions
from sfcode.retrieval.hybrid import CANDIDATES, rerank_order
from sfcode.schema import load_chunks

METRICS = ("hit@1", "hit@5", "hit@10", "mrr@10", "ndcg@10")
CHOOSE_BY = "ndcg@10"


@dataclass(frozen=True)
class Fusion:
    """One fusion setting; ``alpha = 0`` is dense-rerank."""

    mode: str  # "rrf" or "linear"
    alpha: float
    k: int = 60  # the rrf constant; unused by "linear"

    @property
    def name(self) -> str:
        if self.alpha == 0:
            return "dense-rerank"
        if self.mode == "rrf":
            return f"rrf k={self.k} a={self.alpha:g}"
        return f"linear a={self.alpha:g}"


BASELINE = Fusion("rrf", 0.0)
SETTINGS = (
    BASELINE,
    *(Fusion("rrf", a, k) for k in (10, 60) for a in (0.1, 0.25, 0.5, 0.75, 1.0)),
    *(Fusion("linear", a) for a in (0.05, 0.1, 0.2, 0.3, 0.5)),
)


def fused(
    dense_ids: Sequence[str],
    scores: Mapping[str, float],
    fusion: Fusion,
    depth: int = CANDIDATES,
) -> list[str]:
    """The top ``depth`` dense hits ordered by ``fusion``, best first.

    Ties keep the reranker's order, which itself keeps the dense order on equal scores,
    so ``alpha = 0`` returns exactly what ``RerankRetriever`` returns.
    """
    pool = list(dense_ids[:depth])
    by_rerank = sorted(pool, key=lambda c: scores[c], reverse=True)  # stable, as in Rerank
    if fusion.alpha == 0 or len(pool) < 2:
        return by_rerank
    if fusion.mode == "rrf":  # what RerankRetriever(base_weight=alpha, fusion_k=k) returns
        return [c for c, _ in rerank_order(pool, scores, fusion.alpha, fusion.k)]
    if fusion.mode == "linear":
        dense_rank = {c: i for i, c in enumerate(pool, start=1)}
        low = min(scores[c] for c in pool)
        span = max(scores[c] for c in pool) - low or 1.0  # all equal: every scaled score is 0
        last = len(pool) - 1
        value = {
            c: (scores[c] - low) / span + fusion.alpha * (1 - (dense_rank[c] - 1) / last)
            for c in pool
        }
    else:
        raise ValueError(f"unknown fusion mode {fusion.mode!r}")
    return sorted(by_rerank, key=lambda c: value[c], reverse=True)


def evaluate(
    questions: Sequence[ablation.Prepared],
    lists: Mapping[str, Mapping[str, list[str]]],
    scores: Mapping[str, Mapping[str, float]],
    settings: Sequence[Fusion],
) -> dict[str, dict[str, dict[str, Any]]]:
    """``{setting name: {question key: metrics}}``, in the form ``ablation.summarize`` reads."""
    results = {}
    for fusion in settings:
        rows = {}
        for question in questions:
            ranking = fused(lists[question.key]["dense"], scores[question.key], fusion)
            rows[question.key] = ablation.question_metrics(ranking, question.gold_sets)
        results[fusion.name] = rows
    return results


def compare(
    questions: Sequence[ablation.Prepared],
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    challenger: str,
    rounds: int,
) -> dict[str, Any]:
    """``challenger`` minus dense-rerank per question file: mean, 95% interval, McNemar p."""
    out = {}
    for source in ablation._sources(questions):
        keys = [q.key for q in questions if q.source == source]
        draws = ablation.resamples(len(keys), rounds)
        base, other = results[BASELINE.name], results[challenger]
        row: dict[str, Any] = {}
        for metric in ablation.KEY_METRICS:
            diffs = [other[k][metric] - base[k][metric] for k in keys]
            row[metric] = {"diff": sum(diffs) / len(diffs), "ci": ablation.interval(diffs, draws)}
        row["hit@5_mcnemar_p"] = ablation.mcnemar(
            [base[k]["hit@5"] for k in keys], [other[k]["hit@5"] for k in keys]
        )
        out[source] = row
    return out


def choose(summary: Mapping[str, Any], source: str) -> str:
    """The setting with the best ``CHOOSE_BY`` on ``source``; ties go to the earlier one."""
    names = [fusion.name for fusion in SETTINGS]
    return max(names, key=lambda name: summary[source][name]["all"][CHOOSE_BY])


def write_report(path: Path, data: Mapping[str, Any]) -> None:
    summary, chosen, dev = data["summary"], data["chosen"], data["dev"]
    lines = [
        "# Rerank + dense fusion",
        "",
        f"- cache: {data['cache']}",
        f"- chosen on {dev} by {CHOOSE_BY}: **{chosen}**",
        f"- candidates: the top {CANDIDATES} dense hits (as dense-rerank)",
        "",
    ]
    for source, by_name in summary.items():
        n = by_name[BASELINE.name]["all"]["n"]
        lines += [f"## {source} (n={n})", ""]
        lines += ["| setting | " + " | ".join(METRICS) + " |"]
        lines += ["|---" * (len(METRICS) + 1) + "|"]
        for fusion in SETTINGS:
            cells = by_name[fusion.name]["all"]
            mark = " (chosen)" if fusion.name == chosen else ""
            values = " | ".join(f"{cells[m]:.3f}" for m in METRICS)
            lines.append(f"| {fusion.name}{mark} | {values} |")
        row = data["comparison"][source]
        diffs = " | ".join(
            f"{row[m]['diff']:+.3f} [{row[m]['ci'][0]:+.3f}, {row[m]['ci'][1]:+.3f}]"
            for m in ablation.KEY_METRICS
        )
        lines += [
            "",
            f"{chosen} minus dense-rerank (95% interval):",
            "",
            "| " + " | ".join(ablation.KEY_METRICS) + " | McNemar p (hit@5) |",
            "|---" * (len(ablation.KEY_METRICS) + 1) + "|",
            f"| {diffs} | {row['hit@5_mcnemar_p']:.3g} |",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Sweep ``SETTINGS`` on the ablation's cache; see the module docstring."""
    parser = argparse.ArgumentParser(prog="python -m sfcode.eval.fusion")
    parser.add_argument("--questions", type=Path, nargs="+", required=True)
    parser.add_argument("--cache", type=Path, help="default: build/eval/ablation/cache.json")
    parser.add_argument("--out", type=Path, help="default: build/eval/fusion")
    parser.add_argument("--bootstrap", type=int, default=1000, help="bootstrap rounds")
    args = parser.parse_args(argv)

    settings = load_settings()
    build_dir = settings.chunks_dir.parent
    cache_file = args.cache or build_dir / "eval" / "ablation" / "cache.json"
    out_dir = args.out or build_dir / "eval" / "fusion"
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks(settings.chunks_dir)
    prepared: list[ablation.Prepared] = []
    for path in args.questions:
        prepared += ablation.prepare(path.stem, load_questions(path), chunks)
    scored = [q for q in prepared if q.status == "scored"]

    cache = json.loads(cache_file.read_text(encoding="utf-8"))
    expected = ablation._fingerprint(chunks, scored, (*ablation.MAIN, *ablation.SWEEP))
    if cache["fingerprint"] != expected:
        raise SystemExit(f"{cache_file} was made from other chunks or questions")

    results = evaluate(scored, cache["lists"], cache["scores"], SETTINGS)
    summary = ablation.summarize(scored, results)
    dev = scored[0].source  # the first question file picks the setting
    chosen = choose(summary, dev)
    data = {
        "cache": str(cache_file),
        "dev": dev,
        "chosen": chosen,
        "summary": summary,
        "comparison": compare(scored, results, chosen, args.bootstrap),
    }
    (out_dir / "summary.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    write_report(out_dir / "report.md", data)
    print(f"chosen on {dev}: {chosen}; wrote {out_dir}/report.md and summary.json")


if __name__ == "__main__":
    main()
