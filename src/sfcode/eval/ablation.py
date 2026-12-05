"""Retrieval ablation: every retrieval method and setting on the same questions, with latency.

Usage (on a GPU node; a CPU works too, only slower)::

    uv run --env-file .env python -m sfcode.eval.ablation \\
        --questions data/eval/model_questions data/eval/studio_style_questions.jsonl \\
        data/eval/studio_questions.jsonl

It needs the chunks in ``CHUNKS_DIR`` and the Qdrant folder that
``python -m sfcode.retrieval.dense index`` builds. ``--quick`` runs only the six methods
(``MAIN``) and skips the settings sweep (``SWEEP``).

How it runs:

1. Retrieve once per scored question: BM25 (one index per heading weight) and dense, the
   top ``MAX_DEPTH`` hits each. Questions are not limited to their groups, as in the API.
2. Build every configuration from these lists the way ``HybridRetriever`` and
   ``RerankRetriever`` build it, so the numbers are those of the real classes. Each
   (question, chunk) pair is scored by the reranker once and the score is reused by every
   configuration, so rerank depths 20, 50 and 100 cost one pass.
3. Score each configuration on each question (``METRICS``), then average per question file
   and per question type. ``hit@k`` is what ``eval.retrieval`` calls ``recall@k``.
4. Bootstrap 95% intervals and paired comparisons for the six methods (``KEY_METRICS``).
5. Latency: the real retriever classes, timed per query on a sample of questions after a
   warm-up, plus the time of each stage. Their top hits are checked against step 2.

Writes to ``build/eval/ablation/``: ``report.md`` (the tables), ``summary.json`` (all
numbers), ``per_question.jsonl`` and ``cache.json`` (the lists and reranker scores of steps
1-2; ``--reuse-cache`` starts from it, which needs no models when ``--latency 0``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sfcode.config import load_settings
from sfcode.eval.retrieval import K, load_questions, matches
from sfcode.retrieval.base import Hit, Retriever, index_text
from sfcode.retrieval.bm25 import BM25Retriever
from sfcode.retrieval.hybrid import CANDIDATES, RRF_K, Scorer, rrf
from sfcode.schema import Chunk, load_chunks

MAX_DEPTH = 100  # hits kept per retriever; the deepest setting of the sweep
HEADING_WEIGHT = 3  # BM25Retriever's default
METRICS = (
    "hit@1",
    "hit@5",
    "hit@10",
    "mrr@10",
    "ndcg@10",
    "coverage@10",
    "all_gold@10",
    "gold_coverage@10",
    "hit@50",
)
KEY_METRICS = ("hit@5", "mrr@10", "ndcg@10")  # these get intervals and paired tests
WARMUP = 5  # untimed queries before timing each retriever


@dataclass(frozen=True)
class Config:
    """One retrieval setting. ``method`` is one of the names of ``eval.retrieval.RETRIEVERS``.

    ``depth`` and ``rrf_k`` are the hybrid's (hits per retriever, RRF constant);
    ``rerank_depth`` is how many hits of the base the reranker orders again.
    """

    name: str
    method: str
    heading_weight: int = HEADING_WEIGHT
    depth: int = CANDIDATES
    rrf_k: int = RRF_K
    rerank_depth: int = CANDIDATES


MAIN = (
    Config("bm25", "bm25"),
    Config("dense", "dense"),
    Config("hybrid", "hybrid"),
    Config("bm25-rerank", "bm25-rerank"),
    Config("dense-rerank", "dense-rerank"),
    Config("hybrid-rerank", "hybrid-rerank"),
)
SWEEP = (
    *(Config(f"bm25 w={w}", "bm25", heading_weight=w) for w in (1, 5)),
    *(Config(f"hybrid k={k}", "hybrid", rrf_k=k) for k in (10, 30, 100)),
    *(Config(f"hybrid depth={d}", "hybrid", depth=d) for d in (20, 100)),
    *(Config(f"bm25-rerank depth={r}", "bm25-rerank", rerank_depth=r) for r in (20, 100)),
    *(Config(f"dense-rerank depth={r}", "dense-rerank", rerank_depth=r) for r in (20, 100)),
    *(Config(f"hybrid-rerank depth={r}", "hybrid-rerank", rerank_depth=r) for r in (20, 100)),
)
# pairs of methods compared question by question: (baseline, challenger)
COMPARISONS = (
    ("bm25", "dense"),
    ("bm25", "hybrid"),
    ("dense", "hybrid"),
    ("bm25", "bm25-rerank"),
    ("hybrid", "hybrid-rerank"),
    ("bm25-rerank", "hybrid-rerank"),
    ("dense", "dense-rerank"),
    ("dense-rerank", "hybrid-rerank"),
)


@dataclass
class Prepared:
    """A question with its gold entries resolved to chunk ids."""

    key: str  # "<question file>/<id>", unique across files
    source: str  # question file name without extension, e.g. "studio_questions"
    id: str
    type: str
    question: str
    status: str  # "scored", "refuse" or "gold_not_in_chunks", as in eval.retrieval
    # chunk ids matching each gold entry that some chunk matches (entries in no chunk left out)
    gold_sets: list[frozenset[str]] = field(default_factory=list)


def prepare(source: str, questions: Iterable[dict[str, Any]], chunks: Mapping[str, Chunk]):
    """Resolve each question's gold entries to the chunk ids they match."""
    by_file: dict[str, list[Chunk]] = {}
    for chunk in chunks.values():
        by_file.setdefault(chunk.file_id, []).append(chunk)
    prepared = []
    for question in questions:
        gold_sets = []
        for entry in question["gold"]:
            ids = frozenset(
                c.chunk_id for c in by_file.get(entry["file_id"], []) if matches(c, entry)
            )
            if ids:
                gold_sets.append(ids)
        if not question["gold"]:
            status = "refuse"
        elif not gold_sets:
            status = "gold_not_in_chunks"
        else:
            status = "scored"
        prepared.append(
            Prepared(
                key=f"{source}/{question['id']}",
                source=source,
                id=question["id"],
                type=question["type"],
                question=question["question"],
                status=status,
                gold_sets=gold_sets,
            )
        )
    return prepared


# ---------------------------------------------------------------- building the rankings


def bm25_list(lists: Mapping[str, list[str]], weight: int) -> list[str]:
    return lists[f"bm25 w={weight}"]


def fuse(first: Sequence[str], second: Sequence[str], depth: int, rrf_k: int) -> list[str]:
    """``HybridRetriever``'s fusion: RRF of the two lists, each cut at ``depth``."""
    rankings = [[Hit(chunk_id, 0.0) for chunk_id in ids[:depth]] for ids in (first, second)]
    return [hit.chunk_id for hit in rrf(rankings, rrf_k)]


def candidates(config: Config, lists: Mapping[str, list[str]]) -> list[str]:
    """What the reranker of a rerank configuration orders: its base's top ``rerank_depth``.

    Mirrors ``RerankRetriever(base, depth=rerank_depth).search(query, K)``: the base is asked
    for ``max(rerank_depth, K)`` hits, and a hybrid base fuses lists that deep.
    """
    want = max(config.rerank_depth, K)
    bm25 = bm25_list(lists, config.heading_weight)
    if config.method == "bm25-rerank":
        return bm25[:want]
    if config.method == "dense-rerank":
        return lists["dense"][:want]
    if config.method == "hybrid-rerank":
        depth = max(config.depth, want)
        return fuse(bm25, lists["dense"], depth, config.rrf_k)[:want]
    raise ValueError(f"{config.name} does not rerank")


def ranked(
    config: Config, lists: Mapping[str, list[str]], scores: Mapping[str, float] | None = None
) -> list[str]:
    """The ranking ``config`` returns for one question, best first, as deep as it goes.

    ``lists`` holds the question's retrieved ids (``"bm25 w=<n>"`` and ``"dense"``);
    ``scores`` maps chunk ids to reranker scores, needed by the rerank methods.
    """
    if config.method == "bm25":
        return bm25_list(lists, config.heading_weight)
    if config.method == "dense":
        return lists["dense"]
    if config.method == "hybrid":
        depth = max(config.depth, K)
        return fuse(bm25_list(lists, config.heading_weight), lists["dense"], depth, config.rrf_k)
    if scores is None:
        raise ValueError(f"{config.name} needs reranker scores")
    pool = candidates(config, lists)
    # stable sort: equal scores keep the base order, as in RerankRetriever
    return sorted(pool, key=lambda chunk_id: scores[chunk_id], reverse=True)


def retrieve(
    questions: Sequence[Prepared],
    bm25s: Mapping[int, Retriever],
    dense: Retriever,
    depth: int = MAX_DEPTH,
) -> dict[str, dict[str, list[str]]]:
    """Search every question once per retriever; return the ids per question key."""
    lists = {}
    for n, question in enumerate(questions, start=1):
        row = {}
        for weight, bm25 in bm25s.items():
            row[f"bm25 w={weight}"] = [h.chunk_id for h in bm25.search(question.question, depth)]
        row["dense"] = [hit.chunk_id for hit in dense.search(question.question, depth)]
        lists[question.key] = row
        _progress("retrieved", n, len(questions))
    return lists


def score_pairs(
    questions: Sequence[Prepared],
    lists: Mapping[str, Mapping[str, list[str]]],
    configs: Sequence[Config],
    chunks: Mapping[str, Chunk],
    scorer: Scorer,
) -> dict[str, dict[str, float]]:
    """Reranker score of every chunk any rerank configuration needs, once per question."""
    rerankers = [config for config in configs if config.method.endswith("-rerank")]
    scores: dict[str, dict[str, float]] = {}
    for n, question in enumerate(questions, start=1):
        pool: dict[str, None] = {}  # an ordered set
        for config in rerankers:
            pool.update(dict.fromkeys(candidates(config, lists[question.key])))
        ids = list(pool)
        values = scorer(question.question, [index_text(chunks[c]) for c in ids]) if ids else []
        scores[question.key] = {c: float(v) for c, v in zip(ids, values, strict=True)}
        _progress("reranked", n, len(questions))
    return scores


# ---------------------------------------------------------------- metrics


def question_metrics(ranking: Sequence[str], gold_sets: Sequence[frozenset[str]]) -> dict:
    """All ``METRICS`` of one ranking. A chunk is relevant when it matches any gold entry.

    - ``hit@k``: a relevant chunk is in the top k (``recall@k`` in ``eval.retrieval``).
    - ``mrr@10``: 1 / rank of the first relevant chunk, 0 when it is not in the top 10.
    - ``ndcg@10``: sum of 1 / log2(rank + 1) over relevant chunks in the top 10, divided by
      the same sum with the relevant chunks ranked first (binary relevance).
    - ``coverage@10``: relevant chunks in the top 10 / min(10, relevant chunks).
    - ``all_gold@10``: every gold entry has a matching chunk in the top 10.
    - ``gold_coverage@10``: share of the gold entries with a matching chunk in the top 10.
    """
    relevant = frozenset().union(*gold_sets)
    flags = [chunk_id in relevant for chunk_id in ranking]
    rank = flags.index(True) + 1 if True in flags else math.inf
    ideal = min(K, len(relevant))
    dcg = sum(1 / math.log2(i + 1) for i, flag in enumerate(flags[:K], start=1) if flag)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, ideal + 1))
    top = set(ranking[:K])
    found = [bool(ids & top) for ids in gold_sets]
    return {
        "hit@1": float(rank <= 1),
        "hit@5": float(rank <= 5),
        "hit@10": float(rank <= K),
        "mrr@10": 1 / rank if rank <= K else 0.0,
        "ndcg@10": dcg / idcg,
        "coverage@10": sum(flags[:K]) / ideal,
        "all_gold@10": float(all(found)),
        "gold_coverage@10": sum(found) / len(found),
        "hit@50": float(rank <= 50),
    }


def score_configs(
    questions: Sequence[Prepared],
    lists: Mapping[str, Mapping[str, list[str]]],
    scores: Mapping[str, Mapping[str, float]],
    configs: Sequence[Config],
) -> dict[str, dict[str, dict[str, Any]]]:
    """``{config name: {question key: metrics plus "top" (the top 10 ids)}}``."""
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for config in configs:
        rows = {}
        for question in questions:
            ranking = ranked(config, lists[question.key], scores.get(question.key))
            rows[question.key] = question_metrics(ranking, question.gold_sets)
            rows[question.key]["top"] = ranking[:K]
        results[config.name] = rows
    return results


def summarize(
    questions: Sequence[Prepared], results: Mapping[str, Mapping[str, Mapping[str, Any]]]
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """``{question file: {config: {"all" or a type: {"n": count, metric: mean}}}}``."""
    summary: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for source in _sources(questions):
        group = [q for q in questions if q.source == source]
        summary[source] = {}
        for name, rows in results.items():
            cells = {}
            for type_name in ["all", *sorted({q.type for q in group})]:
                members = [q for q in group if type_name in ("all", q.type)]
                cell: dict[str, float] = {"n": len(members)}
                for metric in METRICS:
                    cell[metric] = sum(rows[q.key][metric] for q in members) / len(members)
                cells[type_name] = cell
            summary[source][name] = cells
    return summary


# ---------------------------------------------------------------- statistics


def resamples(n: int, rounds: int, seed: int = 0) -> list[list[int]]:
    """Bootstrap index lists, shared by every metric so comparisons are paired."""
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(rounds)]


def interval(values: Sequence[float], draws: Sequence[Sequence[int]]) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean of ``values``."""
    means = sorted(sum(values[i] for i in draw) / len(draw) for draw in draws)
    return means[int(0.025 * len(means))], means[math.ceil(0.975 * len(means)) - 1]


def mcnemar(first: Sequence[float], second: Sequence[float]) -> float:
    """Exact two-sided McNemar p-value for two 0/1 lists over the same questions."""
    b = sum(1 for x, y in zip(first, second, strict=True) if x and not y)
    c = sum(1 for x, y in zip(first, second, strict=True) if y and not x)
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def statistics(
    questions: Sequence[Prepared],
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    rounds: int,
) -> dict[str, Any]:
    """Intervals of ``KEY_METRICS`` for ``MAIN`` and the ``COMPARISONS``, per question file."""
    names = [config.name for config in MAIN if config.name in results]
    out: dict[str, Any] = {}
    for source in _sources(questions):
        keys = [q.key for q in questions if q.source == source]
        draws = resamples(len(keys), rounds)
        intervals = {}
        for name in names:
            intervals[name] = {
                metric: interval([results[name][k][metric] for k in keys], draws)
                for metric in KEY_METRICS
            }
        comparisons = []
        for base, other in COMPARISONS:
            if base not in names or other not in names:
                continue
            row: dict[str, Any] = {"baseline": base, "challenger": other}
            for metric in KEY_METRICS:
                diffs = [results[other][k][metric] - results[base][k][metric] for k in keys]
                row[metric] = {"diff": sum(diffs) / len(diffs), "ci": interval(diffs, draws)}
            hits = (
                [results[base][k]["hit@5"] for k in keys],
                [results[other][k]["hit@5"] for k in keys],
            )
            row["hit@5_mcnemar_p"] = mcnemar(*hits)
            comparisons.append(row)
        out[source] = {"intervals": intervals, "comparisons": comparisons}
    return out


# ---------------------------------------------------------------- latency


def percentiles(times: Sequence[float]) -> dict[str, float]:
    """Mean, p50, p95 and max of ``times`` (milliseconds), nearest-rank percentiles."""
    ordered = sorted(times)

    def at(p: float) -> float:
        return ordered[max(0, math.ceil(p * len(ordered)) - 1)]

    return {
        "n": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "p50": at(0.5),
        "p95": at(0.95),
        "max": ordered[-1],
    }


def time_calls(call: Callable[[str], Any], queries: Sequence[str]) -> tuple[list[float], list]:
    """Run ``call`` on ``WARMUP`` queries untimed, then time it on every query (ms)."""
    for query in queries[:WARMUP]:
        call(query)
    times, outputs = [], []
    for query in queries:
        start = time.perf_counter()
        outputs.append(call(query))
        times.append((time.perf_counter() - start) * 1000)
    return times, outputs


def latency(
    sample: Sequence[Prepared],
    retrievers: Mapping[str, Retriever],
    stages: Mapping[str, Callable[[str], Any]],
    expected: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Time each retriever's ``search(query, K)`` and each stage on ``sample``.

    ``expected`` holds the offline results; each retriever's top hits are compared with
    them, and the questions whose top 10 differ are counted (reranker scores on a GPU can
    differ in the last digits between batches, which can swap near ties).
    """
    queries = [q.question for q in sample]
    out: dict[str, Any] = {"retrievers": {}, "stages": {}}
    for name, retriever in retrievers.items():
        times, hits = time_calls(lambda query, r=retriever: r.search(query, K), queries)
        differ = sum(
            [h.chunk_id for h in found] != expected[name][q.key]["top"]
            for q, found in zip(sample, hits, strict=True)
        )
        out["retrievers"][name] = {**percentiles(times), "top10_differs": differ}
        print(f"latency {name}: p50 {out['retrievers'][name]['p50']:.1f} ms", flush=True)
    for name, call in stages.items():
        times, _ = time_calls(call, queries)
        out["stages"][name] = percentiles(times)
    return out


# ---------------------------------------------------------------- report


def write_report(path: Path, data: Mapping[str, Any]) -> None:
    """Write the tables of ``data`` (the contents of summary.json) as Markdown."""
    lines = ["# Retrieval ablation", ""]
    meta = data["meta"]
    lines += [f"- {key}: {value}" for key, value in meta.items()]
    lines.append("")
    lines += [
        "## Questions",
        "",
        "| file | scored | refuse | gold_not_in_chunks |",
        "|---|---|---|---|",
    ]
    for source, counts in data["counts"].items():
        cells = [str(counts[s]) for s in ("scored", "refuse", "gold_not_in_chunks")]
        lines.append(f"| {source} | " + " | ".join(cells) + " |")
    lines.append("")
    main = [c["name"] for c in data["configs"] if c["name"] in {m.name for m in MAIN}]
    lat = (data.get("latency") or {}).get("retrievers", {})
    for source, by_config in data["summary"].items():
        stats = data["statistics"][source]
        lines += [f"## {source}: methods", ""]
        lines += _metric_table(by_config, main, stats["intervals"], lat)
        lines += ["", f"### {source}: by question type (ndcg@10 / hit@5)", ""]
        types = [t for t in by_config[main[0]] if t != "all"]
        lines.append(
            "| method | "
            + " | ".join(f"{t} (n={by_config[main[0]][t]['n']})" for t in types)
            + " |"
        )
        lines.append("|---" * (len(types) + 1) + "|")
        for name in main:
            cells = [
                f"{by_config[name][t]['ndcg@10']:.3f} / {by_config[name][t]['hit@5']:.3f}"
                for t in types
            ]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += ["", f"### {source}: paired comparisons (challenger - baseline, 95% CI)", ""]
        lines.append(
            "| baseline | challenger | " + " | ".join(KEY_METRICS) + " | McNemar p (hit@5) |"
        )
        lines.append("|---" * (len(KEY_METRICS) + 3) + "|")
        for row in stats["comparisons"]:
            cells = [
                f"{row[m]['diff']:+.3f} [{row[m]['ci'][0]:+.3f}, {row[m]['ci'][1]:+.3f}]"
                for m in KEY_METRICS
            ]
            lines.append(
                f"| {row['baseline']} | {row['challenger']} | "
                + " | ".join(cells)
                + f" | {row['hit@5_mcnemar_p']:.3g} |"
            )
        sweep = [c["name"] for c in data["configs"] if c["name"] not in main]
        if sweep:
            lines += ["", f"### {source}: settings sweep", ""]
            lines += _metric_table(by_config, [*main, *sweep], {}, {})
        lines.append("")
    if data.get("latency"):
        lines += ["## Latency (ms per query)", ""]
        lines.append("| what | n | mean | p50 | p95 | max | top 10 differs |")
        lines.append("|---|---|---|---|---|---|---|")
        for name, row in data["latency"]["retrievers"].items():
            lines.append(
                f"| {name} | {row['n']} | {row['mean']:.1f} | {row['p50']:.1f} | "
                f"{row['p95']:.1f} | {row['max']:.1f} | {row['top10_differs']} |"
            )
        for name, row in data["latency"]["stages"].items():
            lines.append(
                f"| stage: {name} | {row['n']} | {row['mean']:.1f} | {row['p50']:.1f} | "
                f"{row['p95']:.1f} | {row['max']:.1f} | |"
            )
        lines.append("")
    if data.get("setup_seconds"):
        lines += ["## Setup (seconds)", ""]
        lines += [f"- {key}: {value:.1f}" for key, value in data["setup_seconds"].items()]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _metric_table(by_config, names, intervals, lat) -> list[str]:
    header = ["method", *METRICS]
    if lat:
        header += ["p50 ms", "p95 ms"]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for name in names:
        cell = by_config[name]["all"]
        values = []
        for metric in METRICS:
            text = f"{cell[metric]:.3f}"
            if name in intervals and metric in intervals[name]:
                low, high = intervals[name][metric]
                text += f" [{low:.3f}, {high:.3f}]"
            values.append(text)
        if lat:
            row = lat.get(name)
            values += [f"{row['p50']:.0f}", f"{row['p95']:.0f}"] if row else ["", ""]
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    return lines


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    """Run the ablation over the chunks in ``CHUNKS_DIR``; see the module docstring."""
    parser = argparse.ArgumentParser(prog="python -m sfcode.eval.ablation")
    parser.add_argument("--questions", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, help="default: build/eval/ablation")
    parser.add_argument("--quick", action="store_true", help="only the six methods")
    parser.add_argument("--reuse-cache", action="store_true", help="start from cache.json")
    parser.add_argument("--latency", type=int, default=100, help="questions timed; 0 skips")
    parser.add_argument("--bootstrap", type=int, default=1000, help="bootstrap rounds")
    args = parser.parse_args(argv)

    settings = load_settings()
    build_dir = settings.chunks_dir.parent
    out_dir = args.out or build_dir / "eval" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = MAIN if args.quick else (*MAIN, *SWEEP)
    weights = sorted({config.heading_weight for config in configs})

    chunks = load_chunks(settings.chunks_dir)
    prepared: list[Prepared] = []
    for path in args.questions:
        prepared += prepare(path.stem, load_questions(path), chunks)
    scored = [q for q in prepared if q.status == "scored"]
    counts = {
        source: {
            status: sum(q.source == source and q.status == status for q in prepared)
            for status in ("scored", "refuse", "gold_not_in_chunks")
        }
        for source in _sources(prepared)
    }
    print(f"{len(chunks)} chunks; questions: {counts}", flush=True)

    fingerprint = _fingerprint(chunks, scored, configs)
    cache_file = out_dir / "cache.json"
    setup: dict[str, float] = {}
    bm25s: dict[int, Retriever] = {}
    dense = None

    def open_retrievers() -> None:
        nonlocal dense
        for weight in weights:
            start = time.perf_counter()
            bm25s[weight] = BM25Retriever(chunks.values(), heading_weight=weight)
            setup[f"bm25 index (w={weight})"] = time.perf_counter() - start
        qdrant = build_dir / "qdrant"
        if not qdrant.is_dir():
            raise SystemExit(f"No vector index at {qdrant}: run python -m sfcode.retrieval.dense")
        from sfcode.retrieval.dense import DenseRetriever

        start = time.perf_counter()
        dense = DenseRetriever(qdrant)
        dense.search("warm up", 1)  # loads bge-m3
        setup["dense open + model load"] = time.perf_counter() - start

    if args.reuse_cache:
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
        if cache["fingerprint"] != fingerprint:
            raise SystemExit("cache.json was made from other chunks, questions or settings")
        lists, scores = cache["lists"], cache["scores"]
    else:
        open_retrievers()
        from sfcode.retrieval.hybrid import rerank_scores

        start = time.perf_counter()
        lists = retrieve(scored, bm25s, dense)
        setup["retrieve all questions"] = time.perf_counter() - start
        start = time.perf_counter()
        scores = score_pairs(scored, lists, configs, chunks, rerank_scores)
        setup["rerank all questions (incl. model load)"] = time.perf_counter() - start
        cache = {"fingerprint": fingerprint, "lists": lists, "scores": scores}
        cache_file.write_text(json.dumps(cache), encoding="utf-8")

    results = score_configs(scored, lists, scores, configs)
    summary = summarize(scored, results)
    stats = statistics(scored, results, args.bootstrap)

    timing = None
    if args.latency > 0:
        if dense is None:
            open_retrievers()
        timing = _run_latency(scored, args.latency, bm25s, dense, chunks, results)

    data = {
        "meta": _meta(chunks, args),
        "configs": [asdict(config) for config in configs],
        "counts": counts,
        "summary": summary,
        "statistics": stats,
        "latency": timing,
        "setup_seconds": setup,
    }
    (out_dir / "summary.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    with (out_dir / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for name, rows in results.items():
            for question in scored:
                row = {"config": name, "source": question.source, "id": question.id}
                row |= {"type": question.type, **rows[question.key]}
                f.write(json.dumps(row) + "\n")
    write_report(out_dir / "report.md", data)
    print(f"Wrote {out_dir / 'report.md'}, summary.json, per_question.jsonl and cache.json")


def _run_latency(scored, size, bm25s, dense, chunks, results) -> dict[str, Any]:
    """Build the six methods with the real classes and time them on a seeded sample."""
    from sfcode.retrieval import dense as dense_module
    from sfcode.retrieval.hybrid import HybridRetriever, RerankRetriever, rerank_scores

    bm25 = bm25s[HEADING_WEIGHT]
    hybrid = HybridRetriever([bm25, dense])
    retrievers = {
        "bm25": bm25,
        "dense": dense,
        "hybrid": hybrid,
        "bm25-rerank": RerankRetriever(bm25, chunks),
        "dense-rerank": RerankRetriever(dense, chunks),
        "hybrid-rerank": RerankRetriever(hybrid, chunks),
    }

    spent: list[float] = []  # reranker time only, without the hybrid search before it

    def rerank_stage(query: str) -> list[float]:
        texts = [index_text(chunks[h.chunk_id]) for h in hybrid.search(query, CANDIDATES)]
        start = time.perf_counter()
        scores = rerank_scores(query, texts)
        spent.append((time.perf_counter() - start) * 1000)
        return scores

    stages = {
        f"bm25 search k={CANDIDATES}": lambda q: bm25.search(q, CANDIDATES),
        "bge-m3 query encode": lambda q: dense_module.encode([q]),
        f"dense search k={CANDIDATES} (encode + matmul)": lambda q: dense.search(q, CANDIDATES),
    }
    sample = random.Random(0).sample(list(scored), min(size, len(scored)))
    timing = latency(sample, retrievers, stages, results)
    time_calls(rerank_stage, [q.question for q in sample])
    warmed = min(WARMUP, len(sample))  # the first calls were the untimed warm-up
    timing["stages"][f"rerank {CANDIDATES} candidates"] = percentiles(spent[warmed:])
    return timing


def _meta(chunks: Mapping[str, Chunk], args: argparse.Namespace) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    device = "cpu"
    dtype = "float32"
    try:
        import torch

        from sfcode.retrieval.hybrid import rerank_dtype

        if torch.cuda.is_available():
            device = torch.cuda.get_device_name(0)
        elif torch.backends.mps.is_available():
            device = "mps"
        dtype = rerank_dtype()
    except ImportError:
        pass
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "chunks": len(chunks),
        "device": device,
        "reranker_dtype": dtype,
        "host": platform.node(),
        "questions": " ".join(str(p) for p in args.questions),
        "bootstrap_rounds": args.bootstrap,
    }


def _fingerprint(chunks: Mapping[str, Chunk], questions: Sequence[Prepared], configs) -> str:
    digest = hashlib.sha256()
    for part in (sorted(chunks), [q.key for q in questions], [c.name for c in configs]):
        digest.update("\n".join(part).encode())
    digest.update(str(MAX_DEPTH).encode())
    return digest.hexdigest()


def _sources(questions: Iterable[Prepared]) -> list[str]:
    return list(dict.fromkeys(q.source for q in questions))  # first-seen order


def _progress(what: str, n: int, total: int) -> None:
    if n == total or n % 50 == 0:
        print(f"{what} {n}/{total}", flush=True)


if __name__ == "__main__":
    main()
