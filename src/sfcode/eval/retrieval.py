"""Retrieval evaluation: run a question file through a ``Retriever`` and score the hits.

A hit counts as relevant when it matches a gold entry of the question (section number,
quote or both), never by ``chunk_id``, so questions stay valid when the chunking changes.

Usage::

    uv run --env-file .env python -m sfcode.eval.retrieval --retriever bm25 --questions PATH
    uv run --env-file .env python -m sfcode.eval.retrieval --retriever dense --questions PATH

``PATH`` is a question JSONL such as ``data/eval/studio_style_questions.jsonl``, or a folder
whose ``.jsonl`` files are read together, such as ``data/eval/model_questions``.
``--retriever`` is one of ``RETRIEVERS``; every option but ``bm25`` and ``bm25-rerank`` needs
the Qdrant folder that ``python -m sfcode.retrieval.dense index`` builds. The ablation of all
of them, with more metrics and latency, is ``python -m sfcode.eval.ablation``;
``dense-rerank-fusion`` is measured by ``python -m sfcode.eval.fusion``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sfcode.config import load_settings
from sfcode.retrieval.base import Retriever
from sfcode.retrieval.bm25 import BM25Retriever
from sfcode.schema import Chunk, load_chunks

K = 10  # every metric looks at the top 10 hits
RETRIEVERS = (
    "bm25",
    "dense",
    "hybrid",
    "bm25-rerank",
    "dense-rerank",
    "hybrid-rerank",
    "dense-rerank-fusion",  # the system's retrieval: dense-rerank plus the dense rank
)
METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10", "coverage@10")
STATUSES = ("scored", "gold_not_in_chunks", "refuse")
_PART = re.compile(r"\d+|[A-Za-z]+")  # one run of digits or one run of letters


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Read one question file, or every ``.jsonl`` in a folder, one JSON object per line.

    Folder files are read in name order, so ``--limit`` and seeded samples get the same questions.
    """
    # glob("*.jsonl") lists the folder's question files only, so other files like Icon are skipped
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    questions = []
    for file in files:
        with file.open(encoding="utf-8") as f:
            questions += [json.loads(line) for line in f if line.strip()]  # skip blank lines
    return questions


def is_under(number: str, gold: str) -> bool:
    """Return True if section ``number`` is ``gold`` or lies under it.

    Both are compared as lists of digit runs and letter runs, so ``1011.5`` holds
    ``1011.5.2`` but not ``1011.50``, and ``150.0(k)2`` holds ``150.0(k)2F``.
    """
    # "150.0(k)2F" -> ["150", "0", "k", "2", "F"]; dots, brackets and hyphens only separate
    parts, gold_parts = _PART.findall(number), _PART.findall(gold)
    # [:n] keeps the first n parts, so this asks "does number start with all of gold's parts"
    return len(gold_parts) > 0 and parts[: len(gold_parts)] == gold_parts


def finest_number(chunk: Chunk) -> str | None:
    """Return the chunk's most specific section number; ``None`` for an unnumbered chunk.

    The energy code keeps sub-item numbers only in ``heading_path`` (``150.0(k)2F Dimming
    controls`` under section ``150.0(k)``), so the deepest heading whose first word lies under
    ``section`` wins; headings above the section, like ``405 Ramps`` over ``405.2``, do not.
    """
    if chunk.section is None:
        return None
    for heading in reversed(chunk.heading_path):  # deepest heading first
        words = heading.split()
        if words and is_under(words[0], chunk.section):
            return words[0]
    return chunk.section


def matches(chunk: Chunk, gold: Mapping[str, str]) -> bool:
    """Return True if ``chunk`` matches one gold entry: same file, then section and/or quote.

    The quote is looked up in ``text`` only, not in the headings: gold quotes are body
    sentences.
    """
    if chunk.file_id != gold["file_id"]:
        return False
    if "section" in gold:
        number = finest_number(chunk)
        if number is None or not is_under(number, gold["section"]):
            return False
    if "quote" in gold:
        return _squash(gold["quote"]) in _squash(chunk.text)
    return True


def _squash(text: str) -> str:
    """Collapse every run of whitespace to one space, so line breaks do not break a quote."""
    # split() with no argument splits on any whitespace, non-breaking spaces (\xa0) included
    return " ".join(text.split())


def evaluate(
    retriever: Retriever, questions: Sequence[dict[str, Any]], chunks: Mapping[str, Chunk]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Search every question; return the summary (overall and per type) and one result each.

    Questions without gold (``refuse``) and questions whose gold matches no loaded chunk get
    their own status and are left out of the averages, instead of counting as misses.
    """
    results = []
    for question in questions:
        gold = question["gold"]
        relevant = {cid for cid, chunk in chunks.items() if any(matches(chunk, g) for g in gold)}
        result = {
            "id": question["id"],
            "type": question["type"],
            "status": "scored",
            "rank": None,
            "top_ids": [],
            "relevant": [],
            "total_relevant": len(relevant),
            "coverage": None,
        }
        if not gold:
            result["status"] = "refuse"
        elif not relevant:
            result["status"] = "gold_not_in_chunks"  # group not built yet, or a wrong label
        else:
            top_ids = [hit.chunk_id for hit in retriever.search(question["question"], k=K)]
            flags = [chunk_id in relevant for chunk_id in top_ids]
            if True in flags:
                result["rank"] = flags.index(True) + 1  # 1-based rank of the first relevant hit
            result.update(top_ids=top_ids, relevant=flags)
            # a gold section can hold more than 10 chunks, so divide by at most 10
            result["coverage"] = sum(flags) / min(K, len(relevant))  # sum counts the Trues
        results.append(result)
    return summarize(results), results


def summarize(results: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Count the statuses and average the metrics of scored questions, overall and per type."""
    summary = {}
    for name in ["all", *sorted({result["type"] for result in results})]:
        group = [result for result in results if name in ("all", result["type"])]
        row: dict[str, Any] = {status: 0 for status in STATUSES}
        for result in group:
            row[result["status"]] += 1
        scores = [_scores(result) for result in group if result["status"] == "scored"]
        for metric in METRICS:
            values = [score[metric] for score in scores]
            row[metric] = sum(values) / len(values) if values else None
        summary[name] = row
    return summary


def _scores(result: dict[str, Any]) -> dict[str, float]:
    """Return the metrics of one scored question; no relevant hit in the top 10 scores 0."""
    rank = result["rank"] or K + 1  # None becomes 11, outside every cutoff
    return {
        "recall@1": float(rank <= 1),
        "recall@5": float(rank <= 5),
        "recall@10": float(rank <= 10),
        "mrr@10": 1 / rank if rank <= K else 0.0,
        "coverage@10": result["coverage"],
    }


def _make_retriever(name: str, chunks: Mapping[str, Chunk], build_dir: Path) -> Retriever:
    """Build one of ``RETRIEVERS`` with the default settings of each class.

    Dense and the reranker are imported here, so BM25 runs without the ml group.
    """
    if name not in RETRIEVERS:
        raise ValueError(f"Unknown retriever {name!r}; choose one of {', '.join(RETRIEVERS)}")
    from sfcode.retrieval.hybrid import DENSE_WEIGHT, HybridRetriever, RerankRetriever

    bm25 = BM25Retriever(chunks.values())
    if name == "bm25":
        return bm25
    if name == "bm25-rerank":
        return RerankRetriever(bm25, chunks)
    from sfcode.retrieval.dense import DenseRetriever

    dense = DenseRetriever(build_dir / "qdrant")  # the folder `dense index` writes
    if name == "dense":
        return dense
    if name == "dense-rerank":
        return RerankRetriever(dense, chunks)
    if name == "dense-rerank-fusion":
        return RerankRetriever(dense, chunks, base_weight=DENSE_WEIGHT)
    hybrid = HybridRetriever([bm25, dense])
    if name == "hybrid":
        return hybrid
    return RerankRetriever(hybrid, chunks)  # hybrid-rerank


def _print_summary(summary: dict[str, dict[str, Any]]) -> None:
    """Print one row per type: the status counts, then the metrics with 3 decimals."""
    columns = (*STATUSES, *METRICS)
    # {x:>{w}} right-aligns x in w characters; each column is as wide as its name plus 2
    print(f"{'type':<16}" + "".join(f"{column:>{len(column) + 2}}" for column in columns))
    for name, row in summary.items():
        line = f"{name:<16}"
        for column in columns:
            value = row[column]
            if value is None:
                value = "-"  # the type has no scored question
            elif column in METRICS:
                value = f"{value:.3f}"
            line += f"{value:>{len(column) + 2}}"
        print(line)


def main(argv: list[str] | None = None) -> None:
    """Evaluate one retriever on one question file or folder over the chunks in ``CHUNKS_DIR``."""
    parser = argparse.ArgumentParser(prog="python -m sfcode.eval.retrieval")
    parser.add_argument("--retriever", choices=RETRIEVERS, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    args = parser.parse_args(argv)  # argv=None makes argparse read sys.argv[1:]

    settings = load_settings()
    build_dir = settings.chunks_dir.parent  # ./build/chunks -> ./build
    chunks = load_chunks(settings.chunks_dir)
    retriever = _make_retriever(args.retriever, chunks, build_dir)
    summary, results = evaluate(retriever, load_questions(args.questions), chunks)
    _print_summary(summary)

    # stem drops the extension: "studio_questions.jsonl" -> "studio_questions"; a folder keeps it
    out_file = build_dir / "eval" / f"{args.retriever}_{args.questions.stem}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"Wrote {len(results)} results to {out_file}")


if __name__ == "__main__":
    main()
