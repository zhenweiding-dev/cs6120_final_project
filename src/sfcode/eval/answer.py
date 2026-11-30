"""Answer evaluation: answer each question of a file, check the answers, have Claude judge them.

Usage::

    uv run --env-file .env --group eval python -m sfcode.eval.answer run --questions FILE
    uv run --env-file .env --group eval python -m sfcode.eval.answer sheet --results FILE
    uv run --env-file .env --group eval python -m sfcode.eval.answer agreement \\
        --results FILE --sheet FILE

``run --limit 10`` answers only the first 10 questions.

The checks of one answer, ``None`` where a check does not apply:

- ``sections_exist``: every section number the answer writes is in the chunks.
- ``cites_gold``: an answered question cites a chunk of its gold section or quote.
- ``refused_correctly``: a ``refuse`` question is refused.
- ``answered``: a question whose gold is in the chunks is not refused.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from sfcode.config import load_settings
from sfcode.eval.retrieval import _make_retriever, finest_number, is_under, load_questions, matches
from sfcode.generation.answer import answer
from sfcode.retrieval.base import index_text
from sfcode.schema import Chunk, load_chunks

JUDGE_MODEL = "claude-opus-5-5"
CHECKS = ("sections_exist", "cites_gold", "refused_correctly", "answered")
SHEET_SIZE = 30  # answers people score, 10 each
SCORERS = 3
_SHEET_COLUMNS = ("id", "sentence", "scorer", "question", "text", "sources", "supported")

# "Section 1011.5.2", "Sec. 134(c)(1)", "§ 11B-404.2"; not "Table 9"
_SECTION = re.compile(r"(?:\bSections?|\bSec\.|§+)\s*(\d[\dA-Za-z.()\-]*[\dA-Za-z)])")

_JUDGE_INSTRUCTIONS = """You check whether an answer about building regulations says only what \
its sources say. The answer cites its sources with numbers such as [1] or [2][3]; the sources \
follow it, numbered the same way.

Split the answer into sentences. For each sentence, list the source numbers it cites and decide \
whether those sources state everything it says.
- Judge only by what the cited sources say, not by what you know: a true sentence that the \
cited sources do not state is not supported.
- A rewording counts, and so does simple arithmetic on the sources' numbers.
- A sentence that cites no source is not supported, and neither is one that is only partly in \
its sources."""

_VERDICTS = {
    "type": "object",
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "string"},
                    "sources": {"type": "array", "items": {"type": "integer"}},
                    "supported": {"type": "boolean"},
                },
                "required": ["sentence", "sources", "supported"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["sentences"],
    "additionalProperties": False,
}

type Answerer = Callable[[str], dict[str, Any]]
# the answer text and its cited chunks, in citation order -> one verdict per sentence, or None
type Judge = Callable[[str, Sequence[Chunk]], list[dict[str, Any]] | None]


def evaluate(
    questions: Sequence[dict[str, Any]],
    chunks: Mapping[str, Chunk],
    answer_question: Answerer,
    judge: Judge,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Answer, check and judge every question; return the summary and one result each.

    As in retrieval evaluation, a question whose gold is in none of the chunks is skipped.
    """
    numbers = _section_numbers(chunks)
    results = []
    for question in questions:
        gold = question["gold"]
        result: dict[str, Any] = {
            "id": question["id"],
            "type": question["type"],
            "question": question["question"],
        }
        for check in CHECKS:
            result[check] = None
        relevant = []
        for chunk in chunks.values():
            for entry in gold:
                if matches(chunk, entry):
                    relevant.append(chunk)
                    break
        if gold and not relevant:
            result["status"] = "gold_not_in_chunks"
            results.append(result)
            continue
        result["status"] = "scored"
        if not gold:
            result["status"] = "refuse"

        reply = answer_question(question["question"])
        result.update(reply)
        if result["status"] == "refuse":
            result["refused_correctly"] = reply["refused"]
        else:
            result["answered"] = not reply["refused"]
        if not reply["refused"]:
            result["missing_sections"] = missing_sections(reply["answer"], numbers)
            if _SECTION.search(reply["answer"]):
                result["sections_exist"] = not result["missing_sections"]
            if result["status"] == "scored":
                result["cites_gold"] = False
                for chunk in relevant:
                    if chunk.chunk_id in reply["citations"]:
                        result["cites_gold"] = True
            cited = []
            for chunk_id in reply["citations"]:
                cited.append(chunks[chunk_id])
            result["verdicts"] = judge(reply["answer"], cited)
            result["faithfulness"] = _faithfulness(result["verdicts"])
        results.append(result)
    return summarize(results), results


def _section_numbers(chunks: Mapping[str, Chunk]) -> list[str]:
    """Every section number the chunks hold, the finest one of each chunk included."""
    numbers = set()
    for chunk in chunks.values():
        if chunk.section is not None:
            numbers.add(chunk.section)
            numbers.add(finest_number(chunk))
    return sorted(numbers)


def missing_sections(text: str, numbers: Sequence[str]) -> list[str]:
    """The section numbers ``text`` writes that are not in ``numbers``, in order.

    A number is there when it or a section under it is; the Planning Code keeps subsections
    in the text, so ``134(c)(1)`` is there when ``134`` is.
    """
    missing = []
    for match in _SECTION.finditer(text):
        number = match[1]
        while number.count(")") > number.count("("):
            number = number[:-1]  # "(Section 134)"
        if not _has_section(number, numbers):
            parent = number.split("(")[0]
            if parent == number or not _has_section(parent, numbers):
                missing.append(number)
    return missing


def _has_section(number: str, numbers: Sequence[str]) -> bool:
    for known in numbers:
        if is_under(known, number):
            return True
    return False


def _faithfulness(verdicts: list[dict[str, Any]] | None) -> float | None:
    """The share of sentences the judge found supported; ``None`` when there was no verdict."""
    if not verdicts:
        return None
    supported = 0
    for verdict in verdicts:
        if verdict["supported"]:
            supported += 1
    return supported / len(verdicts)


def summarize(results: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per type and overall: the number of questions, then the mean of each check and score."""
    names = ["all"]
    for result in results:
        if result["type"] not in names:
            names.append(result["type"])
    summary = {}
    for name in names:
        group = []
        for result in results:
            if name in ("all", result["type"]):
                group.append(result)
        row: dict[str, Any] = {"questions": len(group)}
        for key in (*CHECKS, "faithfulness"):
            values = []
            for result in group:
                if result.get(key) is not None:
                    values.append(float(result[key]))
            row[key] = None
            if values:
                row[key] = sum(values) / len(values)
        summary[name] = row
    return summary


def judge_with_claude(text: str, sources: Sequence[Chunk]) -> list[dict[str, Any]] | None:
    """Have Claude judge each sentence of ``text``; ``None`` if it stops without a verdict."""
    parts = []
    for n, chunk in enumerate(sources, start=1):
        parts.append(f"[{n}] {index_text(chunk)}")
    content = f"Answer:\n{text}\n\nSources:\n\n" + "\n\n".join(parts)
    response = _client().messages.create(
        model=JUDGE_MODEL,
        max_tokens=16000,
        system=_JUDGE_INSTRUCTIONS,
        messages=[{"role": "user", "content": content}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": _VERDICTS}},
    )
    if response.stop_reason != "end_turn":  # "refusal" or "max_tokens"
        return None
    for block in response.content:
        if block.type == "text":
            return json.loads(block.text)["sentences"]
    return None


def _client() -> Any:
    """A Claude client: Vertex AI in ``JUDGE_GCP_PROJECT``, else the Claude API."""
    import anthropic

    settings = load_settings()
    if settings.judge_gcp_project is not None:
        return anthropic.AnthropicVertex(project_id=settings.judge_gcp_project, region="global")
    return anthropic.Anthropic()  # ANTHROPIC_API_KEY


def write_sheet(results: Sequence[dict[str, Any]], chunks: Mapping[str, Chunk], path: Path) -> int:
    """Write ``SHEET_SIZE`` judged answers, one row per sentence, for people to score.

    The answers are drawn with a fixed seed, so the sheet is the same each time; each scorer
    gets ``SHEET_SIZE / SCORERS`` of them. The judge's verdicts are left out. Returns the rows.
    """
    judged = []
    for result in results:
        if result.get("verdicts"):
            judged.append(result)
    picked = random.Random(0).sample(judged, min(SHEET_SIZE, len(judged)))
    rows = 0
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_SHEET_COLUMNS)
        for index, result in enumerate(picked):
            scorer = index * SCORERS // len(picked) + 1  # 1, 2 or 3, in equal blocks
            for n, verdict in enumerate(result["verdicts"], start=1):
                sources = []
                for number in verdict["sources"]:
                    if 1 <= number <= len(result["citations"]):
                        chunk = chunks[result["citations"][number - 1]]
                        sources.append(f"[{number}] {index_text(chunk)}")
                cited = "\n\n".join(sources)
                writer.writerow(
                    (result["id"], n, scorer, result["question"], verdict["sentence"], cited, "")
                )
                rows += 1
    return rows


def agreement(results: Sequence[dict[str, Any]], sheet: Path) -> tuple[int, int]:
    """Count the scored sentences of ``sheet`` and how many of them the judge scored alike.

    A person writes ``yes`` or ``no`` under ``supported``; rows left blank are skipped.
    """
    verdicts = {}
    for result in results:
        for n, verdict in enumerate(result.get("verdicts") or [], start=1):
            verdicts[(result["id"], n)] = verdict["supported"]
    same = 0
    scored = 0
    with sheet.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            person = row["supported"].strip().lower()
            if person not in ("yes", "no"):
                continue
            scored += 1
            if verdicts[(row["id"], int(row["sentence"]))] == (person == "yes"):
                same += 1
    return same, scored


def _print_summary(summary: dict[str, dict[str, Any]]) -> None:
    """Print one row per type: the question count, then the means with 3 decimals."""
    columns = ("questions", *CHECKS, "faithfulness")
    print(f"{'type':<16}" + "".join(f"{column:>{len(column) + 2}}" for column in columns))
    for name, row in summary.items():
        line = f"{name:<16}"
        for column in columns:
            value = row[column]
            if value is None:
                value = "-"
            elif column != "questions":
                value = f"{value:.3f}"
            line += f"{value:>{len(column) + 2}}"
        print(line)


def main(argv: list[str] | None = None) -> None:
    """Run one of the three commands in the module docstring."""
    parser = argparse.ArgumentParser(prog="python -m sfcode.eval.answer")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    run.add_argument("--questions", type=Path, required=True)
    run.add_argument("--limit", type=int)
    sheet = commands.add_parser("sheet")
    sheet.add_argument("--results", type=Path, required=True)
    check = commands.add_parser("agreement")
    check.add_argument("--results", type=Path, required=True)
    check.add_argument("--sheet", type=Path, required=True)
    args = parser.parse_args(argv)

    settings = load_settings()
    build_dir = settings.chunks_dir.parent  # ./build/chunks -> ./build
    chunks = load_chunks(settings.chunks_dir)
    if args.command == "run":
        questions = load_questions(args.questions)[: args.limit]  # [:None] keeps them all
        retriever = _make_retriever(args.retriever, chunks, build_dir)
        answer_question = partial(answer, retriever=retriever, chunks=chunks)
        summary, results = evaluate(questions, chunks, answer_question, judge_with_claude)
        _print_summary(summary)
        out_file = build_dir / "eval" / f"answers_{args.retriever}_{args.questions.stem}.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"Wrote {len(results)} results to {out_file}")
        return

    results = json.loads(args.results.read_text(encoding="utf-8"))
    if args.command == "sheet":
        sheet_file = args.results.with_name(f"sheet_{args.results.stem}.csv")
        rows = write_sheet(results, chunks, sheet_file)
        guide_file = sheet_file.with_suffix(".txt")
        guide_file.write_text(_JUDGE_INSTRUCTIONS + "\n", encoding="utf-8")
        print(f"Wrote {rows} sentences to {sheet_file}; the scoring guide is {guide_file}")
        return
    same, total = agreement(results, args.sheet)
    print(f"The judge agrees with people on {same} of {total} sentences ({same / total:.1%})")


if __name__ == "__main__":
    main()
