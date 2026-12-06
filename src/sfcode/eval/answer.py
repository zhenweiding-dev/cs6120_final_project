"""Answer evaluation: answer the questions, check the answers, have Claude judge them.

Usage::

    uv run --env-file .env python -m sfcode.eval.answer run --questions FILE [--limit 10]
    uv run --env-file .env python -m sfcode.eval.answer verdicts --results FILE
    uv run --env-file .env python -m sfcode.eval.answer sheet --results FILE
    uv run --env-file .env python -m sfcode.eval.answer agreement --results FILE --sheet FILE

Checks, ``None`` where one does not apply:

- ``sections_exist``: every section number the answer writes is in the chunks.
- ``cites_gold``: an answered question cites its gold.
- ``refused_correctly``: a ``refuse`` question is refused.
- ``answered``: a question whose gold is in the chunks is not refused.

Scores: ``gold_coverage``, the share of gold entries cited; ``faithfulness``, the share of
sentences the judge finds in their cited sources.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError

from sfcode.config import load_settings
from sfcode.eval.retrieval import (
    RETRIEVERS,
    _make_retriever,
    finest_number,
    is_under,
    load_questions,
    matches,
)
from sfcode.generation.answer import answer
from sfcode.retrieval.base import index_text
from sfcode.schema import Chunk, load_chunks

CHECKS = ("sections_exist", "cites_gold", "refused_correctly", "answered")
SCORES = ("gold_coverage", "faithfulness")
TIMES = ("seconds_median", "seconds_max")
TASKS_PER_AGENT = 5
SHEET_SIZE = 30  # answers people score, 10 each
SCORERS = 3
_SHEET_COLUMNS = (
    "scorer",
    "question_id",
    "question",
    "sentence_no",
    "answer_sentence",
    "sources",
    "supported_yes_no",
)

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

_SHEET_GUIDE = """Score only the rows whose scorer is your number. Each row is one sentence of an \
answer:

- question_id, question: the question that was asked; judge by the sources only, as the judge does.
- sentence_no: which sentence of the answer this is.
- answer_sentence: the sentence to score.
- sources: the sources the sentence cites, as the model saw them.
- supported_yes_no: write yes if its sources state everything it says, no otherwise.

The rules the judge follows:

"""

_TASK = """{instructions}

Use only this file; do not open other files or search. Write the verdict to {verdict} as JSON \
of this form, one entry per sentence:
{{"sentences": [{{"sentence": "...", "sources": [1], "supported": true}}]}}

Answer:
{answer}

Sources:

{sources}
"""

_PROMPT = """Judge the answers in {folder}. Each .txt file there is one task that says what to \
do and where to write the verdict. Give the tasks to sub-agents, {size} tasks each, and send \
each sub-agent only the paths of its task files. Do not change the task files. When all are \
done, list the tasks that have no verdict file."""

type Answerer = Callable[[str], dict[str, Any]]


def evaluate(
    questions: Sequence[dict[str, Any]], chunks: Mapping[str, Chunk], answer_question: Answerer
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Answer and check every question; return the summary and one result each.

    A question whose gold is in none of the chunks is skipped; one whose model call times out,
    cannot connect or gets an error status is marked as an error. Neither is checked.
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
        for key in (*CHECKS, *SCORES):
            result[key] = None
        present = []  # the gold entries some chunk matches
        for entry in gold:
            for chunk in chunks.values():
                if matches(chunk, entry):
                    present.append(entry)
                    break
        if gold and not present:
            result["status"] = "gold_not_in_chunks"
            results.append(result)
            continue
        result["status"] = "scored"
        if not gold:
            result["status"] = "refuse"

        start = perf_counter()
        try:
            reply = answer_question(question["question"])
        except APITimeoutError:  # a subclass of APIConnectionError, so caught first
            result["error"] = "timeout"
        except APIConnectionError:
            result["error"] = "connection"
        except APIStatusError as error:  # 400 when the prompt is longer than the model takes
            result["error"] = f"status {error.status_code}"
        if "error" in result:
            result["status"] = "error"
            results.append(result)
            continue
        result.update(reply)
        result["seconds"] = round(perf_counter() - start, 2)
        if result["status"] == "refuse":
            result["refused_correctly"] = reply["refused"]
        else:
            result["answered"] = not reply["refused"]
        if reply["refused"]:
            results.append(result)
            continue
        result["missing_sections"] = missing_sections(reply["answer"], numbers)
        if _SECTION.search(reply["answer"]):
            result["sections_exist"] = not result["missing_sections"]
        if present:
            covered = 0
            for entry in present:
                for chunk_id in reply["citations"]:
                    if matches(chunks[chunk_id], entry):
                        covered += 1
                        break
            result["cites_gold"] = covered > 0
            result["gold_coverage"] = covered / len(present)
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


def summarize(results: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per type and overall: the question and error counts, each mean, and the times."""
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
        row: dict[str, Any] = {"questions": len(group), "errors": 0}
        for result in group:
            if result["status"] == "error":
                row["errors"] += 1
        for key in (*CHECKS, *SCORES):
            values = []
            for result in group:
                if result[key] is not None:
                    values.append(float(result[key]))
            row[key] = None
            if values:
                row[key] = sum(values) / len(values)
        times = []
        for result in group:
            if result.get("seconds") is not None:  # none if skipped, failed or from older runs
                times.append(result["seconds"])
        row["seconds_median"] = None
        row["seconds_max"] = None
        if times:
            row["seconds_median"] = statistics.median(times)
            row["seconds_max"] = max(times)
        summary[name] = row
    return summary


def write_tasks(
    results: Sequence[dict[str, Any]], chunks: Mapping[str, Chunk], folder: Path
) -> int:
    """Write one judge task per answer into ``folder``, removing earlier tasks and verdicts."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in (*folder.glob("*.txt"), *folder.glob("*.json")):
        old.unlink()
    tasks = 0
    for result in results:
        if result.get("refused") is not False:
            continue
        sources = []
        for n, chunk_id in enumerate(result["citations"], start=1):
            sources.append(f"[{n}] {index_text(chunks[chunk_id])}")
        task = _TASK.format(
            instructions=_JUDGE_INSTRUCTIONS,
            verdict=(folder / f"{result['id']}.json").resolve(),
            answer=result["answer"],
            sources="\n\n".join(sources),
        )
        (folder / f"{result['id']}.txt").write_text(task, encoding="utf-8")
        tasks += 1
    return tasks


def read_verdicts(results: Sequence[dict[str, Any]], folder: Path) -> list[str]:
    """Read the verdict of each task in ``folder`` and score it; return the ids without one."""
    missing = []
    for result in results:
        if result.get("refused") is not False:
            continue
        result["verdicts"] = _verdicts(folder / f"{result['id']}.json")
        result["faithfulness"] = None
        if result["verdicts"] is None:
            missing.append(result["id"])
            continue
        supported = 0
        for verdict in result["verdicts"]:
            if verdict["supported"]:
                supported += 1
        result["faithfulness"] = supported / len(result["verdicts"])
    return missing


def _verdicts(path: Path) -> list[dict[str, Any]] | None:
    """The verdicts in ``path``; ``None`` if the file is missing or not in the asked form."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("sentences"), list):
        return None
    if not data["sentences"]:
        return None
    for verdict in data["sentences"]:
        if not isinstance(verdict, dict) or not isinstance(verdict.get("sentence"), str):
            return None
        if not isinstance(verdict.get("supported"), bool):
            return None
        if not isinstance(verdict.get("sources"), list):
            return None
        for number in verdict["sources"]:
            if type(number) is not int:
                return None
    return data["sentences"]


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
                    (scorer, result["id"], result["question"], n, verdict["sentence"], cited, "")
                )
                rows += 1
    return rows


def agreement(results: Sequence[dict[str, Any]], sheet: Path) -> tuple[int, int]:
    """Count the scored sentences of ``sheet`` and how many of them the judge scored alike.

    A person writes ``yes`` or ``no`` under ``supported_yes_no``; rows left blank are skipped.
    """
    verdicts = {}
    for result in results:
        for n, verdict in enumerate(result.get("verdicts") or [], start=1):
            verdicts[(result["id"], n)] = verdict["supported"]
    same = 0
    scored = 0
    with sheet.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            person = row["supported_yes_no"].strip().lower()
            if person not in ("yes", "no"):
                continue
            scored += 1
            if verdicts[(row["question_id"], int(row["sentence_no"]))] == (person == "yes"):
                same += 1
    return same, scored


def _print_summary(summary: dict[str, dict[str, Any]]) -> None:
    """Print one row per type: the counts, then the means and times with 3 decimals."""
    columns = ("questions", "errors", *CHECKS, *SCORES, *TIMES)
    header = f"{'type':<16}"
    for column in columns:
        header += f"{column:>{len(column) + 2}}"
    print(header)
    for name, row in summary.items():
        line = f"{name:<16}"
        for column in columns:
            value = row[column]
            if value is None:
                value = "-"
            elif column not in ("questions", "errors"):
                value = f"{value:.3f}"
            line += f"{value:>{len(column) + 2}}"
        print(line)


def _judge_folder(results_file: Path) -> Path:
    """The judge task folder beside a results file: its name with ``judge_`` for ``answers_``."""
    return results_file.with_name("judge_" + results_file.stem.removeprefix("answers_"))


def main(argv: list[str] | None = None) -> None:
    """Run one of the four commands in the module docstring."""
    parser = argparse.ArgumentParser(prog="python -m sfcode.eval.answer")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--retriever", choices=RETRIEVERS, default="bm25")
    run.add_argument("--questions", type=Path, required=True)
    run.add_argument("--limit", type=int)
    judged = commands.add_parser("verdicts")
    judged.add_argument("--results", type=Path, required=True)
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
        if questions:
            retriever.search(questions[0]["question"], 1)  # loads the models before the timing
        summary, results = evaluate(questions, chunks, answer_question)
        _print_summary(summary)
        skipped = 0
        for result in results:
            if result["status"] == "gold_not_in_chunks":
                skipped += 1
        failed = summary["all"]["errors"]
        if failed and failed + skipped == len(results):  # keeps an earlier file of the same name
            raise SystemExit("Every answer failed, so nothing was written. Is the model running?")
        name = f"answers_{args.retriever}"
        if settings.llm_model:
            name += "_" + settings.llm_model.split("/")[-1]  # google/gemma-4 -> gemma-4
        out_file = build_dir / "eval" / f"{name}_{args.questions.stem}.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(results, indent=1), encoding="utf-8")
        folder = _judge_folder(out_file)
        tasks = write_tasks(results, chunks, folder)
        print(f"Wrote {len(results)} results to {out_file} and {tasks} judge tasks to {folder}")
        print("Paste this into Claude Code, then run verdicts:\n")
        print(_PROMPT.format(folder=folder.resolve(), size=TASKS_PER_AGENT))
        return

    results = json.loads(args.results.read_text(encoding="utf-8"))
    if args.command == "verdicts":
        missing = read_verdicts(results, _judge_folder(args.results))
        _print_summary(summarize(results))
        args.results.write_text(json.dumps(results, indent=1), encoding="utf-8")
        if missing:
            print(f"No valid verdict for {len(missing)} tasks: {', '.join(missing)}")
        return
    if args.command == "sheet":
        sheet_file = args.results.with_name(f"sheet_{args.results.stem}.csv")
        rows = write_sheet(results, chunks, sheet_file)
        guide_file = sheet_file.with_suffix(".txt")
        guide_file.write_text(_SHEET_GUIDE + _JUDGE_INSTRUCTIONS + "\n", encoding="utf-8")
        print(f"Wrote {rows} sentences to {sheet_file}; the scoring guide is {guide_file}")
        return
    same, total = agreement(results, args.sheet)
    print(f"The judge agrees with people on {same} of {total} sentences ({same / total:.1%})")


if __name__ == "__main__":
    main()
