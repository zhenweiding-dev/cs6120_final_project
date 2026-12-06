"""Baseline comparison: the code sections that ChatGPT, the model alone and the system cite.

Usage::

    uv run --env-file .env python -m sfcode.eval.baselines closed  # the model answers alone
    uv run --env-file .env python -m sfcode.eval.baselines tasks --system FILE
    uv run --env-file .env python -m sfcode.eval.baselines sheet  # gather the lists to check
    uv run --env-file .env python -m sfcode.eval.baselines score  # sort and count the sections

``FILE`` is the system's results on the studio questions; ``tasks`` writes one task per answer
for Claude Code to list the sections it cites. Each section is one kind:

- ``gold``: a gold section of the question, or a section under one.
- ``real``: in a collected code, but not gold.
- ``not_found``: the code is collected but has no such section, so the section is made up.
- ``other_code``: from a code that is not collected.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from sfcode.config import load_settings
from sfcode.eval.retrieval import finest_number, is_under, load_questions
from sfcode.schema import Chunk, load_chunks

SIDES = ("chatgpt", "closed_book", "system")
KINDS = ("gold", "real", "not_found", "other_code")
TASKS_PER_AGENT = 5
_SHEET_COLUMNS = ("side", "question_id", "text", "code", "section")
_LIST_ITEMS = re.compile(r"(\([^()]*\))+$")  # the "(c)(2)(G)" at the end of "136(c)(2)(G)"

_CLOSED_INSTRUCTIONS = """You answer questions about San Francisco and California building \
regulations. For every requirement you state, name the code and the section number it comes \
from."""

_TASK = """List every code section the answer below cites. Write the list to {out} as JSON of \
this form, one entry per section:
{{"sections": [{{"text": "CBC Section 1208.2", "code": "G04.3", "section": "1208.2"}}]}}

- text: the words of the answer that name the section.
- code: the id of its code in the list below, or "other" for a code that is not in the list.
- section: the section number alone, without "Section" or "§", such as 136(c)(2)(G) or 11B-404.2.
- Leave out a chapter, article or table named without a section number. List a range such as \
1208.1-1208.3 as its first and last sections.
- Write {{"sections": []}} if the answer cites no section.

Use only this file; do not open other files or search.

Codes:
{codes}

Answer:
{answer}
"""

_PROMPT = """List the cited sections in {folder}. Each .txt file there is one task that says \
what to do and where to write the list. Give the tasks to sub-agents, {size} tasks each, and \
send each sub-agent only the paths of its task files. Do not change the task files. When all \
are done, list the tasks that have no list file."""

type Complete = Callable[[list[dict[str, str]]], str]


def studio_questions(data_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The studio questions that have a complete ChatGPT answer, and those answers by id."""
    chatgpt = {}
    for row in load_questions(data_dir / "eval" / "studio_chatgpt_answers.jsonl"):
        if row["complete"] is True:
            chatgpt[row["id"]] = row["answer"]
    questions = []
    for question in load_questions(data_dir / "eval" / "studio_questions.jsonl"):
        if question["id"] in chatgpt:
            questions.append(question)
    return questions, chatgpt


def answer_closed(questions: Sequence[dict[str, Any]], complete: Complete) -> dict[str, str]:
    """Have the model answer each question from what it knows, with no sources."""
    answers = {}
    for question in questions:
        messages = [
            {"role": "system", "content": _CLOSED_INSTRUCTIONS},
            {"role": "user", "content": question["question"]},
        ]
        answers[question["id"]] = complete(messages)
    return answers


def write_tasks(
    answers: Mapping[str, Mapping[str, str]], chunks: Mapping[str, Chunk], folder: Path
) -> int:
    """Write one task per answer, ``answers[side][question id]``, into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    codes = []
    for file_id, title in sorted(_codes(chunks).items()):
        codes.append(f"{file_id}: {title}")
    tasks = 0
    for side, by_id in answers.items():
        for question_id, answer in by_id.items():
            name = f"{side}_{question_id}"
            task = _TASK.format(
                out=(folder / f"{name}.json").resolve(),
                codes="\n".join(codes),
                answer=answer,
            )
            (folder / f"{name}.txt").write_text(task, encoding="utf-8")
            tasks += 1
    return tasks


def read_lists(
    answers: Mapping[str, Mapping[str, str]], folder: Path
) -> tuple[list[dict[str, str]], list[str]]:
    """Read the section list of each task: one row per section, and the tasks without a list."""
    rows = []
    missing = []
    for side, by_id in answers.items():
        for question_id in by_id:
            name = f"{side}_{question_id}"
            sections = _sections(folder / f"{name}.json")
            if sections is None:
                missing.append(name)
                continue
            for entry in sections:
                row = {"side": side, "question_id": question_id}
                for key in ("text", "code", "section"):
                    row[key] = entry[key]
                rows.append(row)
    return rows, missing


def cited_rows(
    citations: Mapping[str, Sequence[str]], chunks: Mapping[str, Chunk]
) -> list[dict[str, str]]:
    """One row per source the system cites with ``[n]``: its code and finest section number."""
    rows = []
    for question_id, chunk_ids in citations.items():
        for n, chunk_id in enumerate(chunk_ids, start=1):
            chunk = chunks[chunk_id]
            section = finest_number(chunk)
            if section is None:  # an unnumbered chunk names no section
                continue
            rows.append(
                {
                    "side": "system",
                    "question_id": question_id,
                    "text": f"[{n}] {chunk.doc_title} {section}",
                    "code": chunk.file_id,
                    "section": section,
                }
            )
    return rows


def _sections(path: Path) -> list[dict[str, str]] | None:
    """The sections in ``path``; ``None`` if the file is missing or not in the asked form."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("sections"), list):
        return None
    for entry in data["sections"]:
        if not isinstance(entry, dict):
            return None
        for key in ("text", "code", "section"):
            if not isinstance(entry.get(key), str):
                return None
    return data["sections"]


def tally(
    rows: Sequence[Mapping[str, str]],
    questions: Sequence[dict[str, Any]],
    chunks: Mapping[str, Chunk],
) -> tuple[dict[str, dict[str, int]], list[dict[str, str]]]:
    """Sort each row's section into one of ``KINDS``; return the counts per side and the rows.

    A section an answer cites twice counts once.
    """
    gold = {}
    for question in questions:
        gold[question["id"]] = question["gold"]
    collected = _codes(chunks)
    known = _known_sections(chunks)
    counts = {}
    for side in SIDES:
        counts[side] = {"sections": 0, "answers_citing_gold": 0}
        for kind in KINDS:
            counts[side][kind] = 0
    seen = set()
    citing_gold = set()
    sorted_rows = []
    for row in rows:
        section = row["section"].replace("§", "").strip()
        key = (row["side"], row["question_id"], row["code"], section)
        if key in seen:
            continue
        seen.add(key)
        kind = "other_code"
        if row["code"] in collected:
            kind = sort_section(row["code"], section, gold[row["question_id"]], known)
        counts[row["side"]]["sections"] += 1
        counts[row["side"]][kind] += 1
        if kind == "gold":
            citing_gold.add((row["side"], row["question_id"]))
        sorted_row = dict(row)
        sorted_row["kind"] = kind
        sorted_rows.append(sorted_row)
    for side, _ in citing_gold:
        counts[side]["answers_citing_gold"] += 1
    return counts, sorted_rows


def sort_section(
    code: str, section: str, gold: Sequence[dict[str, str]], known: Mapping[str, Sequence[str]]
) -> str:
    """The kind of ``section`` of collected ``code``: gold, real or not_found."""
    # (c)(2)(G) is a list item inside its section's chunk; 1020.5.9 would be a chunk of its own
    base = _LIST_ITEMS.sub("", section)
    found = False
    for number in known.get(code, ()):
        # a cited 1208 is there when 1208.2 is
        if number == base or is_under(number, base):
            found = True
            break
    if not found:
        return "not_found"
    for entry in gold:
        if entry["file_id"] == code and entry.get("section"):
            if is_under(section, entry["section"]):
                return "gold"
    return "real"


def _codes(chunks: Mapping[str, Chunk]) -> dict[str, str]:
    """The title of each collected file, by file id."""
    titles = {}
    for chunk in chunks.values():
        if chunk.file_id not in titles:
            titles[chunk.file_id] = chunk.doc_title
    return titles


def _known_sections(chunks: Mapping[str, Chunk]) -> dict[str, list[str]]:
    """The section numbers of each file, the finest one of each chunk included."""
    known = {}
    for chunk in chunks.values():
        if chunk.section is None:
            continue
        if chunk.file_id not in known:
            known[chunk.file_id] = set()
        known[chunk.file_id].add(chunk.section)
        known[chunk.file_id].add(finest_number(chunk))
    sorted_known = {}
    for file_id, numbers in known.items():
        sorted_known[file_id] = sorted(numbers)
    return sorted_known


def _print_counts(counts: Mapping[str, Mapping[str, int]], questions: int) -> None:
    """Print one row per side: the section counts and the share of made-up sections."""
    columns = ("sections", *KINDS, "answers_citing_gold")
    header = f"{'side':<14}"
    for column in columns:
        header += f"{column:>{len(column) + 2}}"
    print(header + "  not_found share")
    for side, row in counts.items():
        line = f"{side:<14}"
        for column in columns:
            line += f"{row[column]:>{len(column) + 2}}"
        in_collected = row["gold"] + row["real"] + row["not_found"]
        share = "-"
        if in_collected:
            share = f"{row['not_found'] / in_collected:.3f}"
        print(f"{line}  {share:>15}")
    print(f"{questions} questions")


def main(argv: list[str] | None = None) -> None:
    """Run one of the four commands in the module docstring."""
    parser = argparse.ArgumentParser(prog="python -m sfcode.eval.baselines")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("closed")
    tasks = commands.add_parser("tasks")
    tasks.add_argument("--system", type=Path, required=True)
    commands.add_parser("sheet")
    score = commands.add_parser("score")
    score.add_argument("--sheet", type=Path)
    args = parser.parse_args(argv)

    settings = load_settings()
    folder = settings.chunks_dir.parent / "eval" / "baselines"  # ./build/eval/baselines
    closed_file = folder / "closed_book.json"
    sheet_file = folder / "sections.csv"
    questions, chatgpt = studio_questions(settings.data_dir)
    if args.command == "closed":
        from sfcode.generation.answer import _complete

        folder.mkdir(parents=True, exist_ok=True)
        closed = answer_closed(questions, _complete)
        closed_file.write_text(json.dumps(closed, indent=1), encoding="utf-8")
        print(f"Wrote {len(closed)} answers to {closed_file}")
        return

    chunks = load_chunks(settings.chunks_dir)
    if args.command == "score":
        rows = []
        with (args.sheet or sheet_file).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows.append(row)
        counts, sorted_rows = tally(rows, questions, chunks)
        _print_counts(counts, len(questions))
        print("\nSections not found in their code:")
        for row in sorted_rows:
            if row["kind"] == "not_found":
                print(f"  {row['side']} {row['question_id']} {row['code']} {row['section']}")
        return

    answers: dict[str, dict[str, str]] = {"chatgpt": chatgpt}
    answers["closed_book"] = json.loads(closed_file.read_text(encoding="utf-8"))
    system_file = folder / "system_answers.json"  # the system's answers to these questions
    citations_file = folder / "system_citations.json"  # the chunk ids of its [n] sources
    if args.command == "tasks":
        answers["system"] = {}
        citations = {}
        for result in json.loads(args.system.read_text(encoding="utf-8")):
            if result["id"] in chatgpt:
                answers["system"][result["id"]] = result["answer"]
                citations[result["id"]] = result["citations"]
        system_file.write_text(json.dumps(answers["system"], indent=1), encoding="utf-8")
        citations_file.write_text(json.dumps(citations, indent=1), encoding="utf-8")
        count = write_tasks(answers, chunks, folder / "lists")
        print(f"Wrote {count} tasks to {folder / 'lists'}. Paste this into Claude Code:\n")
        print(_PROMPT.format(folder=(folder / "lists").resolve(), size=TASKS_PER_AGENT))
        return

    answers["system"] = json.loads(system_file.read_text(encoding="utf-8"))
    rows, missing = read_lists(answers, folder / "lists")
    citations = json.loads(citations_file.read_text(encoding="utf-8"))
    rows.extend(cited_rows(citations, chunks))
    with sheet_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} sections to {sheet_file}; check them, then run score")
    if missing:
        print(f"No valid list for {len(missing)} tasks: {', '.join(missing)}")


if __name__ == "__main__":
    main()
