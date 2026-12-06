"""Tests for the baseline comparison, with a fake model and section lists written here."""

import json

from sfcode.eval.baselines import answer_closed, cited_rows, read_lists, tally, write_tasks
from sfcode.schema import Chunk, Citation

CITATION = Citation(url="https://example.org/sample.pdf#page=1", pdf_page=1, printed_page=None)


def make_chunk(chunk_id, section, text):
    return Chunk(
        chunk_id=chunk_id,
        group="G04",
        file_id="G04.3",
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


DEAD_END = make_chunk("G04.3:1020.5:0", "1020.5", "Dead ends shall not exceed 20 feet.")
CORRIDOR = make_chunk("G04.3:1020.2:0", "1020.2", "Corridors shall be 44 inches wide.")
CHUNKS = {DEAD_END.chunk_id: DEAD_END, CORRIDOR.chunk_id: CORRIDOR}
QUESTIONS = [
    {
        "id": "S01",
        "question": "How long can a dead end be?",
        "gold": [{"file_id": "G04.3", "section": "1020.5"}],
    },
]


def row(side, code, section):
    return {"side": side, "question_id": "S01", "text": section, "code": code, "section": section}


def test_each_cited_section_is_gold_real_made_up_or_from_another_code():
    rows = [
        row("system", "G04.3", "1020.5"),
        row("system", "G04.3", "§1020.5"),  # the same section again, counted once
        row("chatgpt", "G04.3", "1020.5(2)"),  # a list item inside the gold section
        row("chatgpt", "G04.3", "1020"),  # a parent of the gold section: real, not gold
        row("chatgpt", "G04.3", "1020.2"),
        row("closed_book", "G04.3", "1020.9"),  # no such section in the collected code
        row("closed_book", "G04.3", "1020.5.9"),  # under the gold section, but no chunk has it
        row("closed_book", "other", "R311.7"),
    ]

    counts, sorted_rows = tally(rows, QUESTIONS, CHUNKS)

    assert (counts["system"]["sections"], counts["system"]["gold"]) == (1, 1)
    assert (counts["chatgpt"]["gold"], counts["chatgpt"]["real"]) == (1, 2)
    assert (counts["closed_book"]["not_found"], counts["closed_book"]["other_code"]) == (2, 1)
    assert counts["closed_book"]["answers_citing_gold"] == 0
    assert sorted_rows[-2]["section"] == "1020.5.9" and sorted_rows[-2]["kind"] == "not_found"


def test_the_model_alone_gets_only_the_question():
    seen = []

    def model(messages):
        seen.append(messages)
        return "Section 1020.5 limits dead ends to 20 feet."

    answers = answer_closed(QUESTIONS, model)

    assert answers == {"S01": "Section 1020.5 limits dead ends to 20 feet."}
    assert seen[0][1] == {"role": "user", "content": "How long can a dead end be?"}


def test_tasks_list_the_codes_and_only_valid_section_lists_are_read(tmp_path):
    answers = {"system": {"S01": "Section 1020.5 [1]."}, "chatgpt": {"S01": "See 1020.5."}}

    assert write_tasks(answers, CHUNKS, tmp_path) == 2
    task = (tmp_path / "system_S01.txt").read_text(encoding="utf-8")
    assert "G04.3: Sample Code" in task
    assert str((tmp_path / "system_S01.json").resolve()) in task

    listed = {"sections": [{"text": "Section 1020.5", "code": "G04.3", "section": "1020.5"}]}
    (tmp_path / "system_S01.json").write_text(json.dumps(listed), encoding="utf-8")
    wrong = {"sections": [{"text": "See 1020.5", "code": "G04.3"}]}  # no section
    (tmp_path / "chatgpt_S01.json").write_text(json.dumps(wrong), encoding="utf-8")
    rows, missing = read_lists(answers, tmp_path)

    assert rows == [
        {
            "side": "system",
            "question_id": "S01",
            "text": "Section 1020.5",
            "code": "G04.3",
            "section": "1020.5",
        }
    ]
    assert missing == ["chatgpt_S01"]


def test_the_sources_the_system_cites_by_number_become_sections():
    rows = cited_rows({"S01": ["G04.3:1020.2:0", "G04.3:1020.5:0"]}, CHUNKS)

    assert rows[1] == {
        "side": "system",
        "question_id": "S01",
        "text": "[2] Sample Code 1020.5",
        "code": "G04.3",
        "section": "1020.5",
    }
