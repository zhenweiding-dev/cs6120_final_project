"""Tests for answer evaluation, with a fake answering system and a fake judge."""

import csv

from sfcode.eval.answer import agreement, evaluate, write_sheet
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
REAR_YARD = make_chunk("G04.3:134:0", "134", "(c) Basic Rear Yard. (1) 30 percent.")
CHUNKS = {DEAD_END.chunk_id: DEAD_END, REAR_YARD.chunk_id: REAR_YARD}

QUESTIONS = [
    {
        "id": "Q1",
        "type": "lookup",
        "question": "How long can a dead end be?",
        "gold": [{"file_id": "G04.3", "section": "1020.5"}],
    },
    {
        "id": "Q2",
        "type": "lookup",
        "question": "How deep is the rear yard?",
        "gold": [{"file_id": "G04.3", "section": "134"}],
    },
    {"id": "Q3", "type": "refuse", "question": "Which contractor should I hire?", "gold": []},
    {
        "id": "Q4",
        "type": "lookup",
        "question": "Is a permit needed for a shed?",
        "gold": [{"file_id": "G13.3", "quote": "Storage sheds"}],
    },
]

REPLIES = {
    "Q1": {
        "answer": "Section 1020.5 limits dead ends to 20 feet [1]. Section 1020.9 adds more [1].",
        "citations": ["G04.3:1020.5:0"],
        "refused": False,
    },
    "Q2": {"answer": "", "citations": [], "refused": True},
    "Q3": {"answer": "", "citations": [], "refused": True},
}


def fake_answer(question):
    for entry in QUESTIONS:
        if entry["question"] == question:
            return REPLIES[entry["id"]]
    raise AssertionError(f"{question!r} must not be answered")


def fake_judge(text, sources):
    assert sources == [DEAD_END]
    first = "Section 1020.5 limits dead ends to 20 feet [1]."
    return [
        {"sentence": first, "sources": [1], "supported": True},
        {"sentence": "Section 1020.9 adds more [1].", "sources": [1], "supported": False},
    ]


def test_the_four_checks_and_the_judge_score_each_answer():
    summary, results = evaluate(QUESTIONS, CHUNKS, fake_answer, fake_judge)

    q1, q2, q3, q4 = results
    assert q1["missing_sections"] == ["1020.9"]
    assert (q1["sections_exist"], q1["cites_gold"], q1["answered"]) == (False, True, True)
    assert q1["faithfulness"] == 0.5
    assert (q2["answered"], q2["cites_gold"]) == (False, None)  # refused, so nothing to cite
    assert q3["refused_correctly"] is True
    assert q4["status"] == "gold_not_in_chunks"  # not answered: fake_answer would raise
    assert summary["all"]["answered"] == 0.5
    assert summary["refuse"]["refused_correctly"] == 1.0


def test_a_subsection_kept_in_the_text_counts_as_existing():
    def answer_rear_yard(question):
        text = "Under Sec. 134(c)(1) it is 30 percent [1]."
        return {"answer": text, "citations": ["G04.3:134:0"], "refused": False}

    def no_verdict(text, sources):
        return None

    _, results = evaluate(QUESTIONS[1:2], CHUNKS, answer_rear_yard, no_verdict)

    assert results[0]["sections_exist"] is True
    assert results[0]["faithfulness"] is None  # the judge gave no verdict


def test_the_sheet_hides_the_verdicts_and_agreement_compares_them(tmp_path):
    _, results = evaluate(QUESTIONS, CHUNKS, fake_answer, fake_judge)
    sheet = tmp_path / "sheet.csv"

    assert write_sheet(results, CHUNKS, sheet) == 2
    with sheet.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["supported"] == ""
    assert rows[0]["sources"].startswith("[1] Sample Code > 1020.5 Title\nDead ends")

    rows[0]["supported"] = "yes"  # the judge said yes
    rows[1]["supported"] = "yes"  # the judge said no
    with sheet.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert agreement(results, sheet) == (1, 2)
