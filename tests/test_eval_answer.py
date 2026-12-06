"""Tests for answer evaluation, with a fake answering system and verdict files written here."""

import csv
import json

import httpx2
import pytest
from openai import APIConnectionError, APITimeoutError, BadRequestError

from sfcode.eval import answer as eval_answer
from sfcode.eval.answer import agreement, evaluate, read_verdicts, write_sheet, write_tasks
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
        "gold": [
            {"file_id": "G04.3", "section": "1020.5"},
            {"file_id": "G04.3", "section": "134"},
            {"file_id": "G13.3", "quote": "Storage sheds"},  # in no chunk
        ],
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

VERDICTS = [
    {
        "sentence": "Section 1020.5 limits dead ends to 20 feet [1].",
        "sources": [1],
        "supported": True,
    },
    {"sentence": "Section 1020.9 adds more [1].", "sources": [1], "supported": False},
]


MODEL_URL = "http://model/v1"


def fake_answer(question):
    for entry in QUESTIONS:
        if entry["question"] == question:
            return REPLIES[entry["id"]]
    raise AssertionError(f"{question!r} must not be answered")


def judged_results(folder):
    """Evaluate QUESTIONS and read back the verdict a sub-agent would write for Q1."""
    _, results = evaluate(QUESTIONS, CHUNKS, fake_answer)
    write_tasks(results, CHUNKS, folder)
    (folder / "Q1.json").write_text(json.dumps({"sentences": VERDICTS}), encoding="utf-8")
    read_verdicts(results, folder)
    return results


def test_the_four_checks_and_gold_coverage_score_each_answer():
    summary, results = evaluate(QUESTIONS, CHUNKS, fake_answer)

    q1, q2, q3, q4 = results
    assert q1["missing_sections"] == ["1020.9"]
    assert (q1["sections_exist"], q1["cites_gold"], q1["answered"]) == (False, True, True)
    assert q1["gold_coverage"] == 0.5  # 1020.5 of 1020.5 and 134; the shed quote is in no chunk
    assert (q2["answered"], q2["cites_gold"]) == (False, None)  # refused, so nothing to cite
    assert q3["refused_correctly"] is True
    assert q4["status"] == "gold_not_in_chunks"  # not answered: fake_answer would raise
    assert summary["all"]["answered"] == 0.5
    assert summary["refuse"]["refused_correctly"] == 1.0


def test_the_summary_gives_the_median_and_longest_answer_time(monkeypatch):
    clock = [0.0]
    took = {QUESTIONS[0]["question"]: 2.0, QUESTIONS[1]["question"]: 4.0}
    took[QUESTIONS[2]["question"]] = 9.0

    def now():
        return clock[0]

    def slow_answer(question):
        clock[0] += took[question]
        return fake_answer(question)

    monkeypatch.setattr(eval_answer, "perf_counter", now)
    summary, results = evaluate(QUESTIONS, CHUNKS, slow_answer)

    assert results[0]["seconds"] == 2.0
    assert (summary["all"]["seconds_median"], summary["all"]["seconds_max"]) == (4.0, 9.0)
    assert summary["lookup"]["seconds_median"] == 3.0  # Q1 and Q2; Q4 is skipped, not answered


def test_a_question_the_model_fails_on_is_counted_as_an_error_and_the_rest_are_scored():
    def failing_model(question):
        request = httpx2.Request("POST", MODEL_URL)
        if question == QUESTIONS[0]["question"]:  # a prompt longer than the model takes
            response = httpx2.Response(400, request=request)
            raise BadRequestError("too long", response=response, body=None)
        if question == QUESTIONS[1]["question"]:
            raise APITimeoutError(request=request)
        return fake_answer(question)

    summary, results = evaluate(QUESTIONS, CHUNKS, failing_model)

    assert (results[0]["status"], results[0]["error"]) == ("error", "status 400")
    assert (results[1]["status"], results[1]["error"]) == ("error", "timeout")
    assert results[1]["answered"] is None  # left out of the checks
    assert results[2]["refused_correctly"] is True  # Q3 still runs after them
    assert summary["all"]["errors"] == 2


def run_command(tmp_path, monkeypatch, model):
    """Run ``run`` on QUESTIONS with ``model`` answering; results go to tmp_path / "eval"."""
    questions = tmp_path / "sample.jsonl"
    lines = []
    for question in QUESTIONS:
        lines.append(json.dumps(question))
    questions.write_text("\n".join(lines), encoding="utf-8")

    def load_test_chunks(path):
        return CHUNKS

    def answer_with(question, retriever, chunks):
        return model(question)

    monkeypatch.setenv("CHUNKS_DIR", str(tmp_path / "chunks"))
    monkeypatch.setenv("LLM_MODEL", "google/gemma-4-12B-it")
    monkeypatch.setattr(eval_answer, "load_chunks", load_test_chunks)
    monkeypatch.setattr(eval_answer, "answer", answer_with)
    eval_answer.main(["run", "--questions", str(questions)])


def test_run_names_the_results_file_after_the_model(tmp_path, monkeypatch):
    run_command(tmp_path, monkeypatch, fake_answer)

    results = tmp_path / "eval" / "answers_bm25_gemma-4-12B-it_sample.json"
    assert len(json.loads(results.read_text(encoding="utf-8"))) == 4
    assert (tmp_path / "eval" / "judge_bm25_gemma-4-12B-it_sample" / "Q1.txt").exists()


def test_run_keeps_the_earlier_results_when_the_model_is_down(tmp_path, monkeypatch):
    def model_down(question):
        raise APIConnectionError(request=httpx2.Request("POST", MODEL_URL))

    earlier = tmp_path / "eval" / "answers_bm25_gemma-4-12B-it_sample.json"
    earlier.parent.mkdir()
    earlier.write_text("[]", encoding="utf-8")

    with pytest.raises(SystemExit):
        run_command(tmp_path, monkeypatch, model_down)

    assert earlier.read_text(encoding="utf-8") == "[]"


def test_a_subsection_kept_in_the_text_counts_as_existing():
    def answer_rear_yard(question):
        text = "Under Sec. 134(c)(1) it is 30 percent [1]."
        return {"answer": text, "citations": ["G04.3:134:0"], "refused": False}

    _, results = evaluate(QUESTIONS[1:2], CHUNKS, answer_rear_yard)

    assert results[0]["sections_exist"] is True


def test_judge_tasks_are_written_and_only_valid_verdicts_are_scored(tmp_path):
    _, results = evaluate(QUESTIONS, CHUNKS, fake_answer)

    assert write_tasks(results, CHUNKS, tmp_path) == 1  # Q1; the others are refused or skipped
    task = (tmp_path / "Q1.txt").read_text(encoding="utf-8")
    assert str((tmp_path / "Q1.json").resolve()) in task
    assert "[1] Sample Code > 1020.5 Title\nDead ends" in task

    verdict = tmp_path / "Q1.json"
    verdict.write_text(json.dumps({"sentences": VERDICTS}), encoding="utf-8")
    assert read_verdicts(results, tmp_path) == []
    assert results[0]["faithfulness"] == 0.5

    wrong = {"sentences": [{"sentence": "x", "sources": [1], "supported": "yes"}]}  # not a bool
    verdict.write_text(json.dumps(wrong), encoding="utf-8")
    assert read_verdicts(results, tmp_path) == ["Q1"]
    assert results[0]["faithfulness"] is None


def test_the_sheet_hides_the_verdicts_and_agreement_compares_them(tmp_path):
    results = judged_results(tmp_path)
    sheet = tmp_path / "sheet.csv"

    assert write_sheet(results, CHUNKS, sheet) == 2
    with sheet.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert (rows[0]["scorer"], rows[0]["question_id"], rows[0]["sentence_no"]) == ("1", "Q1", "1")
    assert rows[0]["supported_yes_no"] == ""
    assert rows[0]["sources"].startswith("[1] Sample Code > 1020.5 Title\nDead ends")

    rows[0]["supported_yes_no"] = "yes"
    rows[1]["supported_yes_no"] = "yes"
    with sheet.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert agreement(results, sheet) == (1, 2)
