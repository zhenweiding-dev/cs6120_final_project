"""Tests for the API: a few hand-made chunks, and the real chunks when they are built."""

import json

import pytest
from fastapi.testclient import TestClient

from sfcode.api.app import create_app
from sfcode.config import load_settings
from sfcode.schema import Chunk, Citation


def make_chunk(chunk_id, text):
    return Chunk(
        chunk_id=chunk_id,
        group="G13",
        file_id="G13.3",
        source_path="in_use/G13_sample/sample.md",
        doc_title="Information Sheet S-01: Sample Sheet",
        jurisdiction="SF",
        doc_type="interpretation",
        version="2026",
        section=None,
        section_title=None,
        heading_path=("Scope",),
        text=text,
        citation=Citation(url="https://example.org/s-01.pdf#page=1", pdf_page=1, printed_page="1"),
        labels=(),
        tokens=len(text.split()),
    )


CHUNKS = {
    chunk.chunk_id: chunk
    for chunk in [
        make_chunk("G13.3:S-01:0", "Washers may be replaced in the same place."),
        make_chunk("G13.3:S-01:1", "Signs need a separate permit."),
        make_chunk("G13.3:S-01:2", "Ramps shall have handrails."),
        make_chunk("G13.3:S-01:3", "Doors shall open easily."),
    ]
}


def test_reply_has_the_three_fields_and_the_cited_chunks_in_order():
    data = TestClient(create_app(CHUNKS)).post("/ask", json={"question": "washers"}).json()
    assert data["refused"] is False
    assert data["citations"] == ["G13.3:S-01:0"]
    assert "[1]" in data["answer"]
    assert [source["chunk_id"] for source in data["sources"]] == data["citations"]


def test_question_with_no_matching_word_is_refused():
    data = TestClient(create_app(CHUNKS)).post("/ask", json={"question": "zzz"}).json()
    # answer text is left out: answer generation explains a refusal in a sentence
    assert (data["refused"], data["citations"], data["sources"]) == (True, [], [])


def test_feedback_is_appended_to_the_file(tmp_path):
    client = TestClient(create_app(CHUNKS, feedback_file=tmp_path / "feedback.jsonl"))
    report = {"question": "q", "answer": "a [1]", "citations": ["G13.3:S-01:0"], "refused": False}
    assert client.post("/feedback", json=report | {"comment": "Wrong sheet."}).status_code == 200
    assert client.post("/feedback", json=report | {"comment": ""}).status_code == 422
    lines = (tmp_path / "feedback.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["comment"] == "Wrong sheet."


def test_real_chunks():
    chunks_dir = load_settings().chunks_dir
    if not chunks_dir.is_dir():
        pytest.skip(f"no chunks at {chunks_dir}")
    data = TestClient(create_app()).post("/ask", json={"question": "permit"}).json()
    assert 1 <= len(data["citations"]) <= 5  # a model cites only the chunks it uses
    assert [source["chunk_id"] for source in data["sources"]] == data["citations"]
