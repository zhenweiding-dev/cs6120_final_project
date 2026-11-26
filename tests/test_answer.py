"""Tests for answer generation, with a fake retriever and a fake model."""

from sfcode.generation import answer as answer_module
from sfcode.generation.answer import REFUSAL, answer
from sfcode.retrieval.base import Hit
from sfcode.schema import Chunk, Citation

CITATION = Citation(url="https://example.org/sample.pdf#page=1", pdf_page=1, printed_page=None)


def make_chunk(chunk_id, section, title, text):
    return Chunk(
        chunk_id=chunk_id,
        group="G04",
        file_id="G04.1",
        source_path="in_use/G04_sample/sample.pdf",
        doc_title="Sample Code",
        jurisdiction="CA",
        doc_type="code",
        version="2025",
        section=section,
        section_title=title,
        heading_path=("Chapter 1 Sample",),
        text=text,
        citation=CITATION,
        labels=(),
        tokens=len(text.split()),
    )


DOORS = make_chunk("G04.1:101.1:0", "101.1", "Doors", "Doors shall be 32 inches wide.")
RAMPS = make_chunk("G04.1:101.2:0", "101.2", "Ramps", "Ramps shall slope 1:12.")
RAILS = make_chunk("G04.1:101.3:0", "101.3", "Rails", "Rails shall be 34 inches high.")
CHUNKS = {DOORS.chunk_id: DOORS, RAMPS.chunk_id: RAMPS, RAILS.chunk_id: RAILS}


class FixedRetriever:
    """Returns the same chunks, in the same order, for every question."""

    def __init__(self, chunk_ids):
        self.chunk_ids = chunk_ids

    def search(self, query, k, groups=None):
        hits = []
        for chunk_id in self.chunk_ids[:k]:
            hits.append(Hit(chunk_id, 1.0))
        return hits


def model_replying(reply, seen):
    """A fake model that keeps the messages it gets and always gives ``reply``."""

    def complete(messages):
        seen.extend(messages)
        return reply

    return complete


def test_cited_sources_are_renumbered_in_the_order_first_cited(monkeypatch):
    seen = []
    reply = "Ramps slope 1:12 [2]. Doors are 32 inches [3, 1]. Nothing else [7]."
    monkeypatch.setattr(answer_module, "_complete", model_replying(reply, seen))
    retriever = FixedRetriever(["G04.1:101.3:0", "G04.1:101.2:0", "G04.1:101.1:0"])

    result = answer("How wide are doors?", retriever, CHUNKS)

    assert result == {
        "answer": "Ramps slope 1:12 [1]. Doors are 32 inches [2][3]. Nothing else .",
        "citations": ["G04.1:101.2:0", "G04.1:101.1:0", "G04.1:101.3:0"],
        "refused": False,
    }
    # each source starts with its title line, version and chunk_id
    first_line = "[2] Sample Code > Chapter 1 Sample > 101.2 Ramps (2025; G04.1:101.2:0)"
    assert first_line in seen[1]["content"]


def test_no_answer_from_the_model_is_a_refusal(monkeypatch):
    monkeypatch.setattr(answer_module, "_complete", model_replying("NO_ANSWER", []))
    result = answer("What does the fire code say?", FixedRetriever(["G04.1:101.1:0"]), CHUNKS)
    assert result == {"answer": REFUSAL, "citations": [], "refused": True}


def test_an_answer_without_citations_is_a_refusal(monkeypatch):
    monkeypatch.setattr(answer_module, "_complete", model_replying("Doors are wide.", []))
    result = answer("How wide are doors?", FixedRetriever(["G04.1:101.1:0"]), CHUNKS)
    assert result["refused"] is True


def test_no_retrieved_chunks_refuses_without_the_model(monkeypatch):
    def no_model(messages):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(answer_module, "_complete", no_model)
    result = answer("How wide are doors?", FixedRetriever([]), CHUNKS)
    assert result == {"answer": REFUSAL, "citations": [], "refused": True}
