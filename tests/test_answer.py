"""Tests for answer generation, with a fake retriever and a fake model."""

from dataclasses import replace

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
STEPS = make_chunk("G04.1:101.4:0", "101.4", "Steps", "Steps rise 1.3/8inches under § 996.1a.")
CHUNKS = {
    DOORS.chunk_id: DOORS,
    RAMPS.chunk_id: RAMPS,
    RAILS.chunk_id: RAILS,
    STEPS.chunk_id: STEPS,
}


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
        "answer": "Ramps slope 1:12 [1]. Doors are 32 inches [2][3].",
        "citations": ["G04.1:101.2:0", "G04.1:101.1:0", "G04.1:101.3:0"],
        "refused": False,
        "notes": [],
    }
    # each source starts with its title line, version and chunk_id
    first_line = "[2] Sample Code > Chapter 1 Sample > 101.2 Ramps (2025; G04.1:101.2:0)"
    assert first_line in seen[1]["content"]


def test_no_answer_from_the_model_is_a_refusal(monkeypatch):
    monkeypatch.setattr(answer_module, "_complete", model_replying("NO_ANSWER", []))
    result = answer("What does the fire code say?", FixedRetriever(["G04.1:101.1:0"]), CHUNKS)
    assert result == {"answer": REFUSAL, "citations": [], "refused": True, "notes": []}


def test_sentences_without_a_source_or_with_values_not_in_it_are_removed(monkeypatch):
    reply = (
        "Here is what the code says:\n"
        "- Doors are 32 inches wide [1]. Most designers add 2 inches.\n"
        "- A 36 inch door is wide enough [1].\n"
        "- Rails are 38 inches high [2].\n"
        "\n"
        "Rails are 34 inches high [2].\n"
        "- Steps rise 1.3/8 inches [3].\n"  # glued to its unit in the source
        "- Section 996.1 sets this [3]."  # the source has 996.1a
    )
    monkeypatch.setattr(answer_module, "_complete", model_replying(reply, []))
    retriever = FixedRetriever(["G04.1:101.1:0", "G04.1:101.3:0", "G04.1:101.4:0"])

    result = answer("Is a 36 inch door wide enough?", retriever, CHUNKS)

    kept = (
        "- Doors are 32 inches wide [1].\n- A 36 inch door is wide enough [1].\n\n"
        "Rails are 34 inches high [2].\n- Steps rise 1.3/8 inches [3]."
    )
    assert result["answer"] == kept


def test_an_answer_with_no_supported_sentence_is_a_refusal(monkeypatch):
    reply = "Doors are 40 inches wide [1]."
    monkeypatch.setattr(answer_module, "_complete", model_replying(reply, []))
    result = answer("How wide are doors?", FixedRetriever(["G04.1:101.1:0"]), CHUNKS)
    assert result["refused"] is True


def test_cited_chunks_with_a_label_or_group_get_their_fixed_note(monkeypatch):
    advisory = replace(DOORS, chunk_id="G12.1:A1:0", group="G12", labels=("advisory_nonbinding",))
    amendment = replace(RAMPS, chunk_id="G04.7:101.2:0", labels=("not_accepted_by_state",))
    residential = replace(RAILS, chunk_id="G05.2:101.3:0", group="G05")
    chunks = {}
    for chunk in (advisory, amendment, residential):
        chunks[chunk.chunk_id] = chunk
    reply = "Rails are 34 inches [3]. Doors are 32 inches [1]. Ramps slope 1:12 [2]."
    monkeypatch.setattr(answer_module, "_complete", model_replying(reply, []))
    retriever = FixedRetriever(["G12.1:A1:0", "G04.7:101.2:0", "G05.2:101.3:0"])

    notes = answer("How wide are doors?", retriever, chunks)["notes"]

    assert len(notes) == 4
    assert notes[0].startswith("[2]: Advisory text from the U.S. Department of Justice.")
    assert notes[1].startswith("[3]: A San Francisco amendment that")
    assert notes[2].startswith("[2]: For accessibility, compare")
    assert notes[3].startswith("[1]: The California Residential Code.")


def test_no_retrieved_chunks_refuses_without_the_model(monkeypatch):
    def no_model(messages):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(answer_module, "_complete", no_model)
    result = answer("How wide are doors?", FixedRetriever([]), CHUNKS)
    assert result == {"answer": REFUSAL, "citations": [], "refused": True, "notes": []}


def sources_seen(question, retrieved, chunks, monkeypatch):
    """The chunk ids the model is given for ``question``, in the order it sees them."""
    seen = []
    monkeypatch.setattr(answer_module, "_complete", model_replying("NO_ANSWER", seen))
    answer(question, FixedRetriever(retrieved), chunks)
    ids = []
    for line in seen[1]["content"].split("\n"):
        if line.startswith("["):
            ids.append(line.rsplit("; ", 1)[1].rstrip(")"))  # "[1] ... (2025; G04.1:9:0)"
    return ids


def test_a_named_table_is_given_with_its_part_closest_to_the_question(monkeypatch):
    rule = make_chunk("G04.1:9:0", "9", "Limits", "Limits are set in Table 9.")
    rh1 = make_chunk("G04.1:9:1", "9", "Limits", "TABLE 9 LIMITS\nZone | Limit\nRH-1 | 1.8")
    rh2 = make_chunk("G04.1:9:2", "9", "Limits", "TABLE 9 LIMITS\nZone | Limit\nRH-2 | 2.5")
    other_file = replace(rh2, chunk_id="G04.2:9:1", source_path="in_use/G04_sample/other.pdf")
    chunks = {}
    for chunk in (other_file, rule, rh1, rh2):  # other_file first: it would win a tie
        chunks[chunk.chunk_id] = chunk

    seen = sources_seen("What is the limit in RH-2?", ["G04.1:9:0"], chunks, monkeypatch)

    assert seen == ["G04.1:9:0", "G04.1:9:2"]


def test_an_exception_and_the_rule_before_it_are_given_together(monkeypatch):
    rule = make_chunk("G04.1:7:0", "7", "Pipes", "Pipes shall be insulated.")
    exception = make_chunk("G04.1:7:1", "7", "Pipes", "Exception: Factory-installed pipes.")
    chunks = {rule.chunk_id: rule, exception.chunk_id: exception}

    from_rule = sources_seen("Insulate pipes?", ["G04.1:7:0"], chunks, monkeypatch)
    from_exception = sources_seen("Insulate pipes?", ["G04.1:7:1"], chunks, monkeypatch)

    assert from_rule == ["G04.1:7:0", "G04.1:7:1"]
    assert from_exception == ["G04.1:7:1", "G04.1:7:0"]


def test_at_most_three_chunks_are_added(monkeypatch):
    rule = make_chunk("G04.1:8:0", "8", "Limits", "See Table 1, Table 2, Table 3 and Table 4.")
    chunks = {rule.chunk_id: rule}
    for n in range(1, 5):
        table = make_chunk(f"G04.1:T{n}:0", f"T{n}", "Table", f"TABLE {n}\nA | B")
        chunks[table.chunk_id] = table

    seen = sources_seen("Which limits?", ["G04.1:8:0"], chunks, monkeypatch)

    assert seen == ["G04.1:8:0", "G04.1:T1:0", "G04.1:T2:0", "G04.1:T3:0"]
