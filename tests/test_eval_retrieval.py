"""Tests for retrieval evaluation, on a few hand-made chunks and a fake retriever."""

from sfcode.eval.retrieval import evaluate, finest_number, is_under, load_questions, matches
from sfcode.retrieval.base import Hit
from sfcode.schema import Chunk, Citation

CITATION = Citation(url="https://example.org/sample.pdf#page=1", pdf_page=1, printed_page=None)


def make_chunk(chunk_id, section, text="", heading_path=(), file_id="G04.3"):
    """Build a minimal chunk; only the fields the matching rule reads differ between chunks."""
    return Chunk(
        chunk_id=chunk_id,
        group=file_id.split(".")[0],
        file_id=file_id,
        source_path="in_use/sample/sample.pdf",
        doc_title="Sample Code",
        jurisdiction="CA",
        doc_type="code",
        version="2025",
        section=section,
        section_title=None if section is None else "Title",
        heading_path=heading_path,
        text=text,
        citation=CITATION,
        labels=(),
        tokens=len(text.split()),
    )


class FakeRetriever:
    """Return the same hits for every query, so the expected ranks are known."""

    def __init__(self, chunk_ids):
        """Keep the chunk ids to return, best first."""
        self.chunk_ids = chunk_ids

    def search(self, query, k, groups=None):
        """Ignore the query and return the first ``k`` fixed hits."""
        return [Hit(chunk_id, 1.0) for chunk_id in self.chunk_ids[:k]]


def test_is_under_follows_the_numbering():
    assert is_under("1011.5.2", "1011.5") and is_under("1011.5", "1011.5")
    assert not is_under("1011.50", "1011.5")  # not a plain string prefix
    assert is_under("140.3(a)", "140.3") and is_under("11B-404.2", "11B-404")
    assert is_under("150.0(k)1", "150.0(k)") and is_under("150.0(k)2F", "150.0(k)2")


def test_finest_number_takes_energy_code_items_but_not_parent_headings():
    energy = make_chunk("e", "150.0(k)", heading_path=("150.0(k)2F Dimming controls",))
    ada = make_chunk("a", "405.2", heading_path=("Chapter 4: Accessible Routes", "405 Ramps"))
    assert finest_number(energy) == "150.0(k)2F"
    assert finest_number(ada) == "405.2"


def test_quote_matches_across_non_breaking_spaces():
    chunk = make_chunk("p", "136", "(14)\xa0\xa0\xa0Steps of any type not more than three feet")
    assert matches(chunk, {"file_id": "G04.3", "section": "136", "quote": "(14) Steps of any"})
    assert not matches(chunk, {"file_id": "G04.3", "section": "135", "quote": "(14) Steps"})
    assert not matches(chunk, {"file_id": "G01.1", "quote": "(14) Steps of any"})


def question(qid, qtype, gold):
    """Build a question line with only the fields evaluate reads."""
    return {"id": qid, "type": qtype, "question": "?", "gold": gold}


def test_evaluate_scores_ranks_and_sets_statuses():
    chunks = {n: make_chunk(n, n) for n in ("1011.5.1", "1011.5.2", "1011.50")}
    questions = [
        question("q1", "lookup", [{"file_id": "G04.3", "section": "1011.5"}]),
        question("q2", "refuse", []),
        question("q3", "lookup", [{"file_id": "G01.1", "section": "1"}]),  # file not loaded
    ]
    summary, results = evaluate(FakeRetriever(["1011.50", "1011.5.2"]), questions, chunks)
    assert results[0]["relevant"] == [False, True] and results[0]["rank"] == 2
    assert results[0]["coverage"] == 0.5  # 1 of the 2 chunks under 1011.5
    assert [r["status"] for r in results] == ["scored", "refuse", "gold_not_in_chunks"]
    assert summary["all"]["recall@1"] == 0.0 and summary["all"]["recall@5"] == 1.0
    assert summary["all"]["mrr@10"] == 0.5 and summary["lookup"]["gold_not_in_chunks"] == 1


def test_load_questions_reads_a_file_or_every_jsonl_in_a_folder(tmp_path):
    (tmp_path / "b.jsonl").write_text('{"id": "b1"}\n\n{"id": "b2"}\n', encoding="utf-8")
    (tmp_path / "a.jsonl").write_text('{"id": "a1"}\n', encoding="utf-8")
    (tmp_path / "Icon").write_text("not json", encoding="utf-8")  # like the iCloud folder icon
    assert [q["id"] for q in load_questions(tmp_path / "b.jsonl")] == ["b1", "b2"]
    assert [q["id"] for q in load_questions(tmp_path)] == ["a1", "b1", "b2"]  # file name order
