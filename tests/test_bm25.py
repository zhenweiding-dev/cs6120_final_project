"""Tests for BM25 retrieval, on a few hand-made chunks."""

from sfcode.retrieval.bm25 import BM25Retriever
from sfcode.schema import Chunk, Citation

CITATION = Citation(url="https://example.org/sample.pdf#page=1", pdf_page=1, printed_page=None)


def make_chunk(chunk_id, section, title, text, group="G04"):
    return Chunk(
        chunk_id=chunk_id,
        group=group,
        file_id=f"{group}.1",
        source_path=f"in_use/{group}_sample/sample.pdf",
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


CHUNKS = [
    make_chunk("G04.1:11B-404.2.3:0", "11B-404.2.3", "Opening", "Openings shall be wide enough."),
    make_chunk("G04.1:404.1:0", "404.1", "General", "Doors shall comply with 11B-404.2.3."),
    make_chunk("G04.1:502.2:0", "502.2", "Clear Width", "Parking spaces shall be marked."),
    make_chunk("G04.1:502.3:0", "502.3", "Access Aisle", "The aisle shall have a clear width."),
    make_chunk("G09.1:301.1:0", "301.1", "Scope", "Ramps shall be provided.", group="G09"),
    make_chunk("G09.1:301.2:0", "301.2", "Lighting", "Lights shall be provided.", group="G09"),
]


def hit_ids(hits):
    ids = []
    for hit in hits:
        ids.append(hit.chunk_id)
    return ids


def test_a_section_number_is_one_word():
    retriever = BM25Retriever(CHUNKS)
    # the chunk of the section comes before one that only cites it
    assert hit_ids(retriever.search("11B-404.2.3", k=5)) == ["G04.1:11B-404.2.3:0", "G04.1:404.1:0"]
    # "404" is not a part of "11B-404.2.3"
    assert hit_ids(retriever.search("404", k=5)) == []


def test_a_word_in_the_title_counts_more_than_in_the_text():
    retriever = BM25Retriever(CHUNKS)
    assert hit_ids(retriever.search("clear width", k=1)) == ["G04.1:502.2:0"]


def test_groups_limit_the_hits():
    retriever = BM25Retriever(CHUNKS)
    assert len(retriever.search("shall", k=10)) == 6
    assert hit_ids(retriever.search("provided", k=10, groups=["G04"])) == []
    hits = retriever.search("provided", k=10, groups=["G09"])
    assert sorted(hit_ids(hits)) == ["G09.1:301.1:0", "G09.1:301.2:0"]


def test_no_matching_word_gives_no_hits():
    retriever = BM25Retriever(CHUNKS)
    assert retriever.search("elevator", k=5) == []


def test_heading_weight_changes_how_much_the_title_counts():
    # "turnstile" is twice in the text of the first chunk and once in the title of the second
    chunks = [
        *CHUNKS,
        make_chunk("G04.1:801:0", "801", "Escalator", "Turnstile turnstile notes."),
        make_chunk("G04.1:802:0", "802", "Turnstile", "Escalator notes."),
    ]
    once = BM25Retriever(chunks, heading_weight=1)
    heavy = BM25Retriever(chunks, heading_weight=5)
    assert hit_ids(once.search("turnstile", 1)) == ["G04.1:801:0"]
    assert hit_ids(heavy.search("turnstile", 1)) == ["G04.1:802:0"]


def test_heading_weight_below_one_is_refused():
    import pytest

    with pytest.raises(ValueError):
        BM25Retriever(CHUNKS, heading_weight=0)
