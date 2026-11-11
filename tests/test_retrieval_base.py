from dataclasses import replace

from sfcode.retrieval.base import index_text
from sfcode.schema import Chunk, Citation

# shaped like the full sample in chunk_spec section 2, with made-up text
SAMPLE = Chunk(
    chunk_id="G09.7:101.10:0",
    group="G09",
    file_id="G09.7",
    source_path="in_use/G09_green_building/sample.html",
    doc_title="Sample Green Building Code",
    jurisdiction="SF",
    doc_type="amendment",
    version="2025",
    section="101.10",
    section_title="Sample title",
    heading_path=("Chapter 1 Sample", "Section 101 Sample"),
    text="First sample line.\nSecond sample line.",
    citation=Citation(url="https://example.org/1", pdf_page=None, printed_page=None),
    labels=(),
    tokens=8,
)


def test_index_text_puts_titles_on_the_first_line():
    lines = index_text(SAMPLE).split("\n")
    assert lines[0] == (
        "Sample Green Building Code > Chapter 1 Sample > Section 101 Sample > 101.10 Sample title"
    )
    assert "\n".join(lines[1:]) == SAMPLE.text


def test_index_text_without_section_or_headings():
    chunk = replace(SAMPLE, section=None, section_title=None, heading_path=())
    assert (
        index_text(chunk) == "Sample Green Building Code\nFirst sample line.\nSecond sample line."
    )
