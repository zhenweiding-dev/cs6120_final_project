"""Tests for the information sheet parser on the real Markdown files; skipped without data."""

import pytest

from sfcode.config import load_settings
from sfcode.ingest.parsers import dbi_info_sheet_md
from sfcode.manifest import load_manifest

FAQ = "Concrete_Screening_Safety_Program_Frequently_Asked_Questions_-_June_2026.md"


@pytest.fixture(scope="module")
def chunks_by_file():
    """Parse all information sheets once: {file name: chunks}."""
    pytest.importorskip("tokenizers")
    data_dir = load_settings().data_dir
    if not (data_dir / "manifest.csv").is_file():
        pytest.skip(f"manifest.csv not found in {data_dir}")
    chunks = {}
    for row in load_manifest(data_dir):
        if row.format == "dbi_info_sheet_md" and row.status == "in_use":
            name = row.source_path.split("/")[-1]
            chunks[name] = list(dbi_info_sheet_md.parse(row, data_dir / row.source_path))
    return chunks


def test_numbered_sheet_keeps_its_reference_in_the_header_only(chunks_by_file):
    header, first, second = chunks_by_file["IS_M-06.md"][:3]
    assert header.chunk_id == "G13.3:M-06:0"
    assert header.heading_path == ()
    assert header.text.startswith("SUBJECT: Mechanical, Electrical and Plumbing\n")
    assert "\nREFERENCE:\nCalifornia Energy Code (CEC), Current Edition\n" in header.text
    # a section names only its own heading, not the sheet's REFERENCE list
    assert first.heading_path == ("1. Required Title-24 CEC and SFGBC Inspections:",)
    assert second.citation.url.endswith("#page=2")
    assert (second.citation.pdf_page, second.citation.printed_page) == (2, "2")


def test_faq_question_is_the_heading_and_the_title_is_left_out(chunks_by_file):
    chunks = chunks_by_file[FAQ]
    first = chunks[0]
    # no header fields, so the first chunk is the first question
    question = "1. What is the goal of the Concrete Building Screening Program?"
    assert first.heading_path == (question,)
    assert first.doc_title == "FAQ: Concrete Building Screening Program"  # from the manifest
    for chunk in chunks:
        assert "# " not in chunk.text


def test_long_section_is_split_with_the_same_heading(chunks_by_file):
    section = "2. Required Title 24 CEC and SFGBC Compliance Documentation:"
    parts = []
    for chunk in chunks_by_file["IS_M-06.md"]:
        if chunk.heading_path == (section,):
            parts.append(chunk)
    assert len(parts) >= 2
    for chunk in parts:
        assert chunk.tokens <= 1024


def test_lines_cut_at_a_page_break_are_joined(chunks_by_file):
    def text(name):
        return "\n".join(chunk.text for chunk in chunks_by_file[name])

    # page 3 starts in lower case
    assert "historically significant or character-defining will" in text("IS_G-07.md")
    # page 6 starts with a capital, but page 5 ends with the lower-case word "an"
    assert "However, an Accessory Dwelling Unit added" in text("IS_G-23.md")
    # a table row cut in its first cell; the code section cell is kept
    assert "not less than 120 square feet" in text("IS_G-17.md")
    assert "a minimum floor area. | 1208.3 | |" in text("IS_G-17.md")


def test_all_sheets_have_clean_chunks_and_unique_ids(chunks_by_file):
    assert len(chunks_by_file) == 79
    ids = set()
    for chunks in chunks_by_file.values():
        for chunk in chunks:
            assert "<!--" not in chunk.text and "## " not in chunk.text, chunk.chunk_id
            assert 0 < chunk.tokens <= 1024, chunk.chunk_id
            ids.add(chunk.chunk_id)
    assert len(ids) == sum(len(chunks) for chunks in chunks_by_file.values())
