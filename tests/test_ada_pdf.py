"""Tests for the ADA Standards parser on the real PDF; skipped when the data is not here."""

import pytest

from sfcode.config import load_settings
from sfcode.ingest.parsers import ada_pdf
from sfcode.manifest import load_manifest

SOURCE = "in_use/G12_ada_standards/2010-design-standards.pdf"


@pytest.fixture(scope="module")
def chunks_by_id():
    pytest.importorskip("tokenizers")
    data_dir = load_settings().data_dir
    path = data_dir / SOURCE
    if not path.is_file():
        pytest.skip(f"{SOURCE} not found in {data_dir}")
    for row in load_manifest(data_dir):
        if row.source_path == SOURCE:
            chunks = {}
            for chunk in ada_pdf.parse(row, path):
                chunks[chunk.chunk_id] = chunk
            return chunks
    pytest.fail(f"{SOURCE} is not in the manifest")


def test_section_matches_the_spec_sample(chunks_by_id):
    chunk = chunks_by_id["G12.1:404.2.3:0"]
    assert chunk.section_title == "Clear Width"
    assert chunk.heading_path == ("Chapter 4: Accessible Routes", "404 Doors, Doorways, and Gates")
    assert (chunk.citation.pdf_page, chunk.tokens, chunk.labels) == (123, 214, ())


def test_regulation_is_split_by_subsection(chunks_by_id):
    chunk = chunks_by_id["G12.1:35.151(b):0"]
    assert chunk.section_title == "Alterations"
    assert chunk.heading_path == ("28 CFR Part 35", "§ 35.151 New construction and alterations")


def test_only_advisories_have_the_label(chunks_by_id):
    advisories = 0
    for chunk in chunks_by_id.values():
        is_advisory = chunk.section.startswith("Advisory ")
        assert (chunk.labels == ("advisory_nonbinding",)) == is_advisory, chunk.chunk_id
        if is_advisory:
            advisories += 1
    assert 200 <= advisories <= 230  # chunk_spec: about 218 Advisory paragraphs


def test_continued_advisory_joins_the_first_part(chunks_by_id):
    # Advisory 202.4 goes on to the next page under "(Continued)": still one note
    assert "G12.1:Advisory 202.4:0" in chunks_by_id
    for chunk_id, chunk in chunks_by_id.items():
        assert "(Continued)" not in chunk.section_title
        assert not chunk_id.startswith("G12.1:Advisory 202.4@")


def test_a_second_advisory_under_one_number_gets_its_page(chunks_by_id):
    assert "G12.1:Advisory 206.2.1:0" in chunks_by_id
    assert "G12.1:Advisory 206.2.1@p60:0" in chunks_by_id
    repeats = set()
    for chunk_id in chunks_by_id:
        if chunk_id.startswith("G12.1:Advisory ") and "@" in chunk_id:
            repeats.add(chunk_id.split(":")[1])
    assert len(repeats) == 11  # the 11 repeats the module docstring lists
