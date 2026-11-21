"""Tests for the energy code parser on the real PDFs; skipped when the data is not here."""

import pytest

from sfcode.config import load_settings
from sfcode.ingest.parsers import energy_code_pdf
from sfcode.ingest.validate import validate
from sfcode.manifest import load_manifest


@pytest.fixture(scope="module")
def volumes():
    """Parse both volumes once (about 3 minutes): {"F": main volume chunks, "AP": appendices}."""
    pytest.importorskip("tokenizers")
    data_dir = load_settings().data_dir
    if not (data_dir / "manifest.csv").is_file():
        pytest.skip(f"manifest.csv not found in {data_dir}")
    chunks = {}
    for row in load_manifest(data_dir):
        if row.format == "energy_code_pdf" and row.status == "in_use":
            volume = row.source_path.split("-")[-1].removesuffix(".pdf")  # "...-010-F.pdf" -> "F"
            chunks[volume] = list(energy_code_pdf.parse(row, data_dir / row.source_path))
    return chunks


def _starting(chunks, text):
    """Return the first chunk whose text starts with ``text``."""
    for chunk in chunks:
        if chunk.text.startswith(text):
            return chunk
    pytest.fail(f"no chunk starts with {text!r}")


def test_item_split_over_two_chunks_keeps_its_numbers(volumes):
    first = _starting(volumes["F"], "4. Demand control ventilation devices.")
    rest = _starting(volumes["F"], "G. The CO_2 sensor(s) reading")
    assert first.section == rest.section == "120.1(d)"
    assert first.heading_path[-1] == "120.1(d)4 Demand control ventilation devices"
    assert rest.heading_path[-2:] == ("120.1(d)4 Demand control ventilation devices", "120.1(d)4G")
    assert (first.citation.pdf_page, first.citation.printed_page) == (224, "208")


def test_split_table_repeats_its_caption_and_header_row(volumes):
    pieces = []
    for chunk in volumes["F"]:
        if chunk.text.startswith("TABLE 150.1-A "):
            pieces.append(chunk)
    assert len(pieces) >= 2
    first_rows = pieces[0].text.split("\n")
    second_rows = pieces[1].text.split("\n")
    assert first_rows[1] == second_rows[1]  # the header row with the 16 climate zones
    assert first_rows[1].endswith("| CZ 16")
    assert first_rows[2] != second_rows[2]  # but different rows after it


def test_lead_in_stays_with_the_terms_listed_under_it(volumes):
    chunk = _starting(volumes["F"], "Museum Areas include the following:")
    assert chunk.heading_path[-2:] == (
        "NONRESIDENTIAL FUNCTION AREAS",
        "Museum Areas include the following",
    )
    assert "\nExhibit/Display is " in chunk.text
    assert "\nRestoration Room is " in chunk.text


def test_both_volumes_pass_validation_without_page_headers(volumes):
    assert set(volumes) == {"F", "AP"}
    for chunks in volumes.values():
        assert validate(chunks) == []
        for chunk in chunks:
            assert "2025 Joint Appendices" not in chunk.text, chunk.chunk_id
    table = _starting(volumes["AP"], "Table 3-4 – Source Energy Statistical Data")
    assert table.section == "JA3.2"
    assert table.citation.printed_page is None  # appendix pages are numbered per appendix
