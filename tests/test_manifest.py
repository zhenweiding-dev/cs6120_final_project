import csv
from pathlib import Path

import pytest

from sfcode.config import load_settings
from sfcode.ingest.parsers import PARSERS
from sfcode.manifest import load_manifest, load_not_accepted, select_rows

MANIFEST_HEADER = [
    "source_path",
    "group",
    "file_id",
    "status",
    "batch",
    "format",
    "jurisdiction",
    "doc_type",
    "doc_title",
    "version",
    "citation.url_template",
    "md5",  # not used by the code; must be ignored
]
MANIFEST_ROWS = [
    [
        "in_use/G01_planning_code/sample_code.html",
        "G01",
        "G01.1",
        "in_use",
        "1",
        "amlegal_html",
        "SF",
        "code",
        "Sample Planning Code",
        "through Ord. 1-26",
        "https://example.org/code/{rid}",
        "0a1b",
    ],
    [
        "in_use/G05_residential/sample_residential.pdf",
        "G05",
        "G05.1",
        "in_use",
        "later",
        "state_code_pdf",
        "CA",
        "code",
        "Sample Residential Code",
        "2025",
        "https://example.org/residential.pdf#page={pdf_page}",
        "2c3d",
    ],
    [
        "_sources/G04_building/sample_original.pdf",
        "G04",
        "G04.9",
        "source",
        "",
        "short_pdf",
        "SF",
        "legislation",
        "Sample Draft Ordinance",
        "2024",
        "",
        "4e5f",
    ],
    [
        "in_use/G12_ada_standards/sample_standards.pdf",
        "G12",
        "G12.1",
        "in_use",
        "1",
        "ada_pdf",
        "US",
        "code",
        "Sample Standards, with a comma",
        "2010",
        "https://example.org/standards.pdf#page={pdf_page}",
        "6a7b",
    ],
]

NOT_ACCEPTED_HEADER = [
    "target_file_id",
    "section",
    "match_text",
    "what_was_not_accepted",
    "legal_basis",
    "letter_file_id",
    "letter_date",
]
NOT_ACCEPTED_ROWS = [
    [
        "G04.7",
        "",
        "SAMPLE APPENDIX XA|SAMPLE APPENDIX XB",
        "Appendices not adopted",
        "Sample Statute 1",
        "G04.5",
        "2026-06-01",
    ],
    ["G09.7", "101.10", "", "Section revised", "Sample Statute 2", "G09.5", "2026-06-01"],
]


def write_csv(path: Path, header: list[str], rows: list[list[str]], encoding="utf-8") -> Path:
    with path.open("w", encoding=encoding, newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.fixture
def data_dir(tmp_path):
    write_csv(tmp_path / "manifest.csv", MANIFEST_HEADER, MANIFEST_ROWS)
    write_csv(tmp_path / "not_accepted_by_state.csv", NOT_ACCEPTED_HEADER, NOT_ACCEPTED_ROWS)
    return tmp_path


def test_load_manifest_keeps_file_order_and_maps_columns(data_dir):
    rows = load_manifest(data_dir)
    assert [row.file_id for row in rows] == ["G01.1", "G05.1", "G04.9", "G12.1"]
    first = rows[0]
    assert first.source_path == "in_use/G01_planning_code/sample_code.html"
    assert first.batch == "1"
    assert first.format == "amlegal_html"
    assert first.citation_url_template == "https://example.org/code/{rid}"
    assert rows[3].doc_title == "Sample Standards, with a comma"


def test_load_manifest_accepts_byte_order_mark(tmp_path):
    write_csv(tmp_path / "manifest.csv", MANIFEST_HEADER, MANIFEST_ROWS, encoding="utf-8-sig")
    assert load_manifest(tmp_path)[0].source_path == "in_use/G01_planning_code/sample_code.html"


def test_load_manifest_names_missing_columns(tmp_path):
    keep = [i for i, name in enumerate(MANIFEST_HEADER) if name not in {"format", "version"}]
    write_csv(
        tmp_path / "manifest.csv",
        [MANIFEST_HEADER[i] for i in keep],
        [[row[i] for i in keep] for row in MANIFEST_ROWS],
    )
    with pytest.raises(ValueError, match="missing column.*format, version"):
        load_manifest(tmp_path)


def test_select_rows_default_is_in_use_batch_1(data_dir):
    rows = load_manifest(data_dir)
    assert [row.file_id for row in select_rows(rows)] == ["G01.1", "G12.1"]


def test_select_rows_other_batch_and_all_batches(data_dir):
    rows = load_manifest(data_dir)
    assert [row.file_id for row in select_rows(rows, batch="later")] == ["G05.1"]
    # batch=None ignores the batch but still drops source rows.
    assert [row.file_id for row in select_rows(iter(rows), batch=None)] == [
        "G01.1",
        "G05.1",
        "G12.1",
    ]


def test_load_not_accepted_section_and_match_text(data_dir):
    by_section_title, by_section = load_not_accepted(data_dir)
    assert by_section_title.section is None
    assert by_section_title.match_text == ("SAMPLE APPENDIX XA", "SAMPLE APPENDIX XB")
    assert by_section.section == "101.10"
    # An empty cell must give (), not (""): "" would match every chunk.
    assert by_section.match_text == ()
    assert by_section.letter_file_id == "G09.5"
    assert by_section.letter_date == "2026-06-01"


def test_load_not_accepted_drops_empty_pieces(tmp_path):
    row = ["G04.7", "", "SAMPLE A||SAMPLE B|", "x", "y", "G04.5", "2026-06-01"]
    write_csv(tmp_path / "not_accepted_by_state.csv", NOT_ACCEPTED_HEADER, [row])
    assert load_not_accepted(tmp_path)[0].match_text == ("SAMPLE A", "SAMPLE B")


def real_data_dir() -> Path:
    data_dir = load_settings().data_dir
    if not (data_dir / "manifest.csv").is_file():
        pytest.skip(f"manifest.csv not found in {data_dir}")
    return data_dir


def test_real_manifest_batch_1():
    data_dir = real_data_dir()
    rows = select_rows(load_manifest(data_dir))
    assert rows
    for row in rows:
        assert row.status == "in_use"
        assert row.batch == "1"
        assert row.format in PARSERS, row.source_path  # every file has a parser
        assert (data_dir / row.source_path).is_file(), row.source_path  # and is really there


def test_real_not_accepted():
    items = load_not_accepted(real_data_dir())
    assert items
    # Every row must be able to match something.
    assert all(item.section or item.match_text for item in items)
