import csv
from pathlib import Path

import pytest

from sfcode.ingest import __main__ as ingest
from sfcode.manifest import NotAccepted
from sfcode.schema import Chunk, Citation, load_chunks

LABEL = "not_accepted_by_state"


def make_chunk(**changes):
    """Return a made-up chunk; keyword arguments replace its fields."""
    # **changes collects the keyword arguments into a dict: make_chunk(text="x") -> {"text": "x"}
    fields = {
        "chunk_id": "G04.7:1.1:0",
        "group": "G04",
        "file_id": "G04.7",
        "source_path": "in_use/G04_building/sample.html",
        "doc_title": "Sample Code",
        "jurisdiction": "SF",
        "doc_type": "amendment",
        "version": "2025",
        "section": "1.1",
        "section_title": "Sample section",
        "heading_path": ("Chapter 1 Sample",),
        "text": "Sample text.",
        "citation": Citation(url="https://example.org/1", pdf_page=None, printed_page=None),
        "labels": (),
        "tokens": 3,
    }
    fields.update(changes)
    return Chunk(**fields)  # ** unpacks the dict into keyword arguments


def rule(section=None, match_text=()):
    """Return a made-up row of not_accepted_by_state.csv for file G04.7."""
    return NotAccepted(
        target_file_id="G04.7",
        section=section,
        match_text=match_text,
        what_was_not_accepted="sample change",
        legal_basis="sample basis",
        letter_file_id="G04.4",
        letter_date="2026-06-01",
    )


def test_chunk_file_path_keeps_group_folder_and_file_stem():
    path = ingest.chunk_file_path("in_use/G04_building/gov.ca.bsc.building.1.2025.pdf")
    assert path == Path("G04_building/gov.ca.bsc.building.1.2025.jsonl")


def test_chunk_file_path_drops_subfolders():
    path = ingest.chunk_file_path("in_use/G13_dbi_guidance/administrative_bulletins/AB-001.html")
    assert path == Path("G13_dbi_guidance/AB-001.jsonl")


def test_write_chunk_file_writes_one_line_per_chunk(tmp_path):
    chunks = [
        make_chunk(chunk_id="G04.7:1.1:0"),
        make_chunk(chunk_id="G04.7:1.2:0", section="1.2", text="A riser of 7\u00be inches."),
    ]
    path = tmp_path / "G04_building" / "sample.jsonl"
    ingest.write_chunk_file(path, chunks)

    text = path.read_text(encoding="utf-8")
    assert text.count("\n") == 2
    assert "7\u00be" in text  # the character itself, not the escape sequence
    assert list(load_chunks(tmp_path).values()) == chunks


def test_write_chunk_file_replaces_old_content(tmp_path):
    path = tmp_path / "G04_building" / "sample.jsonl"
    ingest.write_chunk_file(
        path, [make_chunk(chunk_id="G04.7:1.1:0"), make_chunk(chunk_id="G04.7:1.2:0")]
    )
    ingest.write_chunk_file(path, [make_chunk(chunk_id="G04.7:1.1:0")])

    assert list(load_chunks(tmp_path)) == ["G04.7:1.1:0"]


def test_label_when_section_equals():
    chunk = ingest.add_not_accepted_label(make_chunk(section="307.1"), [rule("307.1")])
    assert chunk.labels == (LABEL,)


def test_label_for_subsections_only():
    rules = [rule("307.1")]
    assert ingest.add_not_accepted_label(make_chunk(section="307.1.1"), rules).labels == (LABEL,)
    assert ingest.add_not_accepted_label(make_chunk(section="307.10"), rules).labels == ()


def test_label_by_text_split_across_fields():
    rules = [rule(match_text=("(CRC) APPENDIX BB",))]
    chunk = make_chunk(section="(CRC) APPENDIX BB", section_title="TINY HOUSES")
    assert ingest.add_not_accepted_label(chunk, rules).labels == (LABEL,)
    chunk = make_chunk(section="(CRC)", section_title="APPENDIX BB TINY HOUSES")
    assert ingest.add_not_accepted_label(chunk, rules).labels == (LABEL,)


def test_no_label_for_another_file():
    chunk = make_chunk(file_id="G09.7", section="307.1")
    assert ingest.add_not_accepted_label(chunk, [rule("307.1")]).labels == ()


def test_parse_args_defaults_to_all_formats():
    assert ingest._parse_args([]).format is None


def test_parse_args_format_is_repeatable():
    args = ingest._parse_args(["--format", "state_code_pdf", "--format", "ada_pdf"])
    assert args.format == ["state_code_pdf", "ada_pdf"]


def test_parse_args_rejects_unknown_format():
    # argparse prints the error and exits with code 2 instead of raising a normal exception
    with pytest.raises(SystemExit) as exit_info:
        ingest._parse_args(["--format", "html"])
    assert exit_info.value.code == 2


def test_remove_old_chunk_files_deletes_only_jsonl(tmp_path):
    old = tmp_path / "G99_old" / "gone.jsonl"
    old.parent.mkdir()
    old.write_text("", encoding="utf-8")
    other = tmp_path / "notes.txt"
    other.write_text("keep", encoding="utf-8")

    ingest._remove_old_chunk_files(tmp_path)

    assert not old.exists()
    assert other.exists()
    assert old.parent.exists()  # folders stay, only the files go


def test_remove_old_chunk_files_when_folder_is_missing(tmp_path):
    # the first run has no CHUNKS_DIR yet; this must not raise
    ingest._remove_old_chunk_files(tmp_path / "missing")


def fake_parse(row, path):
    """Yield two chunks for any file, like a real parser would."""
    yield make_chunk(chunk_id=f"{row.file_id}:1.1:0", section="1.1")
    yield make_chunk(chunk_id=f"{row.file_id}:1.2:0", section="1.2")


MANIFEST_ROW = {
    "source_path": "in_use/G04_building/sample.html",
    "group": "G04",
    "file_id": "G04.7",
    "status": "in_use",
    "batch": "1",
    "format": "fake",
    "jurisdiction": "SF",
    "doc_type": "amendment",
    "doc_title": "Sample Code",
    "version": "2025",
    "citation.url_template": "https://example.org/{rid}",
}
NOT_ACCEPTED_ROW = {
    "target_file_id": "G04.7",
    "section": "1.1",
    "match_text": "",
    "what_was_not_accepted": "sample change",
    "legal_basis": "sample basis",
    "letter_file_id": "G04.4",
    "letter_date": "2026-06-01",
}


def write_csv(path, row):
    """Write a CSV file with a header row and one data row; the dict keys are the columns."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


@pytest.fixture
def chunks_dir(tmp_path, monkeypatch):
    """Point DATA_DIR and CHUNKS_DIR at temp folders and register the fake parser."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    write_csv(data_dir / "manifest.csv", MANIFEST_ROW)
    write_csv(data_dir / "not_accepted_by_state.csv", NOT_ACCEPTED_ROW)
    # monkeypatch undoes these changes when the test ends
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("CHUNKS_DIR", str(tmp_path / "chunks"))
    monkeypatch.setitem(ingest.PARSERS, "fake", fake_parse)
    return tmp_path / "chunks"


def write_old_chunk_file(chunks_dir):
    """Leave a chunk file from an earlier run and return its path."""
    old = chunks_dir / "G99_old" / "gone.jsonl"
    old.parent.mkdir(parents=True)
    old.write_text("", encoding="utf-8")
    return old


def test_main_writes_labelled_chunks(chunks_dir):
    old = write_old_chunk_file(chunks_dir)

    assert ingest.main([]) == 0

    assert not old.exists()
    lines = (chunks_dir / "G04_building" / "sample.jsonl").read_text(encoding="utf-8")
    assert lines.count("\n") == 2
    chunks = load_chunks(chunks_dir)
    assert chunks["G04.7:1.1:0"].labels == (LABEL,)
    assert chunks["G04.7:1.2:0"].labels == ()


def test_main_with_format_keeps_other_chunk_files(chunks_dir):
    old = write_old_chunk_file(chunks_dir)

    assert ingest.main(["--format", "fake"]) == 0

    assert old.exists()
    assert (chunks_dir / "G04_building" / "sample.jsonl").exists()


def test_main_writes_nothing_when_validation_fails(chunks_dir, monkeypatch, capsys):
    def too_long(row, path):
        """Yield one chunk over the 1024-token limit."""
        yield make_chunk(tokens=1100)

    monkeypatch.setitem(ingest.PARSERS, "fake", too_long)
    old = write_old_chunk_file(chunks_dir)

    assert ingest.main([]) == 1

    assert old.exists()  # the last good chunks are not deleted
    assert not (chunks_dir / "G04_building").exists()
    # capsys captures what was printed; .err is the stderr part
    assert "1100 tokens, over 1024" in capsys.readouterr().err
