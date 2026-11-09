import json
from dataclasses import replace

import pytest

from sfcode.schema import Chunk, Citation, chunk_from_dict, chunk_to_dict, load_chunks

SAMPLE = Chunk(
    chunk_id="G04.3:1.1:0",
    group="G04",
    file_id="G04.3",
    source_path="in_use/G04_building/sample.pdf",
    doc_title="Sample Code",
    jurisdiction="CA",
    doc_type="code",
    version="2025",
    section="1.1",
    section_title="Sample section",
    heading_path=("Chapter 1 Sample", "Section 1 Sample"),
    text="A riser of 7\u00be inches \u2013 sample text.",
    citation=Citation(url="https://example.org/sample.pdf#page=3", pdf_page=3, printed_page="1-2"),
    labels=("not_accepted_by_state",),
    tokens=12,
)


def test_dict_round_trip():
    data = chunk_to_dict(SAMPLE)
    assert data["citation"]["pdf_page"] == 3
    assert data["heading_path"] == ["Chapter 1 Sample", "Section 1 Sample"]
    assert chunk_from_dict(json.loads(json.dumps(data))) == SAMPLE


def test_load_chunks_reads_every_file(tmp_path):
    other = replace(SAMPLE, chunk_id="G09.7:2.1:0", group="G09", labels=())
    (tmp_path / "G04_building").mkdir()
    (tmp_path / "G09_green_building").mkdir()
    for folder, chunk in [("G04_building", SAMPLE), ("G09_green_building", other)]:
        line = json.dumps(chunk_to_dict(chunk), ensure_ascii=False)
        (tmp_path / folder / "sample.jsonl").write_text(line + "\n", encoding="utf-8")

    assert load_chunks(tmp_path) == {SAMPLE.chunk_id: SAMPLE, other.chunk_id: other}


def test_load_chunks_rejects_duplicate_ids(tmp_path):
    line = json.dumps(chunk_to_dict(SAMPLE), ensure_ascii=False)
    (tmp_path / "a.jsonl").write_text(line + "\n", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        load_chunks(tmp_path)


def test_load_chunks_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "missing")
