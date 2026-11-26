from dataclasses import replace

import pytest

from sfcode.ingest.validate import validate
from sfcode.schema import Chunk, Citation

GOOD = Chunk(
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
    heading_path=("Chapter 1 Sample",),
    text="Sample requirement.",
    citation=Citation(url="https://example.org/sample.pdf#page=3", pdf_page=3, printed_page="1-2"),
    labels=(),
    tokens=12,
)


def test_good_chunks_pass():
    unnumbered = replace(GOOD, chunk_id="G13.3:M-00:0", section=None, section_title=None)
    labeled = replace(GOOD, chunk_id="G04.3:1.2:0", labels=("not_accepted_by_state",))
    at_limit = replace(GOOD, chunk_id="G04.3:1.3:0", tokens=1024)
    assert validate([GOOD, unnumbered, labeled, at_limit]) == []


@pytest.mark.parametrize(
    ("changes", "check"),
    [
        ({"doc_title": ""}, "doc_title is empty"),
        ({"text": " \n"}, "text is empty"),
        ({"citation": replace(GOOD.citation, url="")}, "citation.url is empty"),
        ({"section_title": None}, "section and section_title must both be set"),
        ({"tokens": 1025}, "1025 tokens, over 1024"),
        ({"labels": ("made_up_label",)}, "unknown label(s): made_up_label"),
    ],
)
def test_each_problem_is_reported(changes, check):
    problems = validate([replace(GOOD, **changes)])
    assert len(problems) == 1
    assert problems[0].startswith(f"{GOOD.chunk_id}: ")
    assert check in problems[0]


def test_duplicate_chunk_id_across_files():
    same_id = replace(GOOD, source_path="in_use/G04_building/sample_2.pdf")
    assert validate([GOOD, same_id]) == [f"{GOOD.chunk_id}: duplicate chunk_id"]
