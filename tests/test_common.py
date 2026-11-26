import re
from dataclasses import fields

import pytest

from sfcode.ingest.parsers import common
from sfcode.ingest.parsers.common import (
    ChunkIdMaker,
    count_hyphens,
    fill_url,
    fix_section_spaces,
    join_broken_lines,
    manifest_fields,
    paragraph_text,
    part_pages,
    split_long,
)
from sfcode.ingest.tokens import count_tokens
from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk

# Stand-ins for count_tokens, so split_long can be tested without the real tokenizer.


def count_words(text):
    return len(text.split())


def count_characters(text):
    return len(text)


def count_words_and_line_breaks(text):
    return len(text.split()) + text.count("\n")


@pytest.fixture
def one_token_per_word(monkeypatch):
    """Make split_long count with count_words during the test."""
    monkeypatch.setattr(common, "count_tokens", count_words)


def test_split_long_keeps_a_short_section_whole(one_token_per_word):
    assert split_long(["First rule.", "Second rule."]) == ["First rule.\nSecond rule."]


def test_split_long_breaks_between_paragraphs(one_token_per_word):
    paragraphs = ["one two three", "four five", "six seven eight"]
    assert split_long(paragraphs, limit=5) == ["one two three\nfour five", "six seven eight"]


def test_split_long_splits_a_long_paragraph_at_sentence_ends(one_token_per_word):
    paragraph = "One two. Three four. Five six."
    assert split_long([paragraph], limit=4) == ["One two. Three four.", "Five six."]


def test_split_long_splits_a_long_paragraph_at_line_breaks(one_token_per_word):
    paragraph = "row one\nrow two\nrow three"
    assert split_long([paragraph], limit=4) == ["row one\nrow two", "row three"]


def test_split_long_falls_back_to_spaces(one_token_per_word):
    assert split_long(["a b c d e f g"], limit=3) == ["a b c", "d e f", "g"]


def test_split_long_falls_back_to_characters(monkeypatch):
    monkeypatch.setattr(common, "count_tokens", count_characters)
    assert split_long(["abcdefgh"], limit=3) == ["abc", "def", "gh"]


def test_split_long_counts_the_joined_text(monkeypatch):
    # Joining texts can add tokens with the real tokenizer; here each line break adds one.
    monkeypatch.setattr(common, "count_tokens", count_words_and_line_breaks)
    assert split_long(["a b", "c d"], limit=4) == ["a b", "c d"]


def test_split_long_drops_blank_paragraphs(one_token_per_word):
    assert split_long(["", "  \n", "Only text."]) == ["Only text."]
    assert split_long([]) == []


def test_split_long_loses_and_reorders_nothing(one_token_per_word):
    sentences = []
    for i in range(60):
        sentences.append(f"Sentence number {i} in a long paragraph.")
    paragraphs = ["Short opening paragraph.", " ".join(sentences), "Short closing paragraph."]

    parts = split_long(paragraphs, limit=20)

    for part in parts:
        assert count_words(part) <= 20
    # Joined back together, the parts have the same words in the same order.
    assert " ".join(parts).split() == " ".join(paragraphs).split()


def test_split_long_with_the_real_tokenizer():
    pytest.importorskip("tokenizers")
    paragraph = "This is one sample sentence for the split test. " * 120
    try:
        parts = split_long([paragraph])
    except FileNotFoundError:
        pytest.skip("bge-m3 tokenizer could not be downloaded")

    assert len(parts) > 1
    for part in parts:
        assert count_tokens(part) <= 1024
    assert " ".join(parts).split() == paragraph.split()


def test_part_pages_give_the_page_of_the_paragraph_a_part_starts_in():
    paragraphs = [("First rule.", 1), ("Second rule. It goes on.", 1), ("Third rule.", 2)]
    whole_paragraphs = ["First rule.\nSecond rule. It goes on.", "Third rule."]
    assert part_pages(whole_paragraphs, paragraphs) == [1, 2]
    # a part cut inside a long paragraph gets the page that paragraph starts on
    cut_inside = ["First rule.\nSecond rule.", "It goes on.\nThird rule."]
    assert part_pages(cut_inside, paragraphs) == [1, 1]


@pytest.mark.parametrize(
    ("text", "joined"),
    [
        ("build-\ning", "building"),  # a broken word
        ("U-\n0.069", "U-0.069"),  # the hyphen is part of the text
        ("Type I-\nA", "Type I-A"),
        ("occu- \n  pancy", "occupancy"),  # spaces around the break go too
        ("see below -\nnext", "see below -\nnext"),  # a dash after a space
        ("end-\n(a)", "end-\n(a)"),  # next line starts with neither a letter nor a digit
    ],
)
def test_join_broken_lines(text, joined):
    assert join_broken_lines(text) == joined


def test_join_broken_lines_follows_the_spelling_in_the_file():
    counts = count_hyphens("a fire-resistance rating\nthe maximum\ndisplace-ment, displacement")
    assert join_broken_lines("fire-\nresistance", counts) == "fire-resistance"  # hyphen in file
    assert join_broken_lines("maxi-\nmum", counts) == "maximum"  # one word in the file
    assert join_broken_lines("displace-\nment", counts) == "displacement"  # 1 vs 1: no hyphen
    assert join_broken_lines("real-\ntime", counts) == "realtime"  # neither spelling
    assert join_broken_lines("real-\ntime", counts, keep_unknown=True) == "real-time"


@pytest.mark.parametrize(
    ("text", "fixed"),
    [
        ("104A .2.7", "104A.2.7"),
        ("4.106 .4.1", "4.106.4.1"),
        ("Section 136 , especially", "Section 136, especially"),
        ("Section 136\n\t, especially", "Section 136, especially"),
        ("Sections 101 ; 102 : 103 )", "Sections 101; 102: 103)"),
        ("subsection 136 (c)(12)", "subsection 136 (c)(12)"),  # a space before "(" stays
        ("Sample text , more", "Sample text , more"),  # not after a number
    ],
)
def test_fix_section_spaces(text, fixed):
    assert fix_section_spaces(text) == fixed


def test_paragraph_text_joins_lines_and_broken_words():
    lines = ["Doors shall be oper-", "able from the  inside", "of the room."]
    assert paragraph_text(lines) == "Doors shall be operable from the inside of the room."


@pytest.mark.parametrize(
    ("template", "values", "url"),
    [
        (
            "https://example.org/a.pdf#page={pdf_page}",
            {"pdf_page": 270},
            "https://example.org/a.pdf#page=270",
        ),
        (
            "https://example.org/book/n{pdf_page_minus_1}",
            {"pdf_page": 451},
            "https://example.org/book/n450",
        ),
        (
            "https://example.org/code/{rid}",
            {"rid": "rid-0-0-0-22334"},
            "https://example.org/code/0-0-0-22334",
        ),
        ("https://example.org/statute", {"pdf_page": 3}, "https://example.org/statute"),
    ],
)
def test_fill_url(template, values, url):
    assert fill_url(template, **values) == url


@pytest.mark.parametrize(
    ("template", "values", "message"),
    [
        ("https://example.org/a.pdf#page={pdf_page}", {}, "No value given for {pdf_page}"),
        ("https://example.org/a.pdf#page={page}", {"pdf_page": 3}, "Unknown placeholder {page}"),
        (
            "https://example.org/a.pdf#page={pdf_page}",
            {"pdf_page": 0},
            "pdf_page must be 1 or more",
        ),
    ],
)
def test_fill_url_errors(template, values, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        fill_url(template, **values)


ROW = ManifestRow(
    source_path="in_use/G04_building/sample.pdf",
    group="G04",
    file_id="G04.3",
    status="in_use",
    batch="1",
    format="state_code_pdf",
    jurisdiction="CA",
    doc_type="code",
    doc_title="Sample Code",
    version="2025",
    citation_url_template="https://example.org/sample.pdf#page={pdf_page}",
)


def test_manifest_fields_copies_the_seven_fields():
    assert manifest_fields(ROW) == {
        "group": "G04",
        "file_id": "G04.3",
        "source_path": "in_use/G04_building/sample.pdf",
        "doc_title": "Sample Code",
        "jurisdiction": "CA",
        "doc_type": "code",
        "version": "2025",
    }


def field_names(dataclass_type):
    names = set()
    for field in fields(dataclass_type):
        names.add(field.name)
    return names


def test_manifest_fields_are_the_fields_chunk_and_manifest_share():
    shared = field_names(Chunk) & field_names(ManifestRow)  # names in both
    assert set(manifest_fields(ROW)) == shared


def test_chunk_ids_count_parts_from_zero():
    maker = ChunkIdMaker("G04.3")
    assert maker.ids("1011.5.2", "p270", 2) == ["G04.3:1011.5.2:0", "G04.3:1011.5.2:1"]


def test_a_repeated_middle_gets_the_marker():
    maker = ChunkIdMaker("G09.3")
    assert maker.ids("A6.205.1", "p12", 1) == ["G09.3:A6.205.1:0"]
    assert maker.ids("A6.205.1", "p270", 1) == ["G09.3:A6.205.1@p270:0"]
    assert maker.ids("A6.205.1", "p301", 2) == ["G09.3:A6.205.1@p301:0", "G09.3:A6.205.1@p301:1"]


def test_a_repeat_with_the_same_marker_raises():
    maker = ChunkIdMaker("G12.1")
    maker.ids("206.2.1", "p40", 1)
    maker.ids("206.2.1", "p41", 1)
    with pytest.raises(ValueError, match="G12.1:206.2.1@p41 is already used"):
        maker.ids("206.2.1", "p41", 1)


def test_zero_parts_raises():
    maker = ChunkIdMaker("G04.3")
    with pytest.raises(ValueError, match="parts must be 1 or more"):
        maker.ids("1.1", "p3", 0)
