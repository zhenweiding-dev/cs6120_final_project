"""Tests for the state code PDF parser, on small synthetic pages (no real regulation text).

The layout steps are tested on hand-made chars and lines. The chunk step needs the bge-m3
tokenizer and is skipped when it cannot be loaded. The test on the real file is skipped
when ``manifest.csv`` is not found in ``DATA_DIR``.
"""

from pathlib import Path

import pytest

from sfcode.config import load_settings
from sfcode.ingest.parsers import state_code_pdf as s
from sfcode.manifest import ManifestRow, load_manifest, select_rows

REGULAR = "ABCDEF+SourceSansPro-Regular"
BOLD = "ABCDEF+SourceSansPro-Bold"


def chars(text, x0=36.0, top=100.0, size=9.5, font=REGULAR, width=5.0):
    """Chars for ``text`` laid out left to right, one ``width`` apart."""
    out = []
    for n, ch in enumerate(text):
        x = x0 + n * width
        out.append(
            {
                "text": ch,
                "x0": x,
                "x1": x + width,
                "top": top,
                "bottom": top + size,
                "size": size,
                "fontname": font,
            }
        )
    return out


def line(text, page=1, top=100.0, bold="", x0=36.0, short=False, size=9.5):
    return s._Line(text=text, page=page, x0=x0, top=top, size=size, bold=bold, short=short)


# --- step 1: chars -> lines ---------------------------------------------------------------


def test_stacked_fraction_after_whole_number():
    # "7" and "/" at body size; a raised "3" and a lowered "4" at 5.7 pt
    row = chars("be 7", x0=36)
    row += chars("3", x0=56, top=99, size=5.7)
    row += chars("/", x0=59)
    row += chars("4", x0=62, top=105, size=5.7)
    row += chars(" inches", x0=65)
    [grouped] = s._group_lines(row)
    assert s._line_text(grouped) == "be 7 3/4 inches"


def test_stacked_fraction_alone_and_other_small_chars_kept():
    row = chars("a ", x0=36) + chars("5", x0=46, top=99, size=6.0)
    row += chars("/", x0=49) + chars("8", x0=52, top=105, size=6.0)
    row += chars(" inch (457 mm)", x0=55)
    row += chars("5", x0=125, top=99, size=5.7)  # footnote mark in a table: kept as is
    [grouped] = s._group_lines(row)
    assert s._line_text(grouped) == "a 5/8 inch (457 mm)5"


def test_group_lines_splits_by_top_and_sorts_by_x():
    first = chars("second half", x0=100, top=100) + chars("first ", x0=40, top=100.5)
    second = chars("next line", top=112)
    lines = s._group_lines(second + first)
    assert [s._line_text(group) for group in lines] == ["first second half", "next line"]


def test_make_line_reads_the_bold_start():
    row = chars("701.1 Scope.", font=BOLD) + chars(" The provisions", x0=96)
    made = s._make_line(row, page=3)
    assert made.bold == "701.1 Scope."
    assert made.text == "701.1 Scope. The provisions"
    assert made.page == 3


@pytest.mark.parametrize(
    ("footer", "printed"),
    [
        (["10-30 2025 CALIFORNIA BUILDING CODE"], "10-30"),
        (["2025 CALIFORNIA BUILDING CODE 11B-51"], "11B-51"),
        (["APPENDIX A-2 2025 CALIFORNIA WILDLAND-URBAN INTERFACE CODE"], "A-2"),
        (["2025 CALIFORNIA WILDLAND-URBAN INTERFACE CODE APPENDIX A-1"], "A-1"),
        (["Copyright © ICC. ALL RIGHTS RESERVED."], None),
        ([], None),
    ],
)
def test_printed_page(footer, printed):
    assert s._printed_page(footer) == printed


def test_chapter_heading_from_opener():
    opener = chars("CHAPTER ", x0=58, top=46, size=11.0)
    opener += chars("10", x0=70, top=48, size=34.0, font=BOLD, width=18)
    opener += chars("MEANS OF EGRESS", x0=159, top=68, size=14.0, font=BOLD, width=9)
    opener += chars("SECTION 1001—ADMINISTRATION", top=180, font=BOLD)
    assert s._chapter_heading(opener) == "Chapter 10 Means of Egress"


def test_chapter_heading_needs_the_word_chapter_or_appendix():
    cover = chars("2025", x0=58, top=46, size=34.0, width=18)
    cover += chars("CALIFORNIA", x0=58, top=80, size=11.0)
    assert s._chapter_heading(cover) is None


def test_title_case():
    assert s._title_case("MEANS OF EGRESS") == "Means of Egress"
    assert s._title_case("FIRE-RESISTANCE RATINGS AND FIRE TESTS") == (
        "Fire-Resistance Ratings and Fire Tests"
    )
    assert s._title_case("LOCAL RESPONSIBILITY AREA (LRA) [SFM]") == (
        "Local Responsibility Area (LRA) [SFM]"
    )


# --- step 2: lines -> numbered sections ---------------------------------------------------


def test_clause_heading_needs_a_number_of_the_current_section():
    heading = line("[F] 916.5 Emergency power. Text follows.", bold="[F] 916.5 Emergency power.")
    assert s._clause_heading(heading, "916") == ("916.5", "Emergency power", "Text follows.")
    assert s._clause_heading(heading, "917") is None  # a number from another SECTION
    item = line("1. Bold list item. More.", bold="1. Bold list item.")
    assert s._clause_heading(item, "916") is None
    regular = line("916.5 Not bold. Text.")
    assert s._clause_heading(regular, "916") is None


def test_clause_heading_shapes():
    for number, section in [
        ("11B-404.2.3", "11B-404"),
        ("1604A.3", "1604A"),
        ("J101.1", "J101"),
        ("4.106.4.2", "4.106"),
    ]:
        heading = line(f"{number} Title. Body.", bold=f"{number} Title.")
        assert s._clause_heading(heading, section) == (number, "Title", "Body.")


def page(number, lines, chapter=None, printed="1-1"):
    for each in lines:
        each.page = number
    return s._Page(number=number, printed=printed, lines=lines, chapter=chapter)


def test_clauses_groups_lines_and_paragraphs():
    pages = [
        page(
            5,
            [
                line("SECTION 101—GENERAL", bold="SECTION 101—GENERAL", x0=250),
                line("101.1 Scope. First line of text", bold="101.1 Scope.", top=120),
                line("ends here.", top=131, short=True),
                line("Exception: an exception.", bold="Exception:", top=145, short=True),
                line("FIGURE 101.1—A DRAWING", bold="FIGURE 101.1—A DRAWING", top=200),
                line("101.2 Other. Body", bold="101.2 Other.", top=300),
            ],
            chapter="Chapter 1 Administration",
        ),
        page(6, [line("continues on the next page.", page=6, top=44)], printed="1-2"),
    ]
    first, second = s._clauses(pages)
    assert (first.number, first.title, first.page, first.printed) == ("101.1", "Scope", 5, "1-1")
    assert first.heading_path == ("Chapter 1 Administration", "Section 101 General")
    assert [s._paragraph_text(p) for p in first.paragraphs] == [
        "First line of text ends here.",
        "Exception: an exception.",
    ]
    assert second.number == "101.2"
    # a paragraph continued on the next page stays one paragraph; the figure is dropped
    assert [s._paragraph_text(p) for p in second.paragraphs] == ["Body continues on the next page."]


def test_body_right_under_a_section_heading_is_that_section():
    pages = [
        page(
            9,
            [
                line("SECTION 202—DEFINITIONS", bold="SECTION 202—DEFINITIONS", x0=250),
                line("TERM. A meaning.", bold="TERM.", top=120, short=True),
                line("OTHER TERM. Another.", bold="OTHER TERM.", top=134, short=True),
            ],
            chapter="Chapter 2 Definitions",
        )
    ]
    [clause] = s._clauses(pages)
    assert (clause.number, clause.title) == ("202", "Definitions")
    assert clause.heading_path == ("Chapter 2 Definitions",)
    assert len(clause.paragraphs) == 2


def test_chapter_text_before_its_first_section_is_the_chapter():
    pages = [
        page(
            20,
            [
                line("This appendix is not mandatory.", top=100, short=True),
                line("SECTION A101—GENERAL", bold="SECTION A101—GENERAL", x0=250, top=120),
                line("A101.1 Scope. Text.", bold="A101.1 Scope.", top=134),
            ],
            chapter="Appendix A General Requirements",
        )
    ]
    intro, scope = s._clauses(pages)
    assert (intro.number, intro.title, intro.heading_path) == ("A", "General Requirements", ())
    assert [s._paragraph_text(p) for p in intro.paragraphs] == ["This appendix is not mandatory."]
    assert scope.number == "A101.1"


def test_chapter_heading_with_agency_marker_and_12pt_title():
    opener = chars("[A] APPENDIX ", x0=40, top=46, size=11.0)
    opener += chars("O", x0=70, top=48, size=34.0, font=BOLD, width=18)
    opener += chars("PERFORMANCE-BASED APPLICATION", x0=159, top=68, size=12.0, font=BOLD)
    assert s._chapter_heading(opener) == "Appendix O Performance-Based Application"


def test_content_pages_skip_front_matter_matrix_and_index():
    pages = [
        page(1, [], printed=None),  # cover
        page(2, [], printed="iii"),  # contents
        page(3, [], chapter="Chapter 1 Administration", printed=None),
        page(4, [], printed="1-2"),
        s._Page(number=5, printed="2-1", lines=[], is_matrix=True),
        page(6, [], printed="INDEX-1"),
        page(7, [], printed="HIST-2"),
    ]
    assert [p.number for p in s._content_pages(pages)] == [3, 4]


# --- step 3: numbered sections -> chunks --------------------------------------------------

ROW = ManifestRow(
    source_path="in_use/G99_sample/sample.pdf",
    group="G99",
    file_id="G99.1",
    status="in_use",
    batch="1",
    format="state_code_pdf",
    jurisdiction="CA",
    doc_type="code",
    doc_title="Sample Code",
    version="2025",
    citation_url_template="https://example.org/page/n{pdf_page_minus_1}",
)


def clause(number, title, text, page=10):
    paragraphs = [[line(text, page=page)]] if text else []
    return s._Clause(
        number=number,
        title=title,
        heading_path=("Chapter 1 Sample", "Section 101 General"),
        page=page,
        printed="1-5",
        paragraphs=paragraphs,
    )


def needs_tokenizer():
    pytest.importorskip("tokenizers")
    try:
        s.count_tokens("x")
    except OSError:
        pytest.skip("bge-m3 tokenizer could not be downloaded")


def test_chunks_fields_and_heading_only_parent():
    needs_tokenizer()
    clauses = [
        clause("101.1", "Parent", "See below."),  # under 20 tokens, has subsections
        clause("101.1.1", "Child", "A child section with its own text.", page=11),
        clause("101.2", "Leaf", "Short, but no subsections."),
        clause("101.3", "Reserved", ""),
    ]
    chunks = list(s._chunks(ROW, clauses))
    assert [c.chunk_id for c in chunks] == ["G99.1:101.1.1:0", "G99.1:101.2:0", "G99.1:101.3:0"]
    child = chunks[0]
    assert child.heading_path == ("Chapter 1 Sample", "Section 101 General", "101.1 Parent")
    assert (child.section, child.section_title) == ("101.1.1", "Child")
    assert child.citation.url == "https://example.org/page/n10"
    assert (child.citation.pdf_page, child.citation.printed_page) == (11, "1-5")
    assert (child.group, child.file_id, child.doc_title) == ("G99", "G99.1", "Sample Code")
    assert chunks[1].heading_path == ("Chapter 1 Sample", "Section 101 General")
    assert chunks[2].text == "Reserved"  # a section with only a title keeps its title


def test_part_pages_follow_the_paragraph_each_part_starts_in():
    texts = [("First paragraph text.", 10), ("Second one. It goes on.", 11), ("Third.", 12)]
    parts = ["First paragraph text.\nSecond one.", "It goes on.\nThird."]
    # the second part starts inside the paragraph that began on page 11
    assert s._part_pages(parts, texts, first=10) == [10, 11]
    assert s._part_pages(["Reserved"], [], first=7) == [7]


def test_chunks_cite_the_page_each_part_starts_on():
    needs_tokenizer()
    long = s._Clause(
        number="202",
        title="Definitions",
        heading_path=("Chapter 2 Definitions",),
        page=30,
        printed="2-1",
        paragraphs=[
            [line(f"TERM {n}. " + "A defined meaning with several words. " * 30, page=30 + n)]
            for n in range(4)
        ],
        printed_pages={30: "2-1", 31: "2-2", 32: "2-3", 33: "2-4"},
    )
    chunks = list(s._chunks(ROW, [long]))
    assert len(chunks) > 1
    assert chunks[0].citation.pdf_page == 30
    later = chunks[-1].citation
    assert later.pdf_page > 30
    assert later.printed_page == f"2-{later.pdf_page - 29}"
    assert later.url == f"https://example.org/page/n{later.pdf_page - 1}"


def test_chunks_repeated_number_gets_page_marker():
    needs_tokenizer()
    clauses = [clause("A1.1", "First", "Some text here."), clause("A1.1", "Again", "More.", 20)]
    ids = [c.chunk_id for c in s._chunks(ROW, clauses)]
    assert ids == ["G99.1:A1.1:0", "G99.1:A1.1@p20:0"]


# --- the real file ------------------------------------------------------------------------


def test_real_wildland_code():
    needs_tokenizer()
    data_dir = load_settings().data_dir
    if not (data_dir / "manifest.csv").is_file():
        pytest.skip("manifest.csv not found in DATA_DIR")
    rows = select_rows(load_manifest(data_dir))  # only the in_use row, not the original
    [row] = [r for r in rows if r.source_path.endswith("wildland.2025.pdf")]
    chunks = list(s.parse(row, Path(data_dir) / row.source_path))
    by_section = {c.section: c for c in chunks}
    assert len(chunks) > 400
    assert max(c.tokens for c in chunks) <= 512
    assert "202" in by_section  # the definitions
    assert by_section["101.4"].section_title == "Retroactivity"
    assert by_section["101.4"].citation.printed_page == "1-16"
    assert all("Copyright" not in c.text and "MATRIX" not in c.text for c in chunks)
