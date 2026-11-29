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


def text_of(lines):
    """The text of one paragraph, as the chunk step joins it."""
    return s.paragraph_text([each.text for each in lines])


NO_COUNTS = s.count_hyphens("")  # no hyphenated words seen: broken words are joined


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
    row += chars("5", x0=125, top=99, size=5.7)  # a raised footnote mark is a superscript
    [grouped] = s._group_lines(row)
    assert s._line_text(grouped) == "a 5/8 inch (457 mm)^5"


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
    assert [text_of(p) for p in first.paragraphs] == [
        "First line of text ends here.",
        "Exception: an exception.",
    ]
    assert second.number == "101.2"
    # a paragraph continued on the next page stays one paragraph; the figure is dropped
    assert [text_of(p) for p in second.paragraphs] == ["Body continues on the next page."]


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
    assert [text_of(p) for p in intro.paragraphs] == ["This appendix is not mandatory."]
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
    chunks = list(s._chunks(ROW, clauses, NO_COUNTS))
    assert [c.chunk_id for c in chunks] == ["G99.1:101.1.1:0", "G99.1:101.2:0", "G99.1:101.3:0"]
    child = chunks[0]
    assert child.heading_path == (
        "Chapter 1 Sample",
        "Section 101 General",
        "101.1 Parent: See below.",  # the short body goes along with the heading
    )
    assert (child.section, child.section_title) == ("101.1.1", "Child")
    assert child.citation.url == "https://example.org/page/n10"
    assert (child.citation.pdf_page, child.citation.printed_page) == (11, "1-5")
    assert (child.group, child.file_id, child.doc_title) == ("G99", "G99.1", "Sample Code")
    assert chunks[1].heading_path == ("Chapter 1 Sample", "Section 101 General")
    assert chunks[2].text == "Reserved"  # a section with only a title keeps its title


def test_chunks_cite_the_page_each_part_starts_on():
    needs_tokenizer()
    long = s._Clause(
        number="202",
        title="Definitions",
        heading_path=("Chapter 2 Definitions",),
        page=30,
        printed="2-1",
        paragraphs=[
            [line(f"TERM {n}. " + "A defined meaning with several words. " * 80, page=30 + n)]
            for n in range(4)
        ],
        printed_pages={30: "2-1", 31: "2-2", 32: "2-3", 33: "2-4"},
    )
    chunks = list(s._chunks(ROW, [long], NO_COUNTS))
    assert len(chunks) > 1
    assert chunks[0].citation.pdf_page == 30
    later = chunks[-1].citation
    assert later.pdf_page > 30
    assert later.printed_page == f"2-{later.pdf_page - 29}"
    assert later.url == f"https://example.org/page/n{later.pdf_page - 1}"


def test_chunks_repeated_number_gets_page_marker():
    needs_tokenizer()
    clauses = [clause("A1.1", "First", "Some text here."), clause("A1.1", "Again", "More.", 20)]
    ids = [c.chunk_id for c in s._chunks(ROW, clauses, NO_COUNTS)]
    assert ids == ["G99.1:A1.1:0", "G99.1:A1.1@p20:0"]


# --- rules added for the PR #5 review -----------------------------------------------------


@pytest.mark.parametrize(
    ("text", "number", "title"),
    [
        ("SECTION 1011—STAIRWAYS", "1011", "STAIRWAYS"),
        ("SECTION [F] 426—COMBUSTIBLE DUSTS", "426", "COMBUSTIBLE DUSTS"),
        ("SECTION 1224 [OSHPD 1]—HOSPITALS", "1224", "HOSPITALS"),
        ("SECTION 1225 [OSHPD 2]-SKILLED NURSING", "1225", "SKILLED NURSING"),
        ("SECTION 11B-404—DOORS, DOORWAYS AND GATES", "11B-404", "DOORS, DOORWAYS AND GATES"),
        ("SECTION A4.701 GENERAL", "A4.701", "GENERAL"),
    ],
)
def test_section_heading_shapes(text, number, title):
    match = s._SECTION_HEADING.match(text)
    assert (match["number"], match["title"]) == (number, title)


def test_clause_heading_with_period_or_letter_after_the_number():
    dotted = line("408.16. Vehicle sallyports. A barrier.", bold="408.16. Vehicle sallyports.")
    assert s._clause_heading(dotted, "408") == ("408.16", "Vehicle sallyports", "A barrier.")
    lettered = line("3002.4a General stretcher. Text.", bold="3002.4a General stretcher.")
    assert s._clause_heading(lettered, "3002") == ("3002.4a", "General stretcher", "Text.")


@pytest.mark.parametrize(
    ("number", "chapter", "section"),
    [
        ("3101F.1", "Chapter 31F Marine Oil Terminals", "3101F"),
        ("11B-102", "Chapter 11B Accessibility", "11B-102"),
        ("426.1", "Chapter 4 Special Detailed Requirements", "426"),
        ("A101.1", "Appendix A General Requirements", "A101"),
        ("A4.701.1", "Appendix A4 Residential Voluntary Measures", "A4.701"),
        ("5.508.1", "Chapter 5 Nonresidential Mandatory Measures", "5.508"),
        ("12.3.3.1", "Chapter 16 Structural Design", None),  # an ASCE 7 number quoted
        ("2702.1", "Chapter 16 Structural Design", None),  # a section of another chapter
    ],
)
def test_new_section_without_a_section_line(number, chapter, section):
    heading = line(f"{number} Title. Text.", bold=f"{number} Title.")
    assert s._new_section(heading, chapter) == section


def test_clauses_start_a_section_that_has_no_section_line():
    pages = [
        page(
            40,
            [
                line("3101F.1 Authority. Text one.", bold="3101F.1 Authority.", top=100),
                line("3102F.1 General. Text two.", bold="3102F.1 General.", top=114),
            ],
            chapter="Chapter 31F Marine Oil Terminals",
        )
    ]
    first, second = s._clauses(pages)
    assert (first.number, first.heading_path[-1]) == ("3101F.1", "Section 3101F")
    assert (second.number, second.heading_path[-1]) == ("3102F.1", "Section 3102F")


def test_numerator_close_to_the_line_above_stays_in_its_own_line():
    # the raised "1" of "4½" sits 7 points under the heading line and 3 above its own line
    heading = chars("1607.19.2 Concentrated loads.", top=100, font=BOLD)
    below = chars("area of 4", x0=36, top=113)
    below += chars("1", x0=81, top=110, size=5.7) + chars("/", x0=84, top=113)
    below += chars("2", x0=87, top=116, size=5.7) + chars(" inches", x0=90, top=113)
    lines = s._group_lines(heading + below)
    assert [s._line_text(group) for group in lines] == [
        "1607.19.2 Concentrated loads.",
        "area of 4 1/2 inches",
    ]


def test_superscript_and_subscript():
    row = chars("320 ft", x0=36) + chars("2", x0=66, top=98, size=7.0)
    row += chars(" of CO", x0=71) + chars("2", x0=101, top=104, size=7.0)
    [grouped] = s._group_lines(row)
    assert s._line_text(grouped) == "320 ft^2 of CO_2"


@pytest.mark.parametrize(
    ("bold", "term"),
    [
        ("[BE] DIRECT ACCESS.", "DIRECT ACCESS"),
        ("ESSENTIAL EQUIPMENT [DSA-SS, DSA-SS/CC] means", "ESSENTIAL EQUIPMENT"),
        ("DOOR, BALANCED.", "DOOR, BALANCED"),
        ("Exception:", None),
        ("Specified.", None),
        ("", None),
    ],
)
def test_defined_term(bold, term):
    assert s._defined_term(bold) == term


def test_definitions_one_chunk_per_term_and_lead_in_with_the_next():
    needs_tokenizer()
    paragraphs = [
        [line("Terms used in this chapter.", page=30)],  # text before the first term
        [line("[A] ALPHA. The first term.", bold="[A] ALPHA.", page=30)],
        [line("BETA. Classified as follows:", bold="BETA.", page=31)],
        [line("GAMMA. Listed under BETA.", bold="GAMMA.", page=31)],  # stays with its lead-in
        [line("DELTA. The last term.", bold="DELTA.", page=32)],
    ]
    definitions = s._Clause(
        number="202",
        title="Definitions",
        heading_path=("Chapter 2 Definitions",),
        page=30,
        printed="2-1",
        paragraphs=paragraphs,
        printed_pages={30: "2-1", 31: "2-2", 32: "2-3"},
    )
    chunks = list(s._chunks(ROW, [definitions], NO_COUNTS))
    assert [c.heading_path[-1] for c in chunks] == [
        "Chapter 2 Definitions",
        "ALPHA",
        "BETA",
        "DELTA",
    ]
    assert [c.chunk_id for c in chunks] == [f"G99.1:202:{n}" for n in range(4)]
    assert "GAMMA" in chunks[2].text
    assert (chunks[3].citation.pdf_page, chunks[3].citation.printed_page) == (32, "2-3")


def test_authority_notes_are_dropped():
    authority = s._Clause(
        number="1.2.1",
        title="Scope",
        heading_path=(),
        page=5,
        printed="1-2",
        paragraphs=[
            [line("The code applies.", page=5)],
            [line("Authority cited—Health and Safety Code Section 18934.5.", page=5)],
            [line("Reference—Health and Safety Code, Division 13.", page=5)],
        ],
    )
    assert [t.text for t in s._texts(authority, NO_COUNTS)] == ["The code applies."]


def test_heading_with_only_its_number_in_bold():
    titled = line("1231.6.7 Fire alarm systems. Alarms shall be installed.", bold="1231.6.7")
    assert s._clause_heading(titled, "1231") == (
        "1231.6.7",
        "Fire alarm systems",
        "Alarms shall be installed.",
    )
    untitled = line("455.2. For purposes of clarification, the code is read so.", bold="455.2.")
    assert s._clause_heading(untitled, "455") == (
        "455.2",
        "",
        "For purposes of clarification, the code is read so.",
    )


def test_agency_marker_in_a_regular_font_does_not_end_the_bold_start():
    row = chars("[BG] ", font=REGULAR) + chars("1511.9.5 Roof drainage.", x0=61, font=BOLD)
    row += chars(" The deck drains.", x0=176)
    assert s._make_line(row, page=1).bold == "[BG] 1511.9.5 Roof drainage."
    marker_only = chars("[A] ", font=REGULAR) + chars("text", x0=56)
    assert s._make_line(marker_only, page=1).bold == ""


def test_section_heading_without_a_dash_or_without_the_word_section():
    pages = [
        page(
            88,
            [
                line("SECTION 5.508", bold="SECTION 5.508", x0=284, top=100),
                line("OZONE DEPLETION", bold="OZONE DEPLETION", x0=250, top=112),
                line("5.508.1 Ozone. Text one.", bold="5.508.1 Ozone.", top=126),
                line("A6.209 [OSHPD 1]", bold="A6.209 [OSHPD 1]", x0=248, top=140),
                line("A6.209.1 Lighting. Text two.", bold="A6.209.1 Lighting.", top=154),
            ],
            chapter="Chapter 5 Nonresidential",
        )
    ]
    first, second = s._clauses(pages)
    assert first.heading_path[-1] == "Section 5.508 Ozone Depletion"
    assert (second.number, second.heading_path[-1]) == ("A6.209.1", "Section A6.209")


def test_division_heading_goes_into_heading_path_and_chapter_text_is_no_parent():
    needs_tokenizer()
    pages = [
        page(
            60,
            [
                line("Chapter intro.", top=90, short=True),
                line("DIVISION 5.1 – PLANNING", bold="DIVISION 5.1 – PLANNING", x0=200, top=100),
                line("Division intro.", top=107, short=True),
                line("SECTION 5.101—GENERAL", bold="SECTION 5.101—GENERAL", x0=250, top=114),
                line("5.101.1 Scope. Text.", bold="5.101.1 Scope.", top=128),
            ],
            chapter="Chapter 5 Nonresidential",
        )
    ]
    clauses = list(s._clauses(pages))
    assert [c.number for c in clauses] == ["5", "5.1", "5.101.1"]
    assert (clauses[1].title, clauses[1].heading_path) == (
        "Planning",
        ("Chapter 5 Nonresidential",),
    )
    assert clauses[2].heading_path == (
        "Chapter 5 Nonresidential",
        "Division 5.1 Planning",
        "Section 5.101 General",
    )
    chunks = list(s._chunks(ROW, clauses, NO_COUNTS))
    # "5" is the text before the first SECTION, not a parent of every "5.x" section
    assert [c.section for c in chunks] == ["5", "5.1", "5.101.1"]
    assert all(not h.startswith(("5 ", "5.1 ")) for h in chunks[2].heading_path)


def test_short_section_body_merges_into_the_section_entry():
    path = ("Chapter 4 Special", "Section 449 Public Libraries")
    parents = [
        ("449", "449 Public Libraries: Libraries funded by the state."),
        ("449.2", "449.2 Scope"),
    ]
    assert s._with_parents(path, parents) == (
        "Chapter 4 Special",
        "Section 449 Public Libraries: Libraries funded by the state.",
        "449.2 Scope",
    )


def test_table_text_is_no_section_heading_and_checkbox_glyphs_are_dropped():
    pages = [
        page(
            70,
            [
                line("SECTION 1010—DOORS", bold="SECTION 1010—DOORS", x0=250, top=100),
                line("1010.1 General. Text.", bold="1010.1 General.", top=114),
                line("SECTION 716 Fire doors", bold="SECTION 716", size=8.5, top=128),
            ],
            chapter="Chapter 10 Means of Egress",
        )
    ]
    [only] = s._clauses(pages)
    assert only.heading_path[-1] == "Section 1010 Doors"
    assert s._GLYPH.match("\uf06f") and s._GLYPH.match("\u25a1") and not s._GLYPH.match("A")


def test_wrapped_section_title_and_division_contents():
    pages = [
        page(
            30,
            [
                line(
                    "DIVISION III – BUILDING FEATURES",
                    bold="DIVISION III – BUILDING FEATURES",
                    x0=200,
                    top=90,
                ),
                line(
                    "DIVISION III Table of Contents",
                    bold="DIVISION III Table of Contents",
                    x0=200,
                    top=100,
                ),
                line("1106A Site characteristics ..... 12", top=110, short=True),
                line(
                    "SECTION 1.10—HEALTH ACCESS AND",
                    bold="SECTION 1.10—HEALTH ACCESS AND",
                    x0=200,
                    top=120,
                ),
                line("INFORMATION OFFICE", bold="INFORMATION OFFICE", x0=220, top=132),
                line("1.10.1 Scope. Text.", bold="1.10.1 Scope.", top=146),
            ],
            chapter="Chapter 11A Housing Accessibility",
        )
    ]
    [only] = s._clauses(pages)  # the table of contents makes no chunk
    assert only.heading_path == (
        "Chapter 11A Housing Accessibility",
        "Division III Building Features",
        "Section 1.10 Health Access and Information Office",
    )


def test_state_regulation_quoted_in_an_appendix_is_its_own_section():
    quoted = line("1270.01 Definitions. The terms.", bold="1270.01 Definitions.")
    assert s._clause_heading(quoted, "H104") == ("1270.01", "Definitions", "The terms.")
    in_table = line("1270.01 Definitions", bold="1270.01 Definitions", size=8.5)
    assert s._clause_heading(in_table, "H104") is None


def test_agency_marker_before_section():
    match = s._SECTION_HEADING.match("[A] SECTION O101—GENERAL")
    assert (match["number"], match["title"]) == ("O101", "GENERAL")


def test_reserved_body_is_no_title_line_and_mixed_case_contents_is_dropped():
    pages = [
        page(
            36,
            [
                line("SECTION 4.103", bold="SECTION 4.103", x0=280, top=100),
                line("(RESERVED)", bold="(RESERVED)", x0=280, top=112, short=True),
                line("Division I Table of Contents", bold="Division I Table of Contents", top=126),
                line("Section 1101A Application", top=138, short=True),
                line("SECTION 4.106—SITE", bold="SECTION 4.106—SITE", x0=260, top=150),
                line("4.106.1 General. Text.", bold="4.106.1 General.", top=164),
            ],
            chapter="Chapter 4 Residential",
        )
    ]
    reserved, general = s._clauses(pages)
    assert (reserved.number, text_of(reserved.paragraphs[0])) == ("4.103", "(RESERVED)")
    assert general.number == "4.106.1"


def test_two_copies_of_a_line_printed_over_each_other_keep_one():
    original = chars("TABLE 506.2—AREA FACTOR", x0=72, top=45.5, font=BOLD, width=5.0)
    copy = chars("TABLE 506.2—AREA FACTOR", x0=74.5, top=46.8, font=BOLD, width=5.0)
    [grouped] = s._group_lines(original + copy[:-1])  # the copy is one char shorter
    assert s._line_text(grouped) == "TABLE 506.2—AREA FACTOR"
    side_by_side = chars("Left column text", x0=36) + chars("Right column txt", x0=300, top=101)
    [grouped] = s._group_lines(side_by_side)
    assert s._line_text(grouped) == "Left column text Right column txt"
    # regular and italic words of one line at slightly different heights, interleaved
    mixed = chars("aaaaaaaaaa ", x0=36) + chars("bbbbbbbbbb ", x0=91, top=100.8)
    mixed += chars("cccccccccc ", x0=146) + chars("dddddddddd", x0=201, top=100.8)
    [grouped] = s._group_lines(mixed)
    assert s._line_text(grouped) == "aaaaaaaaaa bbbbbbbbbb cccccccccc dddddddddd"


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
    assert max(c.tokens for c in chunks) <= 1024
    assert "202" in by_section  # the definitions
    assert by_section["101.4"].section_title == "Retroactivity"
    assert by_section["101.4"].citation.printed_page == "1-16"
    assert all("Copyright" not in c.text and "MATRIX" not in c.text for c in chunks)
