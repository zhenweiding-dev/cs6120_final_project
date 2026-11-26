"""Tests for the American Legal HTML parser, on small hand-made pages (no real code text)."""

import pytest

from sfcode.ingest.parsers import amlegal_html, common
from sfcode.manifest import ManifestRow

# a "[ ← ]" deletion marker as the export writes it
MARKER = (
    '<span class="Highlighter-1">[\n\t\t<span style="font-weight: bold;">←</span>\n\t\t]\n\t</span>'
)


def count_words(text):
    return len(text.split())


# count tokens as words, so the tests do not need the bge-m3 tokenizer
@pytest.fixture(autouse=True)
def one_token_per_word(monkeypatch):
    monkeypatch.setattr(amlegal_html, "count_tokens", count_words)
    monkeypatch.setattr(common, "count_tokens", count_words)


def record(number, classes, inner):
    """One record: ``<div id="rid-0-0-0-<number>" class="<classes>">``."""
    return f'<div class="{classes}" id="rid-0-0-0-{number}">{inner}</div>'


def bold(text):
    return f'<span style="font-weight: bold;">{text}</span>'


def make_row(source_path, file_id="G99.1"):
    return ManifestRow(
        source_path=source_path,
        group="G99",
        file_id=file_id,
        status="in_use",
        batch="1",
        format="amlegal_html",
        jurisdiction="SF",
        doc_type="code",
        doc_title="Sample Code",
        version="2025",
        citation_url_template="https://example.org/code/{rid}",
    )


def parse_page(tmp_path, records, name="sf_sample.html"):
    """Write the records as one HTML file and parse it."""
    path = tmp_path / name
    path.write_text("<html><body>" + "".join(records) + "</body></html>", encoding="utf-8")
    row = make_row(f"in_use/G99_sample/{name}")
    if name.startswith("AB-"):
        row = make_row(f"in_use/G99_sample/administrative_bulletins/{name}", "G99.7")
    return list(amlegal_html.parse(row, path))


def chunk_ids(chunks):
    ids = []
    for chunk in chunks:
        ids.append(chunk.chunk_id)
    return ids


def test_planning_code_section(tmp_path):
    interpretations = "(See Interpretations related to this Section.)"
    # a list of sections whose second row is not marked as one
    section_list = (
        '<div><table><tr><td><span class="ChapAn">Sec. 301.</span></td><td>Sample.</td></tr>'
        "<tr><td>Sec. 302.</td><td>Other.</td></tr></table></div>"
    )
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Article", "<h2>PREFACE TO THE SAMPLE CODE</h2>"),
            record(2, "rbox Normal-Level", "<div>Front matter text.</div>"),
            record(3, "rbox Article", "<h2>ARTICLE 3: SAMPLE PROCEDURES</h2>"),
            record(4, "rbox Normal-Level", section_list),
            record(5, "Section toc-destination rbox", "<h3>SEC. 301.  REVIEW IN RTO AREAS.</h3>"),
            record(6, "rbox Normal-Level", '<div class="EdNote">(See Interpretations.)</div>'),
            record(7, "rbox Normal-Level", "<div>   (a)   Purpose. A sample purpose.</div>"),
            record(8, "Section-NewOrd toc-destination rbox", "<h3>New Ordinance Notice</h3>"),
            record(9, "rbox Normal-Level", '<div class="NewOrdPubNote">Publisher note.</div>'),
            record(
                10,
                "rbox Normal-Level",
                '<div>(b) See Section <link class="Jump" to="x"/>136\n\t\t, as needed.</div>',
            ),
            record(11, "rbox Normal-Level", '<div class="History">(Added by Ord. 1-01)</div>'),
            record(12, "rbox Normal-Level", '<div class="History-Header">AMENDMENT HISTORY</div>'),
            record(13, "rbox Normal-Level", "<div>(Amended by Ord. 2-02, App. 1/1/02)</div>"),
            record(14, "rbox Normal-Level", f"<div>{interpretations}</div>"),
        ],
    )
    assert chunk_ids(chunks) == ["G99.1:301:0"]
    chunk = chunks[0]
    # "RTO" never appears in lowercase
    assert (chunk.section, chunk.section_title) == ("301", "Review in RTO Areas")
    assert chunk.heading_path == ("Article 3: Sample Procedures",)
    assert chunk.text == "(a) Purpose. A sample purpose.\n(b) See Section 136, as needed."
    assert chunk.citation.url == "https://example.org/code/0-0-0-5"
    assert (chunk.citation.pdf_page, chunk.citation.printed_page) == (None, None)
    assert (chunk.doc_title, chunk.labels, chunk.tokens) == ("Sample Code", (), 11)


def test_building_code_numbered_paragraphs(tmp_path):
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox level-Code", "<h1>SAMPLE CODE</h1>"),
            record(2, "Division toc-destination rbox", "<h4>PREFACE</h4>"),
            record(3, "rbox Normal-Level", '<div class="Explanation">Remarks are boxed.</div>'),
            record(4, "rbox Chapter", "<h2>Chapter 1 ADMINISTRATION</h2>"),
            record(5, "Section toc-destination rbox", "<h5>SECTION 101 – GENERAL</h5>"),
            record(
                6, "rbox Normal-Level", '<div class="Explanation">101.10  Revise as follows:</div>'
            ),
            record(
                7,
                "rbox Normal-Level",
                f"<div>{bold('101.10')} {MARKER} {bold('Equivalency.')}  A sample rule.</div>",
            ),
            record(8, "rbox Normal-Level", "<div>Sample list item</div>"),
            record(9, "rbox Normal-Level", f"<div>{bold('101.11')} {bold('Scope.')} Text.</div>"),
            # a numbered provision without a bold title is body text
            record(10, "rbox Normal-Level", "<div>101.11.1 To do a sample thing.</div>"),
            # a period after the number
            record(
                11, "rbox Normal-Level", f"<div>{bold('101.12.')} {bold('Purpose.')} Text.</div>"
            ),
        ],
    )
    assert chunk_ids(chunks) == ["G99.1:101.10:0", "G99.1:101.11:0", "G99.1:101.12:0"]
    assert chunks[2].section_title == "Purpose"
    first = chunks[0]
    assert first.section_title == "Equivalency (Revise as follows)"
    assert first.heading_path == ("Chapter 1 Administration", "Section 101 General")
    assert first.text == "[←] A sample rule.\nSample list item"
    assert first.citation.url == "https://example.org/code/0-0-0-7"
    assert chunks[1].text == "Text.\n101.11.1 To do a sample thing."


def test_parent_paragraph_is_in_heading_path_only_without_its_own_chunk(tmp_path):
    long_body = "It applies here. " * 7  # 21 words, enough for a chunk of its own
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 1A SAMPLE ADMINISTRATION</h2>"),
            record(2, "Section toc-destination rbox", "<h5>SECTION 101A – SAMPLE TITLE</h5>"),
            record(3, "rbox Normal-Level", f"<div>{bold('101A.4 Effective date.')} In 2026.</div>"),
            record(4, "rbox Normal-Level", f"<div>{bold('101A.4.1 Rule.')} It applies.</div>"),
            record(5, "rbox Normal-Level", f"<div>{bold('101A.5 Scope.')} {long_body}</div>"),
            record(6, "rbox Normal-Level", f"<div>{bold('101A.5.1 Rule.')} It applies.</div>"),
        ],
    )
    assert chunk_ids(chunks) == ["G99.1:101A.4.1:0", "G99.1:101A.5:0", "G99.1:101A.5.1:0"]
    # 101A.4 has no chunk: its heading and short text go into the heading_path
    assert chunks[0].heading_path == (
        "Chapter 1A Sample Administration",
        "Section 101A Sample Title",
        "101A.4 Effective date: In 2026.",
    )
    # 101A.5 has a chunk of its own
    assert chunks[2].heading_path == (
        "Chapter 1A Sample Administration",
        "Section 101A Sample Title",
    )


def test_parent_is_found_by_section_number(tmp_path):
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 1 SAMPLE ADMINISTRATION</h2>"),
            record(2, "Section toc-destination rbox", "<h5>SECTION 101 – GENERAL</h5>"),
            record(3, "rbox Normal-Level", f"<div>{bold('101.4 Appendices.')} [Reserved]</div>"),
            # 101.6 is not amended, so 101.6.1 comes right after 101.4
            record(4, "rbox Normal-Level", f"<div>{bold('101.6.1 Differences.')} A rule.</div>"),
            record(5, "rbox Article", "<h2>ARTICLE 3: SAMPLE PROCEDURES</h2>"),
            record(6, "Section toc-destination rbox", "<h3>SEC. 315.1. SAMPLE BONUS.</h3>"),
            record(7, "rbox Normal-Level", "<div>A sample bonus.</div>"),
            record(8, "rbox Normal-Level", "<div>SEC. 316. [REPEALED.]</div>"),
            record(9, "Subsection toc-destination rbox", "<h5>SEC. 316.1. [REPEALED.]</h5>"),
        ],
    )
    ids = ["G99.1:101.4:0", "G99.1:101.6.1:0", "G99.1:315.1:0", "G99.1:316.1:0"]
    assert chunk_ids(chunks) == ids
    assert chunks[1].heading_path == ("Chapter 1 Sample Administration", "Section 101 General")
    assert chunks[2].text == "A sample bonus."
    assert chunks[3].heading_path == ("Article 3: Sample Procedures", "Section 316 [Repealed.]")


def test_repealed_section_repeated_number_and_skipped_parts(tmp_path):
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Article", "<h2>ARTICLE 10: SAMPLE LANDMARKS</h2>"),
            record(2, "Section toc-destination rbox", "<h3>SEC. 102. DEFINITIONS.</h3>"),
            record(3, "rbox Normal-Level", "<div>In this sample, these words are defined.</div>"),
            record(4, "Subsection toc-destination rbox", "<h5>A</h5>"),  # a letter heading
            record(5, "rbox Normal-Level", "<div>Alpha. A sample term.</div>"),
            record(6, "Section toc-destination rbox", "<h3>SEC. 103. [REPEALED.]</h3>"),
            record(15, "level-Part toc-destination rbox", "<h3>APPENDICES TO ARTICLE 10</h3>"),
            record(16, "rbox Normal-Level", "<div>Appendix A First.</div>"),
            record(7, "Section toc-destination rbox", "<h3>APPENDIX A TO ARTICLE 10 - FIRST</h3>"),
            record(8, "Subsection toc-destination rbox", "<h5>SEC. 1. FINDINGS.</h5>"),
            record(9, "rbox Normal-Level", "<div>First sample findings.</div>"),
            record(10, "Section toc-destination rbox", "<h3>APPENDIX B TO ARTICLE 10 - OTHER</h3>"),
            record(11, "Subsection toc-destination rbox", "<h5>SEC. 1. FINDINGS.</h5>"),
            record(12, "rbox Normal-Level", "<div>Second sample findings.</div>"),
            record(13, "rbox Normal-Level", "<div>Editor’s Note:</div>"),
            record(14, "rbox Normal-Level", "<div>The note goes on here.</div>"),
            record(17, "rbox Normal-Level", "<div>SEC. 1.5 FORMER TERM.</div>"),
        ],
    )
    assert chunk_ids(chunks) == ["G99.1:102:0", "G99.1:103:0", "G99.1:1:0", "G99.1:1@0-0-0-11:0"]
    assert chunks[0].text == "In this sample, these words are defined.\nAlpha. A sample term."
    assert (chunks[1].section_title, chunks[1].text) == ("[Repealed.]", "[Repealed.]")
    assert chunks[3].heading_path == (
        "Article 10: Sample Landmarks",
        "Appendices to Article 10",
        "Appendix B to Article 10 Other",
    )
    assert chunks[3].text == "Second sample findings."


def test_chapter_with_its_own_text_is_named_with_the_word_chapter(tmp_path):
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 3 OCCUPANCY CLASSIFICATION</h2>"),
            record(2, "rbox Normal-Level", '<div class="Italics">No Sample Amendments</div>'),
        ],
    )
    assert chunk_ids(chunks) == ["G99.1:Chapter 3:0"]
    assert (chunks[0].section, chunks[0].section_title) == ("Chapter 3", "Occupancy Classification")


def test_state_code_note_keeps_its_name_in_capitals(tmp_path):
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 36 SAMPLE RESIDENTIAL CODE (CRC)</h2>"),
            record(
                2,
                "rbox Normal-Level",
                '<div><span class="Unchanged">(CRC) APPENDIX BB<br/>SMALL HOUSES</span></div>',
            ),
            record(3, "rbox Normal-Level", "<div>This code appendix is not adopted here</div>"),
        ],
    )
    assert chunk_ids(chunks) == ["G99.1:(CRC) APPENDIX BB:0"]
    chunk = chunks[0]
    assert (chunk.section, chunk.section_title) == ("(CRC) APPENDIX BB", "Small Houses")
    assert chunk.heading_path == ("Chapter 36 Sample Residential Code (CRC)",)
    assert chunk.text == "This code appendix is not adopted here"


def table_html(rows, header_copy=0):
    """A table with one ``<tr>`` per row; ``header_copy`` rows are copied for scrolling."""
    html_rows = []
    for row in rows:
        cells = ""
        for cell in row.split(" | "):
            cells += f"<td>{cell}</td>"
        html_rows.append(f"<tr>{cells}</tr>")
    body = "".join(html_rows)
    body = f'<div class="xsl-table xsl-table--body"><table><tbody>{body}</tbody></table></div>'
    if header_copy == 0:
        return f"<div>{body}</div>"
    copy = "".join(html_rows[:header_copy])
    copy = f'<div class="xsl-table xsl-table--header"><table><tbody>{copy}</tbody></table></div>'
    return f"<div><scrolltable>{copy}{body}</scrolltable></div>"


def test_table_rows_and_header_copy(tmp_path):
    rows = ["Value | Charge", "$1 to $500 |  | $10", "Editor’s Note: The charge was amended."]
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 1A SAMPLE ADMINISTRATION</h2>"),
            record(2, "Section toc-destination rbox", "<h5>SECTION 110A – CHARGE TABLES</h5>"),
            record(3, "SubSection toc-destination rbox", "<h5>TABLE 1A-A – PERMIT CHARGES</h5>"),
            record(4, "rbox Normal-Level", table_html(rows, 1)),
        ],
    )
    assert chunk_ids(chunks) == ["G99.1:TABLE 1A-A:0"]
    chunk = chunks[0]
    assert chunk.section_title == "Permit Charges"
    assert chunk.heading_path == ("Chapter 1A Sample Administration", "Section 110A Charge Tables")
    assert chunk.text == "Value | Charge\n$1 to $500 | $10"


def test_superscripts_and_subscripts(tmp_path):
    def styled(text, align):
        return f'<span style="vertical-align: {align};">{text}</span>'

    note = '<span class="Super">1</span>'
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 1A SAMPLE ADMINISTRATION</h2>"),
            record(
                2,
                "Section toc-destination rbox",
                f"<h5>SECTION 110A – ROOMS{styled('1', 'super')}</h5>",
            ),
            # a note mark outside a table points to a note the export leaves out
            record(
                3,
                "rbox Normal-Level",
                f"<div>Rooms are 4 m{styled('2', 'super')} at V{styled('s30', 'sub')}.{note}</div>",
            ),
            record(4, "rbox Normal-Level", table_html(["Use | Charge", f"Shop{note} | $10"])),
        ],
    )
    assert chunks[0].section_title == "Rooms"
    assert chunks[0].text == "Rooms are 4 m^2 at V_s30."
    assert chunks[1].text == "Use | Charge\nShop^1 | $10"


def test_long_table_repeats_caption_and_header(tmp_path):
    caption = table_html(["Table 110A. SAMPLE CHARGES"])
    header = ["Sample District", "Use | Charge"]
    first_rows = []
    for n in range(60):
        first_rows.append(f"Use A{n} | The charge for use A{n} is " + "ten dollars " * 8)
    first_rows[39] += "as follows:"  # the last row that would fit in the first chunk
    next_rows = []
    for n in range(10):
        next_rows.append(f"Use B{n} | The charge for use B{n} is twenty dollars")
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 1A SAMPLE ADMINISTRATION</h2>"),
            record(2, "Section toc-destination rbox", "<h5>SECTION 110A – CHARGE TABLES</h5>"),
            record(3, "rbox Normal-Level", "<div>The charges are as follows:</div>"),
            record(4, "rbox Normal-Level", caption + table_html(header + first_rows, 2)),
            # the same table goes on in the next record, with its header but no caption
            record(5, "rbox Normal-Level", table_html(["Use | Charge", *next_rows], 1)),
            record(6, "rbox Normal-Level", "<div>* Not listed below.</div>"),
            record(7, "rbox Normal-Level", "<div>(1) Sample note.</div>"),
            # the section's own item (3), not a note: the notes so far end at (1)
            record(8, "rbox Normal-Level", "<div>(3) Sample text after the table.</div>"),
        ],
    )
    texts = []
    lines = []
    for chunk in chunks:
        assert chunk.tokens <= 1024
        assert not chunk.text.endswith(":")
        texts.append(chunk.text)
        lines.extend(chunk.text.split("\n"))
    head = "Table 110A. SAMPLE CHARGES\nSample District\nUse | Charge\n"
    assert len(texts) == 4
    assert texts[0].startswith("The charges are as follows:\n" + head + "Use A0 |")
    assert texts[1].startswith(head)
    assert texts[2].startswith("Table 110A. SAMPLE CHARGES\nUse | Charge\nUse B0 |")
    assert texts[2].endswith(
        "Use B9 | The charge for use B9 is twenty dollars\n* Not listed below.\n(1) Sample note."
    )
    assert texts[3] == "(3) Sample text after the table."
    for row in first_rows + next_rows:
        assert lines.count(row.strip()) == 1  # no row is lost or cut


def test_rows_naming_the_floors_repeat_in_later_table_chunks(tmp_path):
    story = ["Uses | Controls by Story", "1st | 2nd | 3rd+"]
    uses = []
    for n in range(150):
        uses.append(f"Use {n} | § {n} | P | C | NP")
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 1A SAMPLE ADMINISTRATION</h2>"),
            record(2, "Section toc-destination rbox", "<h5>SECTION 110A – USE TABLES</h5>"),
            record(3, "rbox Normal-Level", table_html(["Use | § | Controls", *story, *uses], 1)),
        ],
    )
    assert len(chunks) == 2
    assert chunks[0].text.startswith("Use | § | Controls\n" + "\n".join(story) + "\nUse 0 |")
    assert chunks[1].text.startswith("Use | § | Controls\n" + "\n".join(story) + "\nUse ")
    assert chunks[1].tokens <= 1024


def test_caption_and_lead_ins_written_above_stay_with_the_table(tmp_path):
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 1A SAMPLE ADMINISTRATION</h2>"),
            record(2, "Section toc-destination rbox", "<h5>SECTION 110A – CHARGE TABLES</h5>"),
            record(3, "rbox Normal-Level", "<div>Sample text before the table.</div>"),
            record(4, "rbox Normal-Level", "<div>The rates are as follows:</div>"),
            record(5, "rbox Normal-Level", "<div>(1) Rates for each use:</div>"),
            record(6, "rbox Normal-Level", "<div>Table 2. Sample Rates</div>"),
            record(7, "rbox Normal-Level", table_html(["Rate | Value", "Low | 1", "High | 2"])),
        ],
    )
    assert chunk_ids(chunks) == ["G99.1:110A:0", "G99.1:110A:1"]
    assert chunks[0].text == "Sample text before the table."
    assert chunks[1].text == (
        "The rates are as follows:\n(1) Rates for each use:\n"
        "Table 2. Sample Rates\nRate | Value\nLow | 1\nHigh | 2"
    )


def test_lead_in_ending_with_a_colon_stays_with_what_follows(tmp_path):
    filler = "Sample words " * 507  # 1014 words: the lead-in alone would still fit
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 1A SAMPLE ADMINISTRATION</h2>"),
            record(2, "Section toc-destination rbox", "<h5>SECTION 110A – SAMPLE RULES</h5>"),
            record(3, "rbox Normal-Level", f"<div>{filler}</div>"),
            record(4, "rbox Normal-Level", "<div>The rules are as follows:</div>"),
            record(
                5, "rbox Normal-Level", "<div>(1) A sample rule that follows the lead-in.</div>"
            ),
        ],
    )
    assert chunk_ids(chunks) == ["G99.1:110A:0", "G99.1:110A:1"]
    assert chunks[0].text == filler.strip()
    assert (
        chunks[1].text == "The rules are as follows:\n(1) A sample rule that follows the lead-in."
    )


def test_definitions_one_per_chunk_with_the_term_in_heading_path(tmp_path):
    lead_term = bold("STANDPIPE SYSTEM, CLASSES OF.") + " Classes are as follows:"
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 2 DEFINITIONS</h2>"),
            record(2, "Section toc-destination rbox", "<h5>SECTION 202 – DEFINITIONS</h5>"),
            record(3, "rbox Normal-Level", "<div>The following terms are defined:</div>"),
            record(4, "rbox Normal-Level", f"<div>{bold('Accessory Use.')} A minor use.</div>"),
            # quotes in a section of bold terms are part of a term
            record(5, "rbox Normal-Level", '<div>(a) "Guests" shall mean persons who stay.</div>'),
            record(6, "rbox Normal-Level", f"<div>{lead_term}</div>"),
            record(7, "rbox Normal-Level", f"<div>{bold('Class I system.')} A hose system.</div>"),
            record(8, "Section toc-destination rbox", "<h5>SECTION 203 – SAMPLE DEFINITIONS</h5>"),
            record(9, "rbox Normal-Level", "<div>“Affordable Price.” A price to pay.</div>"),
            record(10, "rbox Normal-Level", "<div>(a) “Approval period” shall mean a year.</div>"),
            # definitions followed by other rules: no chunk per term
            record(
                11, "Section toc-destination rbox", "<h5>SECTION 204 – DEFINITIONS AND RULES</h5>"
            ),
            record(12, "rbox Normal-Level", "<div>“Attended Facility.” A place with staff.</div>"),
            record(13, "rbox Normal-Level", "<div>(b) Rules. Each space shall be lit.</div>"),
        ],
    )
    assert chunk_ids(chunks) == [
        "G99.1:202:0",
        "G99.1:202:1",
        "G99.1:203:0",
        "G99.1:203:1",
        "G99.1:204:0",
    ]
    terms = []
    for chunk in chunks:
        terms.append(chunk.heading_path[1:])
    assert terms == [
        ("Accessory Use",),
        ("STANDPIPE SYSTEM, CLASSES OF",),
        ("Affordable Price",),
        ("Approval period",),
        (),
    ]
    assert chunks[0].text == (
        "The following terms are defined:\n"
        "Accessory Use. A minor use.\n"
        '(a) "Guests" shall mean persons who stay.'
    )
    assert chunks[1].text == (
        "STANDPIPE SYSTEM, CLASSES OF. Classes are as follows:\nClass I system. A hose system."
    )
    assert chunks[1].citation.url == "https://example.org/code/0-0-0-6"
    assert chunks[3].citation.url == "https://example.org/code/0-0-0-10"
    assert (
        chunks[4].text
        == "“Attended Facility.” A place with staff.\n(b) Rules. Each space shall be lit."
    )


def test_explanation_at_the_end_of_a_section_stays_with_it(tmp_path):
    chunks = parse_page(
        tmp_path,
        [
            record(1, "rbox Chapter", "<h2>Chapter 2 SAMPLE GRADING</h2>"),
            record(2, "SubSection toc-destination rbox", "<h5>SECTION J106 – EXCAVATIONS</h5>"),
            record(
                3,
                "rbox Normal-Level",
                f'<div class="Explanation">J106.1 Delete all exceptions.{MARKER}</div>',
            ),
            record(4, "SubSection toc-destination rbox", "<h5>SECTION J109 – DRAINAGE</h5>"),
            record(5, "rbox Normal-Level", "<div>Sample drainage text.</div>"),
        ],
    )
    assert chunk_ids(chunks) == ["G99.1:J106:0", "G99.1:J109:0"]
    assert chunks[0].section_title == "Excavations (J106.1 Delete all exceptions)"
    assert chunks[0].text == chunks[0].section_title  # no body: the title is the text
    assert chunks[1].section_title == "Drainage"


def test_bulletin(tmp_path):
    header = (
        '<div class="xsl-table"><table><tbody>'
        "<tr><td><div><span>NO. AB-999   :</span></div></td><td><div> </div></td></tr>"
        "<tr><td>DATE   :</td><td>January 1, 2000</td></tr>"
        "<tr><td>SUBJECT   :</td><td>Sample Subject</td></tr>"
        "<tr><td>TITLE   :</td><td>Sample Bulletin</td></tr>"
        "<tr><td>PURPOSE   :</td><td><div>The purpose is a test.</div><div>It has two parts.</div>"
        "</td></tr></tbody></table></div>"
    )
    chunks = parse_page(
        tmp_path,
        [
            record(1, "Section toc-destination rbox", "<h5>AB-999 Sample Bulletin</h5>"),
            record(2, "rbox Normal-Level", f"<div>{header}</div>"),
            record(3, "rbox Normal-Level", "<div>Sample procedure</div>"),
            record(4, "rbox Normal-Level", "<div>1. A sample step.</div>"),
            record(5, "rbox Normal-Level", "<div>Originally signed by:</div>"),
            record(6, "rbox Normal-Level", "<div>Sample Person, Director</div>"),
            record(7, "rbox Normal-Level", '<div class="Data">Attachment A : Sample Form</div>'),
        ],
        name="AB-999.html",
    )
    assert chunk_ids(chunks) == ["G99.7:AB-999:0"]
    chunk = chunks[0]
    assert (chunk.section, chunk.section_title) == (None, None)
    assert chunk.heading_path == ("Administrative Bulletins",)
    assert chunk.text == (
        "SUBJECT: Sample Subject\n"
        "PURPOSE: The purpose is a test. It has two parts.\n"
        "Sample procedure\n"
        "1. A sample step."
    )
    assert chunk.citation.url == "https://example.org/code/0-0-0-1"


def test_bulletin_sections_under_headings_in_capitals(tmp_path):
    chunks = parse_page(
        tmp_path,
        [
            record(1, "Section toc-destination rbox", "<h5>AB-999 Sample Bulletin</h5>"),
            record(2, "rbox Normal-Level", "<div>Sample introduction.</div>"),
            record(3, "rbox Normal-Level", "<div>CONTENTS</div>"),
            record(4, "rbox Normal-Level", "<div>1) Sample Scope</div>"),
            record(5, "rbox Normal-Level", "<div>1) SAMPLE SCOPE</div>"),
            record(6, "rbox Normal-Level", "<div>A project shall meet the first condition</div>"),
            record(7, "rbox Normal-Level", "<div>AND</div>"),
            record(8, "rbox Normal-Level", "<div>the second condition.</div>"),
            record(9, "rbox Normal-Level", "<div>7/1/2026 (S-2) Page 999-1</div>"),
            record(10, "rbox Normal-Level", "<div>AB-999 2025 SAN FRANCISCO BUILDING CODE</div>"),
            record(11, "rbox Normal-Level", "<div>FEES:</div>"),
            record(12, "rbox Normal-Level", "<div>Fees are charged by the hour.</div>"),
        ],
        name="AB-999.html",
    )
    assert chunk_ids(chunks) == ["G99.7:AB-999:0", "G99.7:AB-999:1", "G99.7:AB-999:2"]
    assert chunks[0].heading_path == ("Administrative Bulletins",)
    assert chunks[0].text == "Sample introduction."
    assert chunks[1].heading_path == ("Administrative Bulletins", "1) Sample Scope")
    assert chunks[1].text == "A project shall meet the first condition\nAND\nthe second condition."
    assert chunks[1].citation.url == "https://example.org/code/0-0-0-5"
    assert chunks[2].heading_path == ("Administrative Bulletins", "Fees")
    assert chunks[2].text == "Fees are charged by the hour."
    assert chunks[2].citation.url == "https://example.org/code/0-0-0-11"
