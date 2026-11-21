"""Parser for the 2025 California Energy Code PDFs (``format = energy_code_pdf``).

Files: ``CEC-400-2025-010-F.pdf`` (main volume) and ``CEC-400-2025-010-AP.pdf`` (reference
appendices), G08. Only the text between the running header rule and the footer rule is read.

Main volume (pages 17-641 and 643-659):

- ``SUBCHAPTER 7 …`` and ``ARTICLE 1 …`` (bold, 18 pt) go first in ``heading_path``.
- ``SECTION 150.0 – …``, ``10-103 – …`` and ``APPENDIX 1-A`` (bold, 14 pt) are sections; each
  ``(c) Wall insulation.`` with a bold title is a section ``150.0(c)`` of its own.
- ``printed_page`` is the PDF page minus 16.

Appendix volume (pages 10-624 without the two contents lists): sections and their titles
come from the PDF bookmarks (``JA4.1.2.1``). Some printed page numbers are wrong, so
``printed_page`` is ``None``.

Both volumes:

- A parent section whose own text is under 20 tokens is no chunk: its heading and that
  text go into the ``heading_path`` of its subsections.
- Items in a section (``1.``, ``A.``, ``i.``, ``a.``) are numbered by marker style and
  indentation, three levels deep at most (``180.2(b)1Ai``). Chunks hold whole items where
  they fit and add the items they start in to ``heading_path`` (``150.0(m)13 Space …``).
- An exception is placed at the item it cites; lists under a table or inside an exception
  belong to it.
- Tables become one line per row with cells joined by `` | `` and are chunks of their own;
  a split table repeats its caption and header row. A table right after the item citing it
  stays with that item, other tables go to their section.
- Each definition is a chunk named by its term. Terms indented under a lead-in ending with
  a colon (``Museum Areas include the following:``) stay with it, so no chunk ends on it.
- Sub- and superscripts are written ``CO_2`` and ``ft^2``; six drawn equations are written
  out by hand. A hyphen at a line end stays when the volume writes the pair with one.
- Dropped: dot-leader contents lines, figure captions, the text inside figures and the
  ``NOTE: Authority:`` paragraph that ends each section.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from operator import attrgetter
from pathlib import Path

import pdfplumber
from pdfminer.pdftypes import resolve1
from pdfplumber.page import Page
from pdfplumber.table import Table

from sfcode.ingest.parsers.common import (
    ChunkIdMaker,
    HyphenCounts,
    count_hyphens,
    fill_url,
    fix_section_spaces,
    manifest_fields,
    paragraph_text,
    part_pages,
    split_long,
)
from sfcode.ingest.tokens import count_tokens
from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk, Citation

# pages read in each volume: (first, last) ranges
_CONTENT_PAGES = {
    "CEC-400-2025-010-F.pdf": ((17, 641), (643, 659)),
    "CEC-400-2025-010-AP.pdf": ((10, 286), (289, 464), (468, 624)),
}
# equations drawn as pictures or stacked fractions come out garbled, so these were written out
# from the page images (242, 507 and 518 are one equation); (file, page): (top from, top to,
# text), and the lines in that band are replaced, except the "Where:" that starts the terms
_EQUATIONS = {
    ("CEC-400-2025-010-F.pdf", 170): (
        90, 126,
        "I. Langelier Saturation Index = 10^((-1/2.038895) × [Log(M×0.9×1.219) − "
        "0.061105×Log(C×0.8) + 0.55×Log(H×M) + 0.0050325×T − 5.95])",
    ),
    ("CEC-400-2025-010-F.pdf", 242): (75, 107, "T = PR[(1 + t/PR)^(K/k) − 1]"),
    ("CEC-400-2025-010-F.pdf", 319): (95, 124, "FPA_adj = (Q_comp / Q_sys) × FPA_comp"),
    ("CEC-400-2025-010-F.pdf", 563): (579, 606, "FPA_adj = (Q_comp / Q_sys) × FPA_comp"),
    ("CEC-400-2025-010-F.pdf", 507): (520, 565, "T = PR[(1 + t/PR)^(K/k) − 1]"),
    ("CEC-400-2025-010-F.pdf", 518): (484, 528, "T = PR[(1 + t/PR)^(K/k) − 1]"),
}  # fmt: skip
_PRINTED_OFFSET = 16  # main volume: printed page = PDF page - 16
_TOP_BAND = 0.12  # the header rule is in the top 12% of the page
_BOTTOM_BAND = 0.8  # the footer rule is in the bottom 20%
_PARAGRAPH_GAP = 6.5  # lines of a paragraph are 2 to 5 points apart, paragraphs 7 or more
_HEADING_ONLY_TOKENS = 20  # a section with less text than this and subsections is no chunk
_LIMIT = 1024  # tokens per chunk, the default of split_long
_FIGURE_HEIGHT = 100  # points: a figure's frame is taller than this
_WHITE = 0.99  # a colour component this light is white
_HIDDEN_SIZE = 3  # points: smaller text is invisible on the page
_SHIFT = 2  # points a same-size letter sits off its word's first letter to be a script
_SCRIPT_REACH = 8  # points: a line of scripts is this close to the line it belongs to
_SCRIPT_RATIO = 0.8  # letters smaller than this share of the line's size are scripts
_WORD_GAP = 1.5  # points between letters that start a new word (page 453 spaces words 1.8 apart)
_SCRIPT_GAP = 2  # the same inside a run of scripts, whose commas sit closer: "T_condenser,db"
_INDENT_STEP = 18  # each level is indented 18 points more
_INDENT_SLACK = 4  # points: lines of one level start within this of each other
_MAX_LEVELS = 3  # item levels used to split and to name a chunk's place: "180.2(b)2Ai"
_TOP_SIZE = 16  # subchapter, article and appendix titles: 18 pt
_SECTION_SIZE = 13.5  # main volume sections: 14 pt

# "SECTION 150.0 – MANDATORY …", "Section 160.1 – Mandatory …", "SECTION 120.0— GENERAL"
_SECTION = re.compile(r"^(?:SECTION|Section) (?P<number>\d{3}\.\d+)\s*[–—-]\s*(?P<title>.+)$")
# "10-103 – PERMIT, …", "10-103.3 Administrative Procedures …"
_ARTICLE_SECTION = re.compile(r"^(?P<number>10-1\d\d(?:\.\d)?)\s*[–—-]?\s*(?P<title>.+)$")
# "APPENDIX 1-A STANDARDS AND DOCUMENTS REFERENCED IN THE ENERGY CODE"
_MAIN_APPENDIX = re.compile(r"^APPENDIX (?P<number>1-[AB])\s*(?P<title>.*)$")
# "(c) " before a bold title
_LETTER = re.compile(r"^\((?P<letter>[a-z]{1,2})\)(?: |(?=[A-Z]))")  # page 327: "(e)Economizers."
_SUBSECTION_LETTER = re.compile(r"\((?P<letter>[a-z]{1,2})\)$")  # "150.0(c)" -> "c"
# "JA4.1.2.1 Determining R-value …", "NA 7.5.6 …"
_NUMBERED = re.compile(r"^(?P<number>(?:JA|RA|NA) ?\d+(?:\.\d+)+)\.?\s+(?P<title>.+)$")
# "Appendix JA4 – U-factor, C-factor, and Thermal Mass Data" in the bookmarks
_APPENDIX_MARK = re.compile(
    r"^APPENDIX\s+(?P<number>(?:JA|RA|NA) ?\d+)\s*[–—-]\s*(?P<title>.+)$", re.IGNORECASE
)
# a line that starts a new paragraph even without a gap: list items, exceptions, notes,
# equations. Not "Table …": a line can wrap there ("as shown in" / "Table 150.1-A; and"), so
# a caption is told by the table rows right under it (_is_caption)
_ITEM = re.compile(
    r"^(?:\([a-z]{1,2}\) |\d{1,2}\. |[A-Z]\. |[a-z]\. |[ivx]{1,5}\. |[IVX]{1,4}\. "
    r"|Exceptions? |EXCEPTIONS? |NOTE|Note: |EQUATION )"
)
_EXCEPTION = ("Exception", "EXCEPTION")  # page 400 prints "EXCEPTION 1 to Section 141.1(b)1"
# an item marker: "(c) ", "1. ", "A. ", "ii. ", "b. ", "IV. " (the levels of Title 24, in order);
# page 288 prints "a) Each fan" without the opening parenthesis
_MARKER = re.compile(
    r"^(?:\(?(?P<paren>[a-z]{1,2})\)(?=\s|[A-Z])|(?P<digit>\d{1,2})\.|(?P<upper>[A-Z]{1,4})\.|(?P<lower>[a-z]{1,4})\.)\s?"
)
_NUMERALS = "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv"
# enumerate(..., start=1) numbers them from 1: {"i": 1, "ii": 2, …, "xv": 15}
_ROMAN = {numeral: value for value, numeral in enumerate(_NUMERALS.split(), start=1)}
_DOT_LEADER = re.compile(r"\.{5,}")  # contents lines: "JA4.1 Scope and Purpose ......"
_FIGURE = re.compile(r"^(?:FIGURE|Figure) \d")
# lines under a table that are its notes: "Notes:", "Footnotes to Table 180.2-D:",
# "1 Direct expansion: …" (a superscript note number), "* Not applicable …"
_NOTE_LINE = re.compile(r"^(?:Notes?\b|Footnotes?\b|\*|\d{1,2} [A-Z])")
# "TABLE 110.2-I Heat Pump …" -> "110.2-I"; "Table 3-1 – LSC …" -> "3-1"
_TABLE_ID = re.compile(
    r"^(?:\(?CONTINUED\)?:?\s*)?TABLE\s+([0-9A-Z]+[\w.\-]*?)(?=[\s–—:]|$)", re.IGNORECASE
)  # page 189 prints "(CONTINUED) TABLE 110.2-J …"
# "in Table 110.2-A-1", "Tables 170.2-B or 170.2-C" (only the first of a list is caught)
_CITED_TABLE = re.compile(r"\bTables?\s+([0-9A-Z]+[\w.\-]*[0-9A-Z])", re.IGNORECASE)
# equations and their lists of terms: "EQUATION 140.3-A …", "Where:", "Q_comp = The airflow …"
_EQUATION_LINE = re.compile(r"^(?:EQUATION|Equation|Where\b|WHERE\b|\S{1,25}\s*[=≥≤] )")
# what follows a defined term: " is …", " (c.i.) is …", " means …"
_DEFINES = re.compile(r"^\s*(?:\([^)]*\)\s*)?(?:is|are|means|refers to|has)\b")
_FOOTNOTE_REF = re.compile(r"(?<=[a-z])(?:\d[A-Z])+$")  # left in bookmark titles: "Tests2F2F"
_CAPTION_REACH = 4  # paragraphs: a caption printed above its table's notes is this close
_SHORT_TITLE = 60  # characters: longer bookmark titles are the first sentence of the text
# "Exception 2 to Section 120.3(a)2:"; "Exception 1 to Sections 120.2(e)1, 2, 3:" names more
_CITED_SECTION = re.compile(
    r"^Exceptions? (?:\d+ )?to Sections? (?P<number>[0-9A-Z][\w.\-()]*?)"
    r"(?P<more>,| and| through)?[:,]?\s",
    re.IGNORECASE,
)
_EQUATION_HEADS = ("EQUATION", "Equation", "Where", "WHERE")
# a page ending mid-sentence: "… employee of the", "… ECC-", "… required by 42", "… Standards,"
_OPEN_END = re.compile(r"[A-Za-z0-9,/(\-–]$")
# "… from Equation 150.0-C or" / "Equation 150.0-D." on the next page (421): a reference
_EQUATION_REF = re.compile(r"^Equation \S+[.,;]$")
_LABELS = ("Figure ", "Equation ")  # one-line labels of figures and equations end without a period
_BLANK_PAGE = "(This page intentionally left blank"
_CAPTION = re.compile(r"^(?:\(?CONTINUED\)?:?\s*)?TABLE ", re.IGNORECASE)  # "Table 110.2-A-1 …"
_AUTHORITY = "NOTE: AUTHORITY"  # "NOTE: Authority: …" and "Note: Authority cited: …"
# declaration forms: their tables are blank fields ("Name/Title (please print) | Signature")
_BLANK_FORMS = ("JA6.3.4", "JA18.5")


@dataclass
class _Line:
    text: str
    page: int
    top: float
    bottom: float
    size: float
    bold: str  # the bold run at the start of the line, after any "(c) " or "1. " marker
    all_bold: bool
    row: bool = False  # a table row, its cells joined by " | "
    table: int = 0  # which table a row belongs to: page * 100 + its place on the page
    x0: float = 0  # left edge of the line
    italic: bool = False  # every letter italic: table captions are set in italics


@dataclass
class _Paragraph:
    text: str
    page: int
    table: int = 0  # 0 for text, else the table of this row
    bold: str = ""  # the bold title after an item marker: "Certificate of Compliance."
    x0: float = 0  # left edge of its first line
    note: bool = False  # a note under a table ("a. The size category is …", "Notes:")
    up: bool = False  # printed further left than its subsection's "(c)": the section's own text
    term: str = ""  # the term a definition starts with: "ATTIC"
    parents: tuple[str, ...] = ()  # the lead-ins it is listed under: ("Museum Areas include …",)
    caption: bool = False  # a table's caption, numbered or not
    # the items this paragraph is in, outermost first: (("180.2(b)1", "Title"), ("180.2(b)1A", ""))
    items: tuple[tuple[str, str], ...] = ()


@dataclass
class _Mark:
    """A heading taken from the PDF bookmarks of the appendix volume."""

    number: str  # "JA4" or "JA4.1.2.1"
    title: str
    heading: str  # the bookmark text: "Appendix JA4 – U-factor, …", "JA4.1 Scope and Purpose"


@dataclass
class _Section:
    number: str  # "150.0", "150.0(c)", "JA4.1.2.1"
    title: str
    page: int
    heading_path: tuple[str, ...]
    heading: str  # the heading as printed, for the heading_path of subsections
    paragraphs: list[_Paragraph] = field(default_factory=list)
    parent: bool = False  # has subsections; a short text then goes into heading_path only
    x0: float = 0  # left edge of the "(c)" line of a main volume subsection


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one Energy Code PDF in document order."""
    main = path.name == "CEC-400-2025-010-F.pdf"
    with pdfplumber.open(path) as pdf:
        lines = _read_pages(pdf, _CONTENT_PAGES[path.name], path.name)
        marks = {} if main else _bookmarks(pdf)
    # how the whole volume spells each hyphenated pair, to mend words broken at line ends
    counts = count_hyphens("\n".join(line.text for line in lines if not line.row))
    if main:
        sections = _main_sections(lines, counts)
    else:
        sections = _appendix_sections(lines, marks, counts)
    grid = {} if main else _grid(lines)
    yield from _chunks(row, sections, main, grid)


def _read_pages(
    pdf: pdfplumber.PDF, ranges: Sequence[tuple[int, int]], name: str = ""
) -> list[_Line]:
    """Read the body lines and table rows of the content pages, in reading order."""
    lines = []
    for first, last in ranges:
        for number in range(first, last + 1):
            page = _body(pdf.pages[number - 1])
            page_lines = _page_lines(page, number)
            equation = _EQUATIONS.get((name, number))
            if equation is not None:
                page_lines = _with_equation(page_lines, *equation)
            lines.extend(page_lines)
    return lines


def _with_equation(lines: list[_Line], top: float, bottom: float, text: str) -> list[_Line]:
    """Replace the garbled lines of a drawn equation with its written-out ``text``."""
    kept = []
    first = None
    for line in lines:
        inside = top <= line.top <= bottom and not line.row
        if inside and not line.text.startswith("Where"):
            first = first or line
            continue
        kept.append(line)
    if first is not None:
        kept.append(replace(first, text=text, bold="", all_bold=False))
        kept.sort(key=attrgetter("top"))
    return kept


def _body(page: Page) -> Page:
    """Crop a page to the text between the header rule and the footer rule."""
    x0, top, x1, bottom = page.bbox
    rules = []
    for edge in page.edges:
        if edge["orientation"] == "h" and edge["x1"] - edge["x0"] > 0.5 * page.width:
            rules.append(edge["top"])
    upper = [y for y in rules if y < top + _TOP_BAND * page.height]
    lower = [y for y in rules if y > top + _BOTTOM_BAND * page.height]
    # one page has text but no rules: cut at the same share of the page
    body_top = min(upper) if upper else top + 0.07 * page.height
    body_bottom = max(lower) if lower else top + 0.9 * page.height
    # within_bbox, not crop: header letters reach a little below the rule (36.6 vs 36.5)
    return page.within_bbox((x0, body_top, x1, body_bottom))


def _page_lines(page: Page, number: int) -> list[_Line]:
    """Read one page: each table row becomes one line; other lines outside tables as they are."""
    tables = []
    rows_of = []
    for table in page.find_tables():
        rows = table.extract()
        if _white_boxes(page, table):
            continue  # text on white boxes, not a table (pages 510, 518, 619)
        if _has_columns(rows):  # a box around one paragraph is found as a one-column table
            tables.append(table)
            rows_of.append(rows)
    lines = []
    for place, (table, rows) in enumerate(zip(tables, rows_of, strict=True), start=1):
        top = table.bbox[1]
        for row_cells, cells in zip(table.rows, rows, strict=True):
            texts = []
            for box, cell in zip(row_cells.cells, cells, strict=True):
                if cell:
                    text = " ".join(cell.split())
                    if box is not None and _sideways(page, box):
                        text = text[::-1]  # a vertical header is read backwards: "edutitaL"
                    elif box is not None:
                        text = _cell_text(page, box, text)
                    texts.append(text)
            if texts:
                row = _Line(" | ".join(texts), number, top, top, 0, "", False, row=True)
                row.table = number * 100 + place
                lines.append(row)
    for line in _text_lines(page):
        text = line["text"].strip()
        if not text or _in_a_table(line, tables) or _DOT_LEADER.search(text):
            continue
        chars = line["chars"]
        size = chars[0]["size"]
        if size < _HIDDEN_SIZE:
            continue  # 1-point text nobody can read: the "2F" footnote reference on page 548
        bold, all_bold = _bold_run(text, chars)
        italic = all("Italic" in char["fontname"] for char in chars if not char["text"].isspace())
        text = _with_scripts(chars, text)
        top, bottom, x0 = line["top"], line["bottom"], line["x0"]
        lines.append(_Line(text, number, top, bottom, size, bold, all_bold, x0=x0, italic=italic))
    lines = _without_figure_text(page, lines)
    lines.sort(key=attrgetter("top"))  # stable: the rows of a table keep their order
    return lines


def _without_figure_text(page: Page, lines: list[_Line]) -> list[_Line]:
    """Drop the words drawn inside a figure's frame and the caption's subtitle.

    The figure is the large box printed above a "FIGURE …" caption (the climate zone map,
    page 163); its labels are words in the text layer. Captions are dropped later with the
    other figure captions. Other figures are pictures with no words in the text layer.
    """
    captions = [line for line in lines if not line.row and _FIGURE.match(line.text)]
    if not captions:
        return lines
    frames = []
    for rect in page.rects:
        large = rect["width"] > 0.5 * page.width and rect["height"] > _FIGURE_HEIGHT
        if large and rect["bottom"] <= captions[0].top:
            frames.append(rect)
    if not frames:
        return lines
    frame = max(frames, key=lambda rect: rect["width"] * rect["height"])  # lambda: area
    caption = captions[0]
    kept = []
    for line in lines:
        inside = frame["top"] <= line.top and line.bottom <= frame["bottom"] and not line.row
        # the caption's subtitle: "Climate Zones for Residential and Nonresidential Occupancies"
        subtitle = caption.top < line.top <= caption.bottom + _PARAGRAPH_GAP + line.size
        if not inside and not subtitle:
            kept.append(line)
    return kept


def _with_scripts(chars: Sequence[dict], text: str) -> str:
    """Mark subscripts and superscripts: ``kW_PVdc``, ``ft^2``, ``AFUE^10``.

    Letters 20% or more smaller than the line's own size are scripts: centred below the
    line's middle a subscript, above it a superscript (a subscript's bottom is barely below
    the baseline, so the middle tells them apart). Lines without them keep ``text``.
    """
    sizes = [char["size"] for char in chars if not char["text"].isspace()]
    if not sizes:
        return text
    size = max(sizes, key=sizes.count)  # the line's own size: the most common one
    if min(sizes) >= _SCRIPT_RATIO * size:
        if _EQUATION_LINE.match(text) and not text.startswith(_EQUATION_HEADS):
            return _shifted_scripts(chars)  # "Qtot = 0.03Afloor": same size, only lowered
        return text
    middles = []
    for char in chars:
        if char["size"] == size:
            middles.append((char["top"] + char["bottom"]) / 2)
    middle = sorted(middles)[len(middles) // 2]
    out = []
    mark = ""  # the mark of the script run being written: "", "_" or "^"
    previous = None
    based = False  # a full-size letter came before
    for char in sorted(chars, key=lambda char: char["x0"]):  # lambda: sort by left edge
        if char["text"].isspace():
            continue
        small = char["size"] < _SCRIPT_RATIO * size
        lower = (char["top"] + char["bottom"]) / 2 > middle
        here = ("_" if lower else "^") if small else ""
        if here == "_" and not based:
            here = ""  # a subscript needs a letter before it: page 518 prints "2." in 8 points
        based = based or not small
        gap = char["x0"] - previous["x1"] if previous is not None else 0
        if here == mark and gap > (_SCRIPT_GAP if here else _WORD_GAP):
            out.append(" ")
        if here and here != mark:
            out.append(here)
        elif not here and mark and gap > _WORD_GAP:
            out.append(" ")
        out.append(char["text"])
        mark = here
        previous = char
    return "".join(out)


def _text_lines(page: Page) -> list[dict]:
    """Read the text lines of a page, with each line of scripts put back into its own line.

    A subscript printed 3-5 points lower ("PVdc" of "kW_PVdc") comes out as a line of its
    own. A line made only of small letters goes into the full-size line next to it that it
    overlaps; a wider line tolerance would instead join 110 / 258 pairs of real lines.
    """
    lines = page.extract_text_lines(x_tolerance=_WORD_GAP)
    sizes = []
    for line in lines:
        letters = [char["size"] for char in line["chars"] if not char["text"].isspace()]
        sizes.append(max(letters, key=letters.count) if letters else 0)
    kept = [True] * len(lines)
    for index, line in enumerate(lines):
        best = None
        for other, target in enumerate(lines):
            if other == index or not kept[other] or sizes[index] >= _SCRIPT_RATIO * sizes[other]:
                continue
            near = abs(line["top"] - target["top"]) <= _SCRIPT_REACH
            beside = line["x0"] < target["x1"] and line["x1"] > target["x0"]
            if near and beside and (best is None or abs(line["top"] - target["top"]) < best[0]):
                best = (abs(line["top"] - target["top"]), other)
        if best is not None:
            lines[best[1]]["chars"] = lines[best[1]]["chars"] + line["chars"]
            kept[index] = False
    out = []
    for index, line in enumerate(lines):
        if kept[index]:
            out.append(line)
    return out


def _shifted_scripts(chars: Sequence[dict]) -> str:
    """Mark scripts of an equation line that are lowered or raised but not smaller.

    Page 478 prints "Q tot" with "tot" in the same 12 points, 2.5 lower. Within one word, a
    letter 2 or more points below the word's first letter is a subscript, above it a
    superscript ("Q_tot", "A_floor", "ft^2"). Only equation lines and their lists of terms
    are read this way: in running text a word's first letter is not a reliable baseline.
    """
    out = []
    first = 0.0  # middle of the current word's first letter
    mark = ""
    previous = None
    for char in sorted(chars, key=lambda char: char["x0"]):  # lambda: sort by left edge
        if char["text"].isspace():
            continue
        middle = (char["top"] + char["bottom"]) / 2
        if previous is None or char["x0"] - previous["x1"] > _WORD_GAP:
            if previous is not None:
                out.append(" ")
            first = middle
            mark = ""
        else:
            shift = middle - first
            here = "_" if shift >= _SHIFT else "^" if shift <= -_SHIFT else ""
            if here and here != mark:
                out.append(here)
            mark = here
        out.append(char["text"])
        previous = char
    return "".join(out)


def _cell_text(page: Page, box: tuple[float, float, float, float], text: str) -> str:
    """Re-read a table cell whose letters include scripts, line by line; else keep ``text``."""
    cell = page.within_bbox(box)
    texts = []
    for line in _text_lines(cell):
        texts.append(_with_scripts(line["chars"], line["text"]))
    joined = " ".join(" ".join(texts).split())
    return joined or text


def _sideways(page: Page, box: tuple[float, float, float, float]) -> bool:
    """Whether most letters in a table cell are turned on their side (JA2 column headers)."""
    chars = page.within_bbox(box).chars
    turned = 0
    for char in chars:
        if not char["upright"]:
            turned += 1
    return turned > len(chars) / 2


def _white_boxes(page: Page, table: Table) -> bool:
    """Whether a found table's lines are all edges of white boxes, so nothing is drawn.

    Three "tables" (page 510 "d. Ductwork and plenums | with pressure class ratings | …")
    are lines of text set on white rectangles; real tables are drawn in black.
    """
    x0, top, x1, bottom = table.bbox
    edges = []
    for edge in page.edges:
        if top - 1 <= edge["top"] <= bottom + 1 and x0 - 1 <= edge["x0"] <= x1 + 1:
            edges.append(edge)
    if not edges:
        return False
    for edge in edges:
        if edge.get("object_type") != "rect_edge" or not _is_white(edge.get("non_stroking_color")):
            return False
    return True


def _is_white(color: object) -> bool:
    """A fill colour of white: 1, (1,), (1, 1, 1) or (0, 0, 0, 0) in CMYK."""
    if isinstance(color, (int, float)):
        return color >= _WHITE
    if isinstance(color, (list, tuple)) and color:
        if len(color) == 4:  # CMYK: no ink is white
            return all(value <= 1 - _WHITE for value in color)
        return all(value >= _WHITE for value in color)
    return False


def _has_columns(rows: Sequence[Sequence[str | None]]) -> bool:
    """Whether a found table has a row with two or more filled cells (24 boxes do not)."""
    for cells in rows:
        filled = 0
        for cell in cells:
            if cell and cell.strip():
                filled += 1
        if filled >= 2:
            return True
    return False


def _bold_run(text: str, chars: Sequence[dict]) -> tuple[str, bool]:
    """Return the bold words at the start of a line (after a ``(c) `` marker) and whether
    the whole line is bold."""
    flags = []  # bold or not for each character of text; spaces copy the one before
    index = 0
    for letter in text:
        if letter.isspace() or index >= len(chars):
            flags.append(flags[-1] if flags else False)
            continue
        flags.append("Bold" in chars[index]["fontname"])
        index += 1
    start = 0
    marker = _MARKER.match(text)
    if marker:
        start = marker.end()  # the marker itself is not bold
    end = start
    while end < len(text) and flags[end]:
        end += 1
    non_space = [flag for letter, flag in zip(text, flags, strict=True) if not letter.isspace()]
    return text[start:end].strip(), all(non_space)


def _in_a_table(line: dict, tables: Sequence[Table]) -> bool:
    """Whether the middle of ``line`` is inside one of the tables."""
    x = (line["x0"] + line["x1"]) / 2
    y = (line["top"] + line["bottom"]) / 2
    for table in tables:
        x0, top, x1, bottom = table.bbox
        if x0 < x < x1 and top < y < bottom:
            return True
    return False


def _is_top(line: _Line) -> bool:
    """A subchapter, article, appendix or part title line (18 pt)."""
    return not line.row and line.size >= _TOP_SIZE


def _is_section_heading(line: _Line) -> bool:
    """A main volume section heading line (bold, 14 pt)."""
    return line.all_bold and _SECTION_SIZE <= line.size < _TOP_SIZE


def _main_sections(lines: Sequence[_Line], counts: HyphenCounts) -> list[_Section]:
    """Group the main volume into sections and their ``(a)`` subsections, in order."""
    sections: list[_Section] = []
    top = ""  # "SUBCHAPTER 7 …" or "ARTICLE 1 …"
    section = None  # the section being read
    current = None  # the section or subsection that body text goes into
    index = 0
    while index < len(lines):
        line = lines[index]
        if _is_top(line) and not line.row:
            block, index = _heading_block(lines, index, _is_top)
            if block.startswith(("SUBCHAPTER", "ARTICLE")):
                top = block
            continue  # other big titles name the whole part ("TITLE 24, PART 6")
        if _is_section_heading(line) and not line.row:
            block, index = _heading_block(lines, index, _is_section_heading)
            found = _main_section(block, line.page, top)
            if found is not None:
                if found.number.startswith("1-"):
                    top = ""  # the appendices of the main volume are under no subchapter
                    found.heading_path = ()
                sections.append(found)
                section = current = found
            continue
        # appendices 1-A and 1-B list documents, not running text
        prose = section is None or not section.number.startswith("1-")
        end = _paragraph_end(lines, index, prose)
        paragraph = _paragraph(lines[index:end], counts)
        title = line.bold  # the bold words after a "(c) " marker
        index = end
        if current is None or _dropped(paragraph.text):
            continue
        letter = _LETTER.match(paragraph.text)
        if letter and title and section is not None:
            current = _subsection(section, letter, title, paragraph)
            sections.append(current)
            continue
        current.paragraphs.append(paragraph)
    return sections


def _main_section(block: str, page: int, top: str) -> _Section | None:
    """Make a section from a 14 pt heading, or return ``None`` for other headings."""
    for pattern in (_SECTION, _ARTICLE_SECTION, _MAIN_APPENDIX):
        match = pattern.match(block)
        if match:
            heading_path: tuple[str, ...] = (top,) if top else ()
            return _Section(match["number"], match["title"].strip(), page, heading_path, block)
    return None


def _subsection(
    section: _Section, letter: re.Match[str], title: str, paragraph: _Paragraph
) -> _Section:
    """Start ``150.0(c)`` under its section; the text after the bold title opens it."""
    section.parent = True
    number = f"{section.number}({letter['letter']})"
    name = title.rstrip(".:").strip()  # "Wall insulation." -> "Wall insulation"
    heading_path = (*section.heading_path, section.heading)
    sub = _Section(number, name, paragraph.page, heading_path, f"{number} {name}", x0=paragraph.x0)
    body = paragraph.text[letter.end() :]
    if body.startswith(title):
        body = body[len(title) :]
    body = body.lstrip(" .:;,")  # the period after a bold title is not bold (page 170)
    if body:
        sub.paragraphs.append(_Paragraph(body, paragraph.page, x0=paragraph.x0))
    return sub


def _bookmarks(pdf: pdfplumber.PDF) -> dict[int, list[_Mark]]:
    """Return the appendix and numbered headings of the PDF outline, by page, in order.

    The appendix volume prints some numbers only in its bookmarks (page 501 shows
    ``Purpose and Scope``; the bookmark says ``NA4.1 Purpose and Scope``).
    """
    pages = {}
    for page in pdf.pages:
        pages[page.page_obj.pageid] = page.page_number
    marks: dict[int, list[_Mark]] = {}
    for _level, title, dest, action, _se in pdf.doc.get_outlines():
        if dest is None and action is not None:
            dest = resolve1(action).get("D")  # a "go to" action holds the destination
        dest = resolve1(dest)
        if not isinstance(dest, list) or not dest:
            continue
        page = pages.get(getattr(dest[0], "objid", None))  # dest is [page, /XYZ, x, y, zoom]
        text = " ".join(title.split())
        text = _FOOTNOTE_REF.sub("", text)  # "… Acceptance Tests2F2F" -> "… Acceptance Tests"
        match = _APPENDIX_MARK.match(text) or _NUMBERED.match(text)
        if page is None or match is None:
            continue
        number = match["number"].replace(" ", "")  # "JA 2" -> "JA2"
        name = match["title"].rstrip(".:").strip()
        marks.setdefault(page, []).append(_Mark(number, name, text))
    return marks


def _appendix_sections(
    lines: Sequence[_Line], marks: dict[int, list[_Mark]], counts: HyphenCounts
) -> list[_Section]:
    """Group the appendix volume into the sections its bookmarks name, in order."""
    lines = list(lines)  # a heading line that runs into its text is rewritten below
    sections: list[_Section] = []
    current = None
    pending: list[_Mark] = []  # bookmarks of this page not found yet
    page = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.page != page:
            page = line.page
            pending = list(marks.get(page, []))
        found = _find_mark(line, pending)
        if found is not None:
            mark = pending[found]
            del pending[: found + 1]  # a bookmark skipped over has no printed heading
            current = _marked_section(mark, line.page, sections)
            sections.append(current)
            index = _after_heading(lines, index, mark)
            continue
        if _is_top(line):
            index += 1  # part titles such as "Nonresidential Appendix NA4"
            continue
        end = _paragraph_end(lines, index)
        for later in range(index + 1, end):  # a heading never runs on in the paragraph before
            if lines[later].page == page and _find_mark(lines[later], pending) is not None:
                end = later
                break
        paragraph = _paragraph(lines[index:end], counts)
        index = end
        if current is not None and not _dropped(paragraph.text):
            current.paragraphs.append(paragraph)
    return sections


def _find_mark(line: _Line, pending: Sequence[_Mark]) -> int | None:
    """Return the place in ``pending`` of the bookmark whose heading ``line`` is, if any."""
    if line.row:
        return None
    for place, mark in enumerate(pending):
        if _is_heading_of(line, mark):
            return place
    return None


def _is_heading_of(line: _Line, mark: _Mark) -> bool:
    """Whether ``line`` is the printed heading of bookmark ``mark``."""
    if _is_top(line):
        return line.text.lower().startswith("appendix") and mark.number in line.text.replace(
            " ", ""
        )
    numbered = _NUMBERED.match(line.text)
    if numbered:
        # the number of a heading is bold; page 225 starts a line of text with the
        # reference "JA7.8.3.1 and streamlined approval …"
        number = numbered["number"].replace(" ", "")
        return number == mark.number and line.bold.replace(" ", "").startswith(number)
    # the number is not printed: compare the line with the bookmark title
    printed = _letters(line.text)
    if printed == _letters(mark.title):
        return True  # a whole line, bold or not ("Long-Term System Cost (LSC)")
    return line.all_bold and len(printed) >= 4 and _letters(mark.title).startswith(printed[:20])


def _letters(text: str) -> str:
    """Lowercase letters only, to compare a printed title with a bookmark.

    Digits are left out too: the subscript 2 of "CO2" is not in the printed line.
    """
    return re.sub(r"[^a-z]", "", text.lower())


def _marked_section(mark: _Mark, page: int, sections: Sequence[_Section]) -> _Section:
    """Make the section of bookmark ``mark``; the sections it is inside go into heading_path."""
    heading_path = []
    for earlier in sections:
        if mark.number.startswith(earlier.number + "."):  # "JA4.1" is inside "JA4"
            earlier.parent = True
            heading_path.append(earlier.heading)
    return _Section(mark.number, mark.title, page, tuple(heading_path), mark.heading)


def _after_heading(lines: list[_Line], index: int, mark: _Mark) -> int:
    """Skip the printed heading of ``mark``; return where its text starts.

    A heading wrapped over bold lines is skipped whole. A heading that runs into its text
    (``JA7.6.3.2.1.1 Any authorized user …``, only the number in bold) keeps the text.
    """
    line = lines[index]
    if _is_top(line) or line.all_bold:
        index += 1
        while index < len(lines):
            following = lines[index]
            if following.row or following.page != line.page or not following.all_bold:
                break
            if (
                _NUMBERED.match(following.text)
                or following.top - lines[index - 1].bottom > _PARAGRAPH_GAP
            ):
                break
            index += 1
        return index
    if _letters(line.text) == _letters(mark.title):
        return index + 1  # the line is the title alone; its number is not in the text layer
    numbered = _NUMBERED.match(line.bold)
    if numbered:
        rest = line.text[len(line.bold) :]  # the bold title ends, the text goes on
    else:
        rest = line.text[len(mark.number) :]  # only the number is bold
        if not line.text.startswith(mark.number):
            rest = line.text.split(" ", 1)[-1]
    rest = rest.lstrip(" .:;,")  # the period after a bold title is not bold
    if not rest:
        return index + 1
    title = _letters(mark.title)
    if len(mark.title) <= _SHORT_TITLE and title.startswith(_letters(rest)):
        # a short title printed after its number and wrapped ("JA3.1.1 Long-Term" / "System
        # Cost (LSC)"): skip the lines that spell it; a sentence title is the text itself
        seen = _letters(rest)
        index += 1
        while index < len(lines) and lines[index].page == line.page and not lines[index].row:
            more = seen + _letters(lines[index].text)
            if more == seen or not title.startswith(more):
                break
            seen = more
            index += 1
        return index
    lines[index] = replace(line, text=rest, bold="", all_bold=False)
    return index


def _heading_block(lines: Sequence[_Line], index: int, kind) -> tuple[str, int]:
    """Join a heading wrapped over several lines of the same kind; return it and the next index."""
    texts = [lines[index].text]
    index += 1
    while index < len(lines) and kind(lines[index]) and not lines[index].row:
        if lines[index].text.startswith(("SUBCHAPTER", "ARTICLE", "SECTION", "Section", "10-1")):
            break
        texts.append(lines[index].text)
        index += 1
    return " ".join(" ".join(texts).split()), index


def _paragraph_end(lines: Sequence[_Line], start: int, prose: bool = True) -> int:
    """Return the index after the last line of the paragraph that starts at ``start``.

    ``prose`` is False in lists of documents (main volume appendices 1-A and 1-B), whose
    short entries end without a period but never run on to the next page.
    """
    if lines[start].row:
        return start + 1
    end = start + 1
    while end < len(lines):
        line, previous = lines[end], lines[end - 1]
        if line.row or _is_top(line) or _NUMBERED.match(line.bold):
            break
        if _is_section_heading(line):
            break
        if line.page != previous.page:
            # a paragraph carried over goes on in lowercase, but "iv. The requirements …" at
            # the top of page 404 is the next item (107 such lines, none a carried-over line)
            if _ITEM.match(line.text):
                break
            if not line.text[:1].islower() and not (prose and _cut_off(lines, end)):
                break
        elif line.top - previous.bottom > _PARAGRAPH_GAP or _ITEM.match(line.text):
            break
        elif _is_caption(lines, end) or _caption_edge(lines, start, end):
            break
        end += 1
    return end


def _caption_edge(lines: Sequence[_Line], start: int, index: int) -> bool:
    """Whether an italic "TABLE …" caption starts or ends between ``index`` and the line before.

    Page 513 prints TABLE 160.3-A right under item 3 and two paragraphs explaining the table
    right under it, all closer than paragraphs; the caption alone is in italics.
    """
    line, previous = lines[index], lines[index - 1]
    if line.italic and _TABLE_ID.match(line.text) and not previous.italic:
        return True
    first = lines[start]
    return first.italic and bool(_TABLE_ID.match(first.text)) and not line.italic


def _cut_off(lines: Sequence[_Line], index: int) -> bool:
    """Whether a page's first line goes on with a sentence cut off at the page break.

    The page before ends mid-sentence ("… comply with all Section 10-") and the line starts
    with a capital or a digit ("103.3(d)1A requirements."). Captions, equations, bold
    headings, the blank page notice and the text after a figure label start anew.
    """
    line, previous = lines[index], lines[index - 1]
    if not _OPEN_END.search(previous.text.rstrip()) or previous.text.startswith(_LABELS):
        return False
    if line.bold or line.text.startswith(_BLANK_PAGE):
        return False
    if _TABLE_ID.match(line.text):
        return False
    if _EQUATION_LINE.match(line.text) and not _EQUATION_REF.match(line.text):
        return False
    return not _is_caption(lines, index)


def _is_caption(lines: Sequence[_Line], index: int) -> bool:
    """A "TABLE …" line with the table's rows right under it (a note line may come between)."""
    if not _TABLE_ID.match(lines[index].text):
        return False
    for following in lines[index + 1 : index + 3]:
        if following.row:
            return True
    return False


def _paragraph(lines: Sequence[_Line], counts: HyphenCounts) -> _Paragraph:
    """Join lines into one paragraph, mending words broken at line ends.

    A hyphen at a line end stays when the volume writes the pair with a hyphen, or writes
    it neither way ("forward-" / "biased"): 113 of the main volume's 116 are compounds.
    """
    texts = []
    for line in lines:
        texts.append(line.text)
    text = fix_section_spaces(paragraph_text(texts, counts, keep_unknown=True))
    return _Paragraph(text, lines[0].page, lines[0].table, lines[0].bold, x0=lines[0].x0)


def _dropped(text: str) -> bool:
    """Figure captions and the legal authority note at the end of each section."""
    # "NOTE: Authority:", 15 times "Note: Authority:", twice "Note: Authority cited:"
    return text.upper().startswith(_AUTHORITY) or bool(_FIGURE.match(text))


def _chunks(
    row: ManifestRow, sections: Sequence[_Section], main: bool, grid: dict[int, float]
) -> Iterator[Chunk]:
    """Turn sections into chunks; short parent sections only name their subsections."""
    copied = manifest_fields(row)
    make_ids = ChunkIdMaker(row.file_id)
    for section in sections:
        if section.number in _BLANK_FORMS:
            kept = []
            for paragraph in section.paragraphs:
                if not paragraph.table:
                    kept.append(paragraph)
            section.paragraphs = kept
        _carry_captions(section)
        _number_items(section, grid)
    _move_tables(sections)
    leads = _short_parents(sections)
    for section in sections:
        if section.parent and section.heading in leads:
            continue  # its short text goes into the heading_path of its subsections
        # "RA3.4.4 HVAC System Verification Procedures" is followed by its short text
        heading_path = tuple(leads.get(heading, heading) for heading in section.heading_path)
        parts = _parts(section.paragraphs)
        if not parts:
            parts = [_Part(section.title, section.page, ())]  # "RESERVED": the title is all
        if not parts[0].table:
            parts[0].page = section.page  # the section's own text starts at its heading
        ids = make_ids.ids(section.number, f"p{section.page}", len(parts))
        for chunk_id, part in zip(ids, parts, strict=True):
            printed = str(part.page - _PRINTED_OFFSET) if main else None
            citation = Citation(
                url=fill_url(row.citation_url_template, pdf_page=part.page),
                pdf_page=part.page,
                printed_page=printed,
            )
            yield Chunk(
                chunk_id=chunk_id,
                **copied,
                section=section.number,
                section_title=section.title,
                heading_path=(*heading_path, *part.where),
                text=part.text,
                citation=citation,
                labels=(),
                tokens=count_tokens(part.text),
            )


def _short_parents(sections: Sequence[_Section]) -> dict[str, str]:
    """Map the heading of each parent whose own text is short to the heading with that text.

    A section with subsections and under 20 tokens of its own is no chunk; its subsections
    carry the text instead: "RA3.4.4 HVAC System Verification Procedures: This section
    defines procedures for field verification of installed HVAC systems." A text that only
    repeats a heading (JA5 prints its title again in 12 points) is left out.
    """
    leads = {}
    for section in sections:
        texts = []
        has_table = False
        for paragraph in section.paragraphs:
            texts.append(paragraph.text)
            has_table = has_table or bool(paragraph.table)
        text = " ".join(texts)
        if section.parent and not has_table and count_tokens(text) < _HEADING_ONLY_TOKENS:
            echo = _letters(section.heading).startswith(_letters(text)) or _NUMBERED.match(text)
            leads[section.heading] = section.heading if echo else f"{section.heading}: {text}"
    return leads


def _carry_captions(section: _Section) -> None:
    """Give a table's later pages its caption, and keep a subtitle with its caption.

    A table carried to the next page prints its header row again but no caption (page 291);
    when the table piece before it is on the same or the page before and has the same first
    row or as many columns, it is the same table and its caption is repeated. A line printed
    between a caption and its rows ("Equipment Type: Liquid source …", page 189) is joined
    to the caption.
    """
    paragraphs = section.paragraphs
    out: list[_Paragraph] = []
    last = None  # (caption, page, first row, columns) of the table piece before
    index = 0
    while index < len(paragraphs):
        paragraph = paragraphs[index]
        starts = paragraph.table and (index == 0 or paragraphs[index - 1].table != paragraph.table)
        if not starts:
            out.append(paragraph)
            index += 1
            continue
        caption = None
        if out and _CAPTION.match(out[-1].text):
            caption = out[-1]
        elif len(out) > 1 and _CAPTION.match(out[-2].text) and not out[-1].table:
            subtitle = out.pop()  # caption, then a subtitle line, then the rows
            out[-1] = replace(out[-1], text=f"{out[-1].text}\n{subtitle.text}")
            caption = out[-1]
        elif out and _bold_title(out[-1]) and out[-1].page == paragraph.page:
            caption = out[-1]  # "R-values for Wood Based Sheathing": a caption with no number
        else:
            caption = _caption_above(out, paragraph.page)
            if caption is not None:
                out.remove(caption)  # printed above two paragraphs of notes (page 429)
                out.append(caption)
        if caption is not None:
            caption.caption = True
        columns = paragraph.text.count(" | ") + 1
        if caption is None and last is not None and paragraph.page - last[1] in (0, 1):
            if paragraph.text == last[2] or columns == last[3]:
                caption = replace(last[0], page=paragraph.page, caption=True)  # repeated
                out.append(caption)
        page = paragraph.page
        while index < len(paragraphs) and paragraphs[index].table == paragraph.table:
            out.append(paragraphs[index])
            page = paragraphs[index].page
            index += 1
        # a table with no caption of its own and none to repeat ends the chain
        last = (caption, page, paragraph.text, columns) if caption is not None else None
    section.paragraphs = out


def _bold_title(paragraph: _Paragraph) -> bool:
    """A short line all in bold that is no item, exception or note: a caption with no number."""
    text = paragraph.text.strip()
    if paragraph.table or not text or paragraph.bold.strip() != text or len(text) > _SHORT_TITLE:
        return False
    return not _MARKER.match(text) and not text.upper().startswith(("EXCEPTION", "NOTE"))


def _caption_above(before: Sequence[_Paragraph], page: int) -> _Paragraph | None:
    """The nearest "TABLE …" caption above on the same page, with no table in between.

    TABLE 150.0-B (page 429) is printed above two paragraphs that explain it.
    """
    for paragraph in reversed(before[-_CAPTION_REACH:]):
        if paragraph.table or paragraph.page != page:
            return None
        if _CAPTION.match(paragraph.text):
            return paragraph
    return None


def _move_tables(sections: Sequence[_Section]) -> None:
    """Hang each table, with its notes, where it belongs.

    A table printed right after text of the item that cites it stays in that item
    (Table 110.2-A-1 in 110.2(e)3). Any other table belongs to its section, not to the item
    or subsection it happens to follow: the full-page tables at the end of 110.2 come after
    110.2(f), Table 120.6-A-2 floats to the next page past 120.6(a)3E, Table 3-1 follows a
    list of table names in JA3.2. Those go to the section itself (``110.2(f)`` -> ``110.2``).
    Their chunks start with the caption, so text that cites "Table 110.2-A" can find them.
    """
    by_number = {}
    for section in sections:
        by_number[section.number] = section
    for section in sections:
        kept = []
        moved = []
        stays: dict[str, bool] = {}  # a continued table goes where its first page went
        paragraphs = section.paragraphs
        index = 0
        while index < len(paragraphs):
            paragraph = paragraphs[index]
            if paragraph.up:
                moved.append(paragraph)  # the section's own text, printed after a subsection
                index += 1
                continue
            table_id = _TABLE_ID.match(paragraph.text)
            starts_table = index + 1 < len(paragraphs) and paragraphs[index + 1].table
            if table_id is None or paragraph.table or not starts_table:
                kept.append(paragraph)
                index += 1
                continue
            end = index + 1  # the caption, its rows and its notes
            while end < len(paragraphs) and (paragraphs[end].table or paragraphs[end].note):
                end += 1
            block = paragraphs[index:end]
            index = end
            name = table_id[1].rstrip(".–-").upper()
            if name not in stays:
                stays[name] = bool(paragraph.items) and _cites(kept, paragraph.items, name)
            if stays[name]:
                kept.extend(block)  # right after the item that cites it
                continue
            for part in block:
                part.items = ()
            moved.extend(block)
        section.paragraphs = kept
        owner = by_number.get(section.number.split("(")[0], section)  # "110.2(f)" -> "110.2"
        owner.paragraphs.extend(moved)


def _cites(before: Sequence[_Paragraph], items: tuple[tuple[str, str], ...], name: str) -> bool:
    """Whether the text of the item a table follows, read backwards, cites the table."""
    for paragraph in reversed(before):
        if paragraph.table or paragraph.items != items:
            break
        for match in _CITED_TABLE.finditer(paragraph.text):
            if match[1].rstrip(".–-").upper() == name:
                return True
    return False


def _flush(paragraph: _Paragraph) -> bool:
    """Text set flush left whatever level it belongs to: captions, equations and their terms.

    "Table 180.2-A …" (page 619) and "Where:" under an equation (page 563) are printed left
    of the item they belong to, so their position says nothing about the level.
    """
    text = paragraph.text
    return bool(_TABLE_ID.match(text) or _EQUATION_LINE.match(text))


def _notes_section(text: str, number: str) -> bool:
    """Whether a NOTE in a subsection speaks of its whole section ("in Section 160.6 are").

    Printed after the last subsection and level with its "(e)" (page 537), its position
    cannot tell it from the subsection's text, but what it names can.
    """
    if not text.upper().startswith("NOTE"):
        return False
    return bool(re.search(rf"\bSections? {re.escape(number)}(?![\w.(])", text))


def _left_of(paragraph: _Paragraph, item: _Item, grid: dict[int, float]) -> bool:
    """Whether a paragraph is printed left of an item's marker, so outside the item.

    On one page the positions compare directly. Across pages only on grids that hold for
    both pages (the appendix volume), since margins change between odd and even pages.
    """
    if item.page == paragraph.page:
        return paragraph.x0 < item.x0 - _INDENT_SLACK
    if item.page in grid and paragraph.page in grid:
        here = round((paragraph.x0 - grid[paragraph.page]) / _INDENT_STEP)
        there = round((item.x0 - grid[item.page]) / _INDENT_STEP)
        return here < there
    return False


def _grid(lines: Sequence[_Line]) -> dict[int, float]:
    """Return the left margin of each page's 18-point indent grid (appendix volume).

    Every page's lines sit on a grid of 18-point steps; the grid's position (x0 modulo 18)
    names its template, and the smallest x0 on that template is its margin. Measured on
    2026-11-20: siblings across a page break land on the same step 90% of the time in the
    appendix volume, 55-61% in the main volume, which therefore compares on one page only.
    """
    phases: dict[int, dict[int, int]] = {}
    for line in lines:
        if not line.row and line.x0:
            counts = phases.setdefault(line.page, {})
            phase = round(line.x0) % _INDENT_STEP
            counts[phase] = counts.get(phase, 0) + 1
    page_phase = {}
    for page, counts in phases.items():
        page_phase[page] = max(counts, key=counts.get)
    margins: dict[int, float] = {}
    for line in lines:
        if not line.row and line.x0 and round(line.x0) % _INDENT_STEP == page_phase[line.page]:
            phase = page_phase[line.page]
            margins[phase] = min(margins.get(phase, line.x0), line.x0)
    grid = {}
    for page, phase in page_phase.items():
        grid[page] = margins[phase]
    return grid


def _number_items(section: _Section, grid: dict[int, float]) -> None:
    """Give every paragraph of ``section`` the full numbers of the items it is in.

    Items nest by marker style: a marker continues the nearest open item of its style
    (``ii.`` after ``i.``) or, as a first item, opens a list under the deepest open item
    (``1.`` under ``B.`` in 141.0(b)2B). ``i.`` after ``h.`` is a letter, elsewhere a
    roman numeral. Other paragraphs stay in the items open before them, so the full number
    (``180.2(b)1Aiib``) is known for every line.
    """
    outer = section.number.split("(")[0]  # "150.0" for "150.0(c)"
    stack: list[_Item] = []  # the open items, outermost first
    letter = _SUBSECTION_LETTER.search(section.number)
    if letter:
        value = _letter_value(letter["letter"])
        stack.append(_Item("paren", value, f"({letter['letter']})", "", section.page, section.x0))
    seen: dict[str, tuple[tuple[str, str], ...]] = {}  # the items open at each number so far
    # definitions sections: 100.1(b) "Definitions", 10-102, JA1, JA7.2
    definitions = "definition" in f"{section.title} {section.heading}".lower()
    # a table's notes or an exception may hold a list of its own ("a. No requirements for:
    # 1. … 2. …" under Table 110.2-I; "Exception 6 to Section 170.2(c)4O: … i. … ii. …"):
    # its items belong to the note or exception, not to the section's lists
    aside: list[_Item] | None = None  # the open items of that list, or None outside one
    margins = _term_margins(section.paragraphs) if definitions else {}
    leads: list[tuple[str, int]] = []  # the open lead-ins and their indent levels, outermost first
    may_aside = ""  # "table" after a table, "colon" after an exception ending in ":"
    for paragraph in section.paragraphs:
        candidates = _candidates(paragraph.text)
        if paragraph.table:
            may_aside = "table"
            aside = None
        elif paragraph.text.startswith(_EXCEPTION):
            # only "… exhaust air that is either:" leads into a list of its own; after
            # "Exception to Section 140.3(a)9: Relocatable public school buildings." the
            # section goes on with "A. Design."
            may_aside = "colon" if paragraph.text.rstrip().endswith(":") else ""
            aside = None
        elif may_aside == "table" and not candidates and _NOTE_LINE.match(paragraph.text):
            paragraph.note = True  # "Notes:", "Footnotes to Table 180.2-D:", "1 Direct …"
        elif candidates and not paragraph.bold and may_aside:
            inside = _place_aside(aside, candidates, may_aside == "table")
            if inside is not None:
                aside = inside
                paragraph.note = may_aside == "table"
                paragraph.items = _numbers(outer, section.number, stack)
                continue
            placed = _place(stack, candidates, paragraph.bold, paragraph.page, paragraph.x0)
            if placed is not None:
                stack = placed
            may_aside = ""
            aside = None
        elif _is_entry(paragraph, definitions):
            paragraph.term = _term(paragraph)
            # "Exhibit/Display is …" indented under "Museum Areas include the following:";
            # only a colon opens a list: appendix JA1 indents fenestration terms under
            # "EXPOSED THERMAL MASS" (page 18) because their own lead-in is missing
            level = round((paragraph.x0 - margins[paragraph.page % 2]) / _INDENT_STEP)
            while leads and leads[-1][1] >= level:
                leads.pop()
            paragraph.parents = tuple(term for term, _ in leads)
            if paragraph.text.rstrip().endswith(":"):
                leads.append((paragraph.term, level))
            stack = stack[:1] if letter else []  # a new definition closes the lists before it
            may_aside = ""
            aside = None
        elif candidates:
            placed = _place(stack, candidates, paragraph.bold, paragraph.page, paragraph.x0)
            if placed is not None:
                stack = placed
                may_aside = ""
                aside = None
        elif paragraph.x0 and not paragraph.table and not paragraph.note and not _flush(paragraph):
            # plain text printed left of an item's marker is back at an outer level:
            # "All required reports …" after 10-103.2(d)2 belongs to 10-103.2(d)
            while len(stack) > (1 if letter else 0) and _left_of(paragraph, stack[-1], grid):
                stack = stack[:-1]
            if (
                letter
                and paragraph.page == section.page
                and paragraph.x0 < section.x0 - _INDENT_SLACK
            ):
                paragraph.up = True  # left of "(d)": the section's own text (141.1's NOTE)
            elif letter and _notes_section(paragraph.text, outer):
                paragraph.up = True  # "NOTE: Definitions of terms … in Section 160.6 …"
        paragraph.items = _numbers(outer, section.number, stack)
        if paragraph.text.startswith(_EXCEPTION):
            paragraph.items = _cited_items(paragraph.text, paragraph.items, seen)
        for depth in range(len(paragraph.items)):
            seen[paragraph.items[depth][0]] = paragraph.items[: depth + 1]


def _cited_items(
    text: str, items: tuple[tuple[str, str], ...], seen: dict[str, tuple[tuple[str, str], ...]]
) -> tuple[tuple[str, str], ...]:
    """Place an exception at the item it names, when that is an earlier item.

    "Exception to Section 120.3(a)2: …" is printed after item 5; it belongs to item 2. One
    that names several items ("Sections 120.2(e)1, 2, 3") goes to the item above them. A
    number not seen before (a misprint such as "141.1.(b)1") leaves the exception where it is.
    """
    cited = _CITED_SECTION.match(text)
    if cited is None or cited["number"] not in seen:
        return items
    found = seen[cited["number"]]
    here = items[-1][0] if items else ""
    if here == found[-1][0] or here.startswith(found[-1][0]):
        return items  # printed inside the item it names
    if cited["more"]:
        return found[:-1]  # several items: their common parent
    return found


def _numbers(outer: str, section: str, stack: Sequence[_Item]) -> tuple[tuple[str, str], ...]:
    """Full numbers and titles of the open items below ``section``, at most three levels."""
    items = []
    number = outer
    for item in stack:
        # "NA5.5.1" + "1" would read as the section NA5.5.11
        joint = " item " if number[-1].isdigit() and item.label[0].isdigit() else ""
        number += joint + item.label
        if len(number) > len(section):  # deeper than the section itself
            items.append((number, item.title))
    return tuple(items[:_MAX_LEVELS])  # deeper levels stay in the text


def _place_aside(
    aside: list[_Item] | None, candidates: Sequence[tuple[str, int, str]], table: bool
) -> list[_Item] | None:
    """Place an untitled marker in a note's or exception's own list, or return ``None``.

    The list starts at a first item ("a.", "1.", "i."); later markers go on from one of
    its items ("b." after "a." also after "1. 2. 3." inside "a."), or start a list inside.
    """
    if aside is None:
        for style, value, label in candidates:
            # table notes start with "a." or "1."; an exception's list with any first item
            if value == 1 and (not table or style in ("lower", "digit")):
                return [_Item(style, value, label, "")]
        return None
    for style, value, label in candidates:
        for depth in range(len(aside) - 1, -1, -1):
            if aside[depth].style == style and aside[depth].value + 1 == value:
                return [*aside[:depth], _Item(style, value, label, "")]
    for style, value, label in candidates:
        if value == 1:
            return [*aside, _Item(style, value, label, "")]
    return None


def _is_entry(paragraph: _Paragraph, definitions: bool) -> bool:
    """A definition in a definitions section: a bold term, then "is", "are", "means" …

    Terms are in capitals ("ATTIC is …") or not ("Lantern is …", page 142; "CONTINUOUS
    INSULATION (c.i.) is …"): 202 / 51 of them would be missed by asking for capitals.
    A bold lead-in ending in a colon ("Museum Areas include the following:") is one too.
    """
    term = paragraph.bold.strip()
    if not definitions or _MARKER.match(paragraph.text) or term.startswith("NOTE") or len(term) < 2:
        return False
    text = _unmarked(paragraph.text)
    if not text.startswith(term):
        return False
    return bool(_DEFINES.match(text[len(term) :])) or text.rstrip().endswith(":")


def _unmarked(text: str) -> str:
    """Text without script marks, to match the bold run: "TRANSCRITICAL CO_2 …" has "CO2"."""
    return text.replace("_", "").replace("^", "")


def _term(paragraph: _Paragraph) -> str:
    """The term of a definition: its bold words, or the whole of a short lead-in.

    Only "Museum" is bold in "Museum Areas include the following:", so a lead-in is named
    by its sentence unless that runs longer than a title.
    """
    term = paragraph.bold.strip()
    if _DEFINES.match(_unmarked(paragraph.text)[len(term) :]):
        return term
    lead = paragraph.text.strip().rstrip(":").strip()
    return lead if len(lead) <= _SHORT_TITLE else term.strip(" .:")


def _term_margins(paragraphs: Sequence[_Paragraph]) -> dict[int, float]:
    """The left edge of the outermost terms on even (0) and odd (1) pages.

    Page 147 prints "NONRESIDENTIAL FUNCTION AREAS" at 59 points and its "Dining Areas" at
    77 on both sides; 10-102 sets odd pages 15 points further right.
    """
    margins: dict[int, float] = {}
    for paragraph in paragraphs:
        if paragraph.bold and paragraph.x0:
            side = paragraph.page % 2
            margins[side] = min(margins.get(side, paragraph.x0), paragraph.x0)
    for side in (0, 1):
        margins.setdefault(side, margins.get(1 - side, 0.0))  # one side without terms
    return margins


@dataclass(frozen=True)
class _Item:
    """An open list item: its marker style and value, its label in the full number, its title."""

    style: str  # "paren", "digit", "upper", "roman", "lower", "upper_roman" or "paren_roman"
    value: int
    label: str  # "(c)", "1", "A", "ii", "b", "IV"
    title: str
    page: int = 0  # where its marker is printed
    x0: float = 0


# the usual depth of each style, outermost first; used only when a list's first item is lost
_DEPTH = {
    "paren": 0,
    "digit": 1,
    "upper": 2,
    "roman": 3,
    "lower": 4,
    "upper_roman": 5,
    "paren_roman": 5,
}


def _candidates(text: str) -> list[tuple[str, int, str]]:
    """Return what an item marker can be: (style, value, label); none for plain text."""
    marker = _MARKER.match(text)
    if marker is None:
        return []
    if marker["paren"]:
        paren = marker["paren"]
        found = [("paren", _letter_value(paren), f"({paren})")]
        if paren in _ROMAN:  # "(iv)" under "f." in 10-103.3(d)
            found.append(("paren_roman", _ROMAN[paren], f"({paren})"))
        return found
    if marker["digit"]:
        return [("digit", int(marker["digit"]), marker["digit"])]
    found = []
    upper = marker["upper"]
    lower = marker["lower"]
    if upper:
        if len(upper) == 1:
            found.append(("upper", ord(upper) - ord("A") + 1, upper))
        if upper.lower() in _ROMAN:
            found.append(("upper_roman", _ROMAN[upper.lower()], upper))
    else:
        if len(lower) == 1:
            found.append(("lower", ord(lower) - ord("a") + 1, lower))
        if lower in _ROMAN:
            found.append(("roman", _ROMAN[lower], lower))
    return found


def _deeper_on_page(stack: Sequence[_Item], depth: int, page: int, x0: float) -> bool:
    """Whether a marker on the same page sits clearly right of both the item it would go on
    from and the deepest open item, so it cannot be that item's next sibling."""
    item = stack[depth]
    deepest = stack[-1]
    if not x0 or item.page != page or deepest.page != page:
        return False
    return x0 > item.x0 + _INDENT_STEP - _INDENT_SLACK and x0 > deepest.x0 + _INDENT_SLACK


def _letter_value(letters: str) -> int:
    """``a`` -> 1, ``z`` -> 26, ``aa`` -> 27."""
    value = 0
    for letter in letters:
        value = value * 26 + ord(letter) - ord("a") + 1
    return value


def _place(
    stack: Sequence[_Item],
    candidates: Sequence[tuple[str, int, str]],
    bold: str,
    page: int = 0,
    x0: float = 0,
) -> list[_Item] | None:
    """Return the open items after a marker, or ``None`` if it starts no item (plain text)."""
    title = bold.rstrip(".:").strip()
    matches = []  # (depth, candidate) of each open item the marker can go on from
    for candidate in candidates:
        style, value, _label = candidate
        for depth, item in enumerate(stack):
            if item.style == style and item.value + 1 == value:
                matches.append((depth, candidate))
    if matches:
        # the deepest one; but a titled "2. Underslab heating." goes on from a titled "1.",
        # not from an untitled "1." of a short list inside it (120.6(a))
        def rank(match: tuple[int, tuple[str, int, str]]) -> tuple[bool, int]:
            return (bool(title) and bool(stack[match[0]].title), match[0])

        depth, (style, value, label) = max(matches, key=rank)
        if not _deeper_on_page(stack, depth, page, x0):
            return [*stack[:depth], _Item(style, value, label, title, page, x0)]
        # "I. On the thermostat …" (page 498, at 150) cannot follow "H." (at 96): it is the
        # roman numeral starting a list under the item above
        for other, number, name in candidates:
            if number == 1 and other != style:
                return [*stack, _Item(other, number, name, title, page, x0)]
        return [*stack[:depth], _Item(style, value, label, title, page, x0)]
    for style, value, label in candidates:
        if value == 1:  # a new list under the deepest open item
            return [*stack, _Item(style, value, label, title, page, x0)]
    if len(candidates) == 1 and candidates[0][1] == 2:
        # the first item ran on in its parent's line ("A. Whole-dwelling unit mechanical
        # ventilation. i. Dwelling units …"), so "ii." finds no "i." to follow: put it
        # under the nearest item of a style that is usually outside its own
        style, value, label = candidates[0]
        outer = list(stack)
        while outer and _DEPTH[outer[-1].style] >= _DEPTH[style]:
            outer.pop()
        return [*outer, _Item(style, value, label, title, page, x0)]
    return None


@dataclass
class _Part:
    """The text of one chunk, the page it starts on and the items it starts in."""

    text: str
    page: int
    where: tuple[str, ...]  # added to heading_path: "180.2(b)1 Title", "180.2(b)1Aii"
    table: bool = False  # the part of a table, which keeps the page the table is on


def _parts(paragraphs: Sequence[_Paragraph]) -> list[_Part]:
    """Pack a section's paragraphs into parts; each table gets parts of its own.

    A table split over several parts repeats its caption and first row on each, so every
    value keeps its column names (Table 150.1-A has 16 climate zone columns).
    """
    parts: list[_Part] = []
    run: list[_Paragraph] = []  # text paragraphs waiting to be packed
    index = 0
    while index < len(paragraphs):
        paragraph = paragraphs[index]
        if not paragraph.table:
            run.append(paragraph)
            index += 1
            continue
        rows = []
        while index < len(paragraphs) and paragraphs[index].table == paragraph.table:
            rows.append(paragraphs[index])
            index += 1
        while index < len(paragraphs) and paragraphs[index].note:
            rows.append(paragraphs[index])  # the table's notes go with its rows
            index += 1
        caption = None
        if run and (run[-1].caption or _CAPTION.match(run[-1].text)):
            caption = run.pop()  # the caption printed above the table
        parts.extend(_run_parts(run))
        run = []
        parts.extend(_table_parts(caption, rows))
    parts.extend(_run_parts(run))
    return parts


def _run_parts(paragraphs: Sequence[_Paragraph]) -> list[_Part]:
    """Pack text paragraphs; each definition is a part of its own, named by its term.

    A definition ("ATTIC is an enclosed space …") is a unit of its own, so a question about
    one term finds that term alone (100.1(b) has 606 terms, 7 to a part when packed). Terms
    listed under a lead-in stay with it, so the lead-in never ends a part on its colon.
    """
    parts: list[_Part] = []
    family: list[list[_Paragraph]] = []  # an outermost definition and the ones under it
    lead: Sequence[_Paragraph] = ()  # a bare lead-in waiting for the definition after it
    start = 0
    for index in range(len(paragraphs) + 1):
        if index < len(paragraphs) and not paragraphs[index].term:
            continue
        segment = paragraphs[start:index]  # text before the first term, or one definition
        start = index
        if segment and segment[0].term and segment[0].parents and family:
            family.append(segment)
            continue
        if len(family) == 1 and _bare_lead(family[0]):
            lead = family[0]  # "LIGHTING definitions:" opens the definition after it
        elif family:
            parts.extend(_with_lead(lead, _family_parts(family)))
            lead = ()
        family = []
        if segment and segment[0].term:
            family = [segment]
        elif segment and index < len(paragraphs) and segment[-1].text.rstrip().endswith(":"):
            lead = segment  # "In this article the following definitions apply:"
        elif segment:
            parts.extend(_with_lead(lead, _text_parts(segment)))
            lead = ()
    parts.extend(_with_lead(lead, _family_parts(family)))
    return parts


def _bare_lead(definition: Sequence[_Paragraph]) -> bool:
    """A lead-in that says nothing itself: "FENESTRATION: Includes the following:"."""
    first = definition[0]
    defines = _DEFINES.match(_unmarked(first.text)[len(first.bold.strip()) :])
    return len(definition) == 1 and not defines


def _family_parts(family: Sequence[Sequence[_Paragraph]]) -> list[_Part]:
    """Pack a definition with the ones listed under it, named by the terms it is in.

    A family that fits is one part ("Museum Areas include the following:" with its two
    rooms). A longer one packs each family under its lead-in the same way and puts the
    lead-in before the first, so "Bar/Lounge" is named "… > Dining Areas include the following".
    """
    if not family:
        return []
    first = family[0]
    path = (*first[0].parents, first[0].term)
    flat = [paragraph for definition in family for paragraph in definition]
    if _fits(flat) or len(family) == 1:
        parts = _text_parts(flat)
        for part in parts:
            part.where = (*part.where, *path)
        return parts
    under: list[list[Sequence[_Paragraph]]] = []  # the families one level down
    for definition in family[1:]:
        if len(definition[0].parents) <= len(path) or not under:
            under.append([])  # a term right under the first one starts a family
        under[-1].append(definition)
    parts = []
    for listed in under:
        parts.extend(_family_parts(listed))
    return _with_lead(first, parts)  # the lead-in goes with the first term under it


def _with_lead(lead: Sequence[_Paragraph], parts: list[_Part]) -> list[_Part]:
    """Put a bare lead-in at the start of the first part, so no part ends on its colon."""
    if not lead:
        return parts
    text = "\n".join(paragraph.text for paragraph in lead)
    if parts and count_tokens(f"{text}\n{parts[0].text}") <= _LIMIT:
        parts[0].text = f"{text}\n{parts[0].text}"
        parts[0].page = lead[0].page
        return parts
    return [*_text_parts(lead), *parts]  # too long to share a part: keep it apart


def _text_parts(paragraphs: Sequence[_Paragraph]) -> list[_Part]:
    """Pack text paragraphs whole items at a time; split inside an item only when it is too long."""
    parts = []
    for group in _groups(paragraphs, 0):
        texts = []
        starts = []  # (text, place in group) of each paragraph
        for place, paragraph in enumerate(group):
            texts.append(paragraph.text)
            starts.append((paragraph.text, place))
        pieces = split_long(texts)  # one piece unless a single paragraph is too long
        for piece, place in zip(pieces, part_pages(pieces, starts), strict=True):
            first = group[place]
            parts.append(_Part(piece, first.page, _where(first.items)))
    return parts


def _groups(paragraphs: Sequence[_Paragraph], depth: int) -> list[list[_Paragraph]]:
    """Group paragraphs into chunks that keep the items at ``depth`` whole where they fit."""
    groups = []
    group: list[_Paragraph] = []
    for block in _blocks(paragraphs, depth):
        if _fits([*group, *block]):
            group.extend(block)
            continue
        if group:
            groups.append(group)
            group = []
        if _fits(block):
            group = list(block)
        elif any(len(paragraph.items) > depth + 1 for paragraph in block[1:]):
            inner = _groups(block, depth + 1)  # too long: keep its sub-items whole
            groups.extend(inner[:-1])
            group = inner[-1]  # the last piece can still take the next items
        else:
            groups.append(list(block))  # split_long cuts it at paragraphs
    if group:
        groups.append(group)
    return groups


def _blocks(paragraphs: Sequence[_Paragraph], depth: int) -> list[list[_Paragraph]]:
    """Split paragraphs into runs that share the item at ``depth`` (text between items alone)."""
    blocks: list[list[_Paragraph]] = []
    key = None
    for paragraph in paragraphs:
        current = paragraph.items[depth][0] if len(paragraph.items) > depth else None
        if not blocks or current != key:
            blocks.append([])
        blocks[-1].append(paragraph)
        key = current
    return blocks


def _fits(paragraphs: Sequence[_Paragraph]) -> bool:
    """Whether paragraphs joined with line breaks have at most the token limit."""
    texts = []
    for paragraph in paragraphs:
        texts.append(paragraph.text)
    return count_tokens("\n".join(texts)) <= _LIMIT


def _where(items: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """The heading_path entries for a part starting inside ``items``.

    Items with a bold title are named with it; the innermost item is named even without.
    """
    where = []
    for place, (number, title) in enumerate(items):
        if title:
            where.append(f"{number} {title}")
        elif place == len(items) - 1:
            where.append(number)
    return tuple(where)


def _table_parts(caption: _Paragraph | None, rows: Sequence[_Paragraph]) -> list[_Part]:
    """Pack one table's rows into parts that each start with the caption and the first row."""
    where = _where(rows[0].items)
    head = [rows[0].text]
    if caption is not None:
        head.insert(0, caption.text)
    header = "\n".join(head)
    budget = _LIMIT - count_tokens(header) - 1  # - 1 for the line break after the header
    texts = []
    starts = []  # (text, page) of each row after the first
    for row in rows[1:]:
        texts.append(row.text)
        starts.append((row.text, row.page))
    if not texts or budget < _LIMIT // 2:  # a one-row or very wide table: pack it as text
        pieces = split_long([header, *texts])
        pages = part_pages(pieces, [(header, rows[0].page), *starts])
        return [_Part(piece, page, where, True) for piece, page in zip(pieces, pages, strict=True)]
    pieces = split_long(texts, limit=budget)
    parts = []
    for piece, page in zip(pieces, part_pages(pieces, starts), strict=True):
        parts.append(_Part(f"{header}\n{piece}", page, where, True))
    return parts
