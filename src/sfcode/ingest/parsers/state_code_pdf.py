"""Parser for the 2025 California state code PDFs (``format = state_code_pdf``).

Files: ``gov.ca.bsc.*.2025.pdf`` (G04, G07, G09).

Splitting:

- A section heading is an optional agency marker, the section number and a title ending
  in a period: ``[F] 916.5 Emergency and standby power.`` Parent headings look like
  ``SECTION 917—MASS NOTIFICATION SYSTEMS``, with an agency marker before or after the
  number (``SECTION [F] 426—…``, ``SECTION 1224 [OSHPD 1]—HOSPITALS``) and a dash, an en
  dash or a hyphen before the title.
- Section numbers come in several shapes: ``1604A.3``, ``11B-208.3.2``, ``J101.1``,
  ``4.106.4.2``, with a period after them now and then (``408.16.``) and a lowercase
  letter in California-only variants (``3002.4a``).
- Some sections start without a ``SECTION`` line (all of Chapter 31F, ``11B-102`` after
  ``11B-101``): a bold number of the same chapter starts a new section.
- Definitions (Section 202 and other sections titled "Definitions"): one chunk per term,
  the term as the last entry of ``heading_path``.
- The adoption matrix table at the start of each chapter is not chunked.

Cleaning:

- Stacked fractions extract as run-together digits (7¾ becomes ``73/4``); detect them by
  font size or position and write ``7 3/4``. Other superscripts and subscripts are written
  with ``^`` and ``_`` (``ft^2``, ``(457 mm)^5``).
- The legislative notes at the end of a section (``Authority cited—…``, ``Reference—…``,
  ``Note: Authority cited: …``) are dropped.

Citation: ``pdf_page`` is the 1-based page where the chunk starts and fills
``{pdf_page_minus_1}`` in the template; ``printed_page`` is the page number printed in the
footer, e.g. ``10-30``.

Layout of these PDFs (measured on all four files, 2026-11-11):

- One text column, 612 x 792 points. Body text is 9.5 pt; table text 8.5 pt and table
  notes 7 pt (kept as extracted); the running header (chapter name, 8 pt) is above
  ``_BODY_TOP`` and the footer (printed page, book title, copyright line) below
  ``_BODY_BOTTOM``.
- A stacked fraction is a small raised numerator, a normal-size ``/`` and a small lowered
  denominator (about 5.7 pt): ``7``, ``3``, ``/``, ``4`` become ``7 3/4``. A small char
  joins the line of the nearest normal char, so a numerator printed close to the line
  above stays in its own line. Fractions typed at full size (``11/4`` in the wildland
  code) cannot be told apart from text and stay.
- Revision bars (``>`` in Times-Roman) sit in the margin, left of ``_LEFT_EDGE``.
- A chapter starts on a page with the chapter number or appendix letter in 34 pt, the
  word ``CHAPTER`` or ``APPENDIX`` in 11 pt and the title in 14 pt, followed by "User
  notes" in 8 pt (ICC commentary, not code text, dropped).
- Not chunked: pages before the first chapter (cover, preface, contents; their footers
  carry roman numerals or nothing), pages headed ``... MATRIX ADOPTION TABLE``, the index
  (``INDEX-n`` footers) and the history notes (``HIST-n``), figure captions
  (``FIGURE ...``) and text drawn inside images.
- Body text between a chapter's first page and its first ``SECTION`` (e.g. "The provisions
  contained in this appendix are not mandatory unless ..."), and chapters with no
  ``SECTION`` at all (Chapter 35 Referenced Standards, a "Reserved" chapter, the CALGreen
  forms in Chapter 8) become a section numbered with the chapter number or appendix
  letter as printed, titled with the chapter title: ``section`` ``35``, ``section_title``
  ``Referenced Standards``.
- Body text right under a ``SECTION`` heading, before any numbered section (the
  definitions of Section 202), becomes a section with the ``SECTION`` number and title.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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

# --- page geometry, in PDF points from the top-left corner (pages are 612 x 792) ---------
_BODY_TOP = 36  # running header above this line
_BODY_BOTTOM = 745  # footer and copyright line below it
_LEFT_EDGE = 30  # revision bars in the margin left of this
_RIGHT_EDGE = 582  # and right of this
_SMALL = 6.5  # chars below this size are fraction parts or footnote marks, set on no line
_FOOTER_SIZE = 7.5  # footer text this small ("EMERGENCY SUPPLEMENT-BLUE") is not read
_SCRIPT_RATIO = 0.8  # chars smaller than this share of their line's size are scripts
_SCRIPT_REACH = 4  # points above and below a line within which a small char may join it
_SCRIPT_CHARS = 6  # a "line" of at most this many script chars is part of a nearby line
_SCRIPT_JOIN = 8  # points between the tops of a script line and the line it joins
_OVERLAY_CHARS = 10  # chars in each of two runs printed over each other in one line
_OVERLAY_TOP = 0.5  # points: chars of one run have tops this close
_BIG = 20  # chapter number or appendix letter on a chapter's first page
_OPENER_BOTTOM = 100  # the chapter number, word and title are above this line
_LINE_TOLERANCE = 2.5  # chars whose tops differ by less than this are on one line
_PARAGRAPH_GAP = 1.7  # a line gap over this many times the font size starts a paragraph
_HEADING_ONLY_TOKENS = 20  # parent sections with less body than this join heading_path
_BODY_SIZE = 9  # body text is 9.5 pt, table text 8.5 pt and smaller
_CHECKLIST_SIZE = 9.9  # DIVISION rows of the A6.505.2 checklist are 10 pt
_BIG_HEADING = 11.5  # centered DIVISION headings are 12 or 14 pt
_TITLE_WORDS = 10  # a first sentence longer than this is body, not a title
_REQUIREMENT = re.compile(r" (?:shall|must|may|is|are|be) ")  # words of a rule, not a title

# printed page in the footer: "10-30 2025 CALIFORNIA ..." or "2025 CALIFORNIA ... 11B-51",
# with "APPENDIX " before the number in appendices
_FOOTER_PAGE = re.compile(
    r"^(?:APPENDIX )?(?P<first>\S+) 2025 CALIFORNIA|CODE (?:APPENDIX )?(?P<last>\S+)$"
)
_CONTENT_PAGE = re.compile(r"^[0-9A-Z][0-9A-Z.]*-\d+$")  # "7-6", "11B-51", "A6.1-8"
_NOT_CONTENT_PAGE = ("INDEX-", "HIST-")
_MATRIX = "MATRIX ADOPTION TABLE"

# agency markers before or after a number: "[F] ", "[BS] ", "[DSA-AC, HCD 1] "
_AGENCY = r"(?:\[[^\]]{1,60}\]\s*)*"
# a section number: "701.1", "1604A.3", "11B-208.3.2", "J101.1", "4.106.4.2", "A6.205.1",
# and California variants with a lowercase letter: "3002.4a", "3002.4.1a"
_NUMBER = r"(?:\d{1,2}[A-Z]-)?[A-Z]{0,2}\d+[A-Z]{0,2}(?:\.\d+[A-Z]{0,2})*[a-z]?"
# "SECTION 1011—STAIRWAYS", "SECTION 11B-404—DOORS, …", "SECTION [F] 426—COMBUSTIBLE DUSTS",
# "SECTION 1224 [OSHPD 1]—HOSPITALS", "SECTION 1225 [OSHPD 2]-SKILLED NURSING …", and with
# only a space: "SECTION A4.701 GENERAL"
_SECTION_HEADING = re.compile(
    rf"^{_AGENCY}SECTION\s+{_AGENCY}(?P<number>{_NUMBER})\s*{_AGENCY}(?:(?:[—–-]\s*|\s+)(?P<title>.*))?$"
)
# a SECTION heading printed as a centered bold number alone, its title on the next line:
# "SECTION 5.508" (matched above, with no dash), "A6.209 [OSHPD 1, 2 & 4]" (no SECTION)
_BARE_SECTION = re.compile(rf"^{_AGENCY}(?P<number>{_NUMBER})\s*{_AGENCY}$")
_CENTERED = 150  # points: a heading line starting this far right is centered
_NOTES_SIZE = (7.75, 8.25)  # ICC "User notes" are 8 pt
_CONTENTS = re.compile(r"^table of contents$", re.IGNORECASE)
# "Division I Table of Contents" (Chapter 11A prints its first two in mixed case)
_CONTENTS_LINE = re.compile(r"^division\s+\S+\s+table of contents$", re.IGNORECASE)
_RESERVED = re.compile(r"^\(?RESERVED\)?\.?$")
# "DIVISION 5.1 – PLANNING AND DESIGN", "DIVISION 1: APPLICATION AND ADMINISTRATION",
# "DIVISION II SCOPE AND ADMINISTRATION": a group of SECTIONs inside a chapter
# (a number with a digit, or a roman numeral, so a term "DIVISION OF THE STATE …" is none)
_DIVISION = re.compile(
    r"^DIVISION\s+(?P<number>[A-Z]?\d[0-9A-Z.]*|[IVX]+)\b\s*[:–—-]?\s*(?P<title>.*)$"
)
# a bold start that is only a number, its title (or body) in a regular font:
# "1231.6.7 Fire alarm systems. …", "455.2. For purposes of clarification, …"
_BOLD_NUMBER = re.compile(rf"^{_AGENCY}(?P<number>{_NUMBER})\.?$")
# "[F] 916.5 Emergency and standby power.", also "408.16. Vehicle sallyports."
_CLAUSE_HEADING = re.compile(rf"^{_AGENCY}(?P<number>{_NUMBER})\.?\s+(?P<rest>\S.*)$")
# the number of a whole section, the part before the first period: "426", "3101F", "11B-102"
_SECTION_NUMBER = re.compile(r"^(?:\d{1,2}[A-Z]-\d{3,}|[A-Z]{1,2}\d{3,}|\d{3,}[A-Z]?)$")
# paragraphs that cite the state law a section rests on; not code text
_AUTHORITY = ("Authority cited", "Reference—", "References—", "Note: Authority", "NOTE: Authority")
_DEFINITIONS = ("definitions", "definition")
# characters drawn from symbol fonts (Unicode private use area) and the box "□": checklist
# checkboxes, not text
_GLYPH = re.compile("[\ue000-\uf8ff\u25a1]")
# a section of the California Code of Regulations quoted in the wildland code's Appendix H:
# "1270.01 Definitions.", "1299.02 Definitions."
_CCR = re.compile(r"^\d{4}\.\d{2}$")  # section titles whose body is a list of terms

# words kept lowercase inside a title-cased heading (unless first)
_SMALL_WORDS = frozenset(
    "a an and as at but by for from in into nor of on or per than the to via vs with".split()
)


@dataclass
class _Line:
    """One line of body text on a page, in reading order."""

    text: str
    page: int  # 1-based PDF page
    x0: float
    top: float
    size: float  # font size of most of the line
    bold: str  # the leading run of bold text, "" when the line starts in a regular font
    x1: float = 0.0
    short: bool = False  # ends well before the right edge of the text: a paragraph's end


@dataclass
class _Page:
    """What the parser needs from one PDF page."""

    number: int  # 1-based PDF page
    printed: str | None  # printed page number from the footer, e.g. "10-30"
    lines: list[_Line]
    chapter: str | None = None  # "Chapter 7 Fire and Smoke Protection Features" on openers
    is_matrix: bool = False


@dataclass
class _Clause:
    """One numbered section with its body, before it is split into chunks."""

    number: str
    title: str
    heading_path: tuple[str, ...]  # chapter and SECTION headings above it
    page: int
    printed: str | None
    paragraphs: list[list[_Line]] = field(default_factory=list)
    # printed page number of every PDF page the section runs over, for the parts after
    # the first one, which can start on a later page
    printed_pages: dict[int, str | None] = field(default_factory=dict)
    whole_chapter: bool = False  # the text before a chapter's first SECTION: no parent


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one 2025 state code PDF in document order."""
    import pdfplumber  # imported here: only this parser needs it, and it is slow to import

    with pdfplumber.open(path) as pdf:
        pages = list(_content_pages(_read_page(page) for page in pdf.pages))
    # how this file spells hyphenated pairs, to tell "fire-" "resistance" from "maxi-" "mum"
    counts = count_hyphens("\n".join(line.text for page in pages for line in page.lines))
    yield from _chunks(row, list(_clauses(pages)), counts)


# --- step 1: PDF page -> lines ------------------------------------------------------------


def _read_page(page: Any) -> _Page:
    """Read one pdfplumber page: footer page number, chapter opener and body lines."""
    # The copyright line in the footer prints some letters twice ("RESEREVFEFDE"): dedupe the
    # footer only. dedupe_chars() costs about 0.5 s a page, and no body text was found
    # printed twice (50 random pages of two volumes, 2026-11-26).
    bottom = page.crop((0, _BODY_BOTTOM, page.width, page.height)).dedupe_chars()
    footer_chars = [c for c in bottom.chars if c["top"] > _BODY_BOTTOM]
    images = [(i["x0"], i["top"], i["x1"], i["bottom"]) for i in page.images]
    body: list[dict[str, Any]] = []
    for char in page.chars:
        if not char.get("upright", True):  # rotated "(cont'd)" labels beside tables
            continue
        if char["top"] > _BODY_BOTTOM:
            continue  # read from the deduplicated footer below
        if char["top"] < _BODY_TOP:
            continue  # running header
        elif char["x0"] < _LEFT_EDGE or char["x1"] > _RIGHT_EDGE:
            continue  # revision bar
        elif _GLYPH.match(char["text"]):
            continue  # Wingdings checkboxes and Symbol-font brackets in checklists
        else:
            body.append(char)

    # only normal-size text: the 6 pt "EMERGENCY SUPPLEMENT-BLUE" under the page number
    # would otherwise join its line
    footer = [c for c in footer_chars if c["size"] >= _FOOTER_SIZE and c.get("upright", True)]
    footer_lines = [_line_text(chars) for chars in _group_lines(footer)]
    result = _Page(number=page.page_number, printed=_printed_page(footer_lines), lines=[])
    # the chapter number sits on a decorative image, so look before dropping image text
    result.chapter = _chapter_heading(body)
    if result.chapter is not None:
        # drop the opener's own lines and its 8 pt "User notes"
        body = [c for c in body if c["size"] < 10.5]
    body = [c for c in body if not any(_inside(c, box) for box in images)]  # figure text
    in_notes = False  # inside an ICC "User notes" block, which is dropped
    for chars in _group_lines(body):
        line = _make_line(chars, page.page_number)
        # "User notes:" and the 8 pt lines right under it are ICC commentary, on a chapter's
        # first page and in Chapter 1; other 8 pt text (the A6.505.2 checklist) stays
        if line.text.startswith("User notes"):
            in_notes = True
        if in_notes and _NOTES_SIZE[0] <= line.size <= _NOTES_SIZE[1]:
            continue
        in_notes = False
        if _MATRIX in line.text:
            result.is_matrix = True
        result.lines.append(line)
    # body lines are justified: a line ending well short of the widest one ends a paragraph
    right = max((line.x1 for line in result.lines), default=0.0)
    for line in result.lines:
        line.short = line.x1 < right - 20
    return result


def _inside(char: dict[str, Any], box: tuple[float, float, float, float]) -> bool:
    """Whether the middle of ``char`` is inside ``box`` (x0, top, x1, bottom)."""
    x = (char["x0"] + char["x1"]) / 2
    y = (char["top"] + char["bottom"]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _group_lines(
    chars: Iterable[dict[str, Any]], tolerance: float = _LINE_TOLERANCE
) -> list[list[dict[str, Any]]]:
    """Group chars into lines, top to bottom, each sorted left to right.

    Lines are formed from normal-size chars whose tops differ by less than ``tolerance``.
    A small char (fraction part, footnote mark) joins the line of the normal char nearest
    to it, among the lines whose height range (widened by ``_SCRIPT_REACH``) holds its
    middle. Nearest, not first: the raised numerator of ``4½`` can sit as close to the
    line above as to its own, and joined to the heading above it turned ``1607.19.2`` into
    ``16071.19.2``.
    """
    chars = list(chars)  # read twice below
    normal = sorted((c for c in chars if c["size"] >= _SMALL), key=lambda c: (c["top"], c["x0"]))
    lines: list[list[dict[str, Any]]] = []
    for char in normal:
        if lines and abs(char["top"] - lines[-1][0]["top"]) < tolerance:
            lines[-1].append(char)
        else:
            lines.append([char])
    lines = _with_script_lines(lines)
    for char in chars:
        if char["size"] >= _SMALL:
            continue
        home = _nearest_line(char, lines)
        if home is None:
            lines.append([char])  # a label on its own, e.g. inside a drawing
        else:
            home.append(char)
    lines.sort(key=lambda line: min(c["top"] for c in line))
    return [_without_overlay(sorted(line, key=lambda c: c["x0"])) for line in lines]


def _with_script_lines(lines: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    """Join a "line" of a few script chars back into the line it is a script of.

    A 7 pt subscript sits low enough to start a line of its own (``2`` of ``CO2``). A line
    of at most ``_SCRIPT_CHARS`` chars, all smaller than ``_SCRIPT_RATIO`` of a line whose
    top is within ``_SCRIPT_JOIN`` points, joins that line. Whole lines of small text, such
    as 7 pt table notes, are longer and stay.
    """
    lines.sort(key=lambda line: min(c["top"] for c in line))
    kept: list[list[dict[str, Any]]] = []
    scripts = []
    for line in lines:
        letters = [c for c in line if c["text"].strip()]
        if 0 < len(letters) <= _SCRIPT_CHARS:
            scripts.append(line)
        else:
            kept.append(line)
    for line in scripts:
        size = max(c["size"] for c in line)
        top = min(c["top"] for c in line)
        best = None
        for other in kept:
            other_size, _ = _main_size(other)
            distance = abs(min(c["top"] for c in other) - top)
            if size < _SCRIPT_RATIO * other_size and distance <= _SCRIPT_JOIN:
                if best is None or distance < best[0]:
                    best = (distance, other)
        if best is None:
            kept.append(line)
        else:
            best[1].extend(line)
    return kept


def _without_overlay(line: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one of two copies of a text printed over each other in one line.

    The continued caption of Table 506.2 (pages 231–232 of volume 1) is printed twice, 1.3
    points apart and shifted sideways; joined as one line their letters interleave ("TABLE
    T5A0B6.L2E—"). When a line holds two runs of normal-size chars at different heights,
    each of at least ``_OVERLAY_CHARS`` chars, and the chars of the shorter run lie on top
    of chars of the longer one, only the longer run is kept.
    """
    runs: list[list[dict[str, Any]]] = []  # chars whose tops are within _OVERLAY_TOP
    for char in sorted(line, key=lambda c: c["top"]):
        if char["size"] < _SMALL or not char["text"].strip():
            continue
        if runs and char["top"] - runs[-1][-1]["top"] <= _OVERLAY_TOP:
            runs[-1].append(char)
        else:
            runs.append([char])
    big = sorted((r for r in runs if len(r) >= _OVERLAY_CHARS), key=len, reverse=True)
    if len(big) < 2:
        return line
    first, second = big[0], big[1]
    # on top of each other: most chars of the second run cover a char of the first. Italic
    # words sit a little higher than regular ones in the same line, but beside them, not on
    # top: their extents overlap while no char covers another.
    covered = 0
    for char in second:
        for other in first:
            shared = min(char["x1"], other["x1"]) - max(char["x0"], other["x0"])
            if shared > 0.3 * (char["x1"] - char["x0"]):
                covered += 1
                break
    if covered < 0.8 * len(second):
        return line
    keep = {id(c) for c in first}
    low, high = min(c["top"] for c in second), max(c["top"] for c in second)
    # drop the copy's spaces as well as its letters, or they split the kept words apart
    return [
        c
        for c in line
        if id(c) in keep or c["size"] < _SMALL or not low - 0.01 <= c["top"] <= high + 0.01
    ]


def _nearest_line(
    char: dict[str, Any], lines: Sequence[list[dict[str, Any]]]
) -> list[dict[str, Any]] | None:
    """The line holding the normal char closest to ``char``, or ``None`` if none is near."""
    x = (char["x0"] + char["x1"]) / 2
    y = (char["top"] + char["bottom"]) / 2
    best, best_distance = None, float("inf")
    for line in lines:
        top = min(c["top"] for c in line) - _SCRIPT_REACH
        bottom = max(c["bottom"] for c in line) + _SCRIPT_REACH
        if not top <= y <= bottom:
            continue
        for other in line:
            dx = (other["x0"] + other["x1"]) / 2 - x
            dy = (other["top"] + other["bottom"]) / 2 - y
            distance = dx * dx + dy * dy  # squared: only the order matters
            if distance < best_distance:
                best, best_distance = line, distance
    return best


def _line_text(chars: Sequence[dict[str, Any]]) -> str:
    """Join the chars of one line, writing stacked fractions and scripts.

    A fraction is small digits, a ``/`` and small digits; a digit right before it is the
    whole number and gets a space: ``7 3/4``. Any other run of chars smaller than
    ``_SCRIPT_RATIO`` of the line's own size is a superscript (``^``) when its middle sits
    above the line's middle, else a subscript (``_``): ``ft^2``, ``(457 mm)^5``. A space
    is added where two chars are far apart without a space char.
    """
    size, middle = _main_size(chars)
    out: list[str] = []
    i = 0
    previous: dict[str, Any] | None = None
    in_script = False  # inside a run of script chars, which gets one mark at its start
    while i < len(chars):
        fraction = _fraction_at(chars, i, size)
        if fraction is not None:
            text, i = fraction
            if out and out[-1][-1:].isdigit():
                out.append(" ")
            out.append(text)
            previous, in_script = chars[i - 1], False
            continue
        char = chars[i]
        script = bool(char["text"].strip()) and char["size"] < _SCRIPT_RATIO * size
        if previous is not None and char["text"] != " " and not out[-1].endswith(" "):
            gap = char["x0"] - previous["x1"]
            if gap > 0.25 * max(char["size"], previous["size"]) and not (script and in_script):
                out.append(" ")
        if script and not in_script and out and not out[-1].endswith(" "):
            raised = (char["top"] + char["bottom"]) / 2 < middle
            out.append("^" if raised else "_")
        if char["text"].strip():
            in_script = script
        out.append(char["text"])
        previous = char
        i += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _main_size(chars: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """The most common font size in a line and the middle height of chars that size."""
    sizes = [round(c["size"], 1) for c in chars if c["text"].strip()]
    if not sizes:
        return 0.0, 0.0
    size = max(set(sizes), key=sizes.count)
    middles = [(c["top"] + c["bottom"]) / 2 for c in chars if round(c["size"], 1) == size]
    return size, sorted(middles)[len(middles) // 2]


def _fraction_at(chars: Sequence[dict[str, Any]], i: int, size: float) -> tuple[str, int] | None:
    """If a stacked fraction starts at ``chars[i]``, return its text and the next index.

    Its digits are smaller than ``_SCRIPT_RATIO`` of ``size``, the line's own size.
    """

    def small_digits(j: int) -> int:
        while (
            j < len(chars)
            and chars[j]["size"] < _SCRIPT_RATIO * size
            and chars[j]["text"].isdigit()
        ):
            j += 1
        return j

    end_top = small_digits(i)
    if end_top == i or end_top >= len(chars) or chars[end_top]["text"] != "/":
        return None
    end_bottom = small_digits(end_top + 1)
    if end_bottom == end_top + 1:
        return None
    numerator = "".join(c["text"] for c in chars[i:end_top])
    denominator = "".join(c["text"] for c in chars[end_top + 1 : end_bottom])
    return f"{numerator}/{denominator}", end_bottom


def _make_line(chars: Sequence[dict[str, Any]], page: int) -> _Line:
    """Build a ``_Line`` from its chars: text, position, main font size and bold start.

    The bold start is the run of bold chars the line opens with. Agency markers in front
    count with it whatever their font: ``[BG] 1511.9.5 Roof drainage.`` prints its ``[``
    in a regular font.
    """
    sizes = [c["size"] for c in chars if c["text"].strip()]
    size = max(set(sizes), key=sizes.count) if sizes else 0.0  # the most common size
    bold_chars = []
    leading = True  # still in the agency markers and spaces the line opens with
    in_marker = False  # inside one "[...]" marker
    for char in chars:
        if leading and char["text"] == "[":
            in_marker = True
        if in_marker:
            bold_chars.append(char)
            in_marker = char["text"] != "]"
            continue
        if char["text"].strip():
            leading = False
            if "Bold" not in char["fontname"]:
                break
        bold_chars.append(char)
    if not any("Bold" in c["fontname"] for c in bold_chars):
        bold_chars = []  # only a marker in a regular font: the line does not start bold
    return _Line(
        text=fix_section_spaces(_line_text(chars)),
        page=page,
        x0=chars[0]["x0"],
        top=min(c["top"] for c in chars),
        size=size,
        bold=_line_text(bold_chars) if bold_chars else "",
        x1=max(c["x1"] for c in chars),
    )


def _printed_page(footer_lines: Sequence[str]) -> str | None:
    """Return the printed page number from the footer lines, or ``None`` if there is none."""
    for text in footer_lines:
        match = _FOOTER_PAGE.search(text)
        if match:
            return match["first"] or match["last"]
    return None


def _chapter_heading(chars: Sequence[dict[str, Any]]) -> str | None:
    """Build "Chapter 7 Fire and Smoke Protection Features" from a chapter's first page.

    Returns ``None`` unless the page has a big chapter number or appendix letter next to
    the word ``CHAPTER`` or ``APPENDIX`` (the cover also has big text, but not that word).
    """
    top = [c for c in chars if c["top"] < _OPENER_BOTTOM]  # body text may also be 11 pt
    label = "".join(c["text"] for c in sorted(top, key=lambda c: c["x0"]) if c["size"] >= _BIG)
    word = "".join(c["text"] for c in top if 10.5 <= c["size"] < 11.75)
    word = re.sub(r"\[[^\]]*\]|\s", "", word)  # "[A] APPENDIX" on Appendix O
    if not label.strip() or word not in ("CHAPTER", "APPENDIX"):
        return None
    kind = word.capitalize()  # "Chapter" or "Appendix"
    # the title is 14 pt, or 12 pt when long (Chapter 11B); letters of one title line can
    # sit up to 3 points apart ("FIRE-SMART" on Appendix F)
    title_chars = [c for c in top if 11.75 <= c["size"] < _BIG]
    title_lines = _group_lines(title_chars, tolerance=6)
    title = " ".join(_line_text(line) for line in title_lines)
    return f"{kind} {label.strip()} {_title_case(title)}".strip()


def _title_case(text: str) -> str:
    """Write an all-caps heading in title case: ``MEANS OF EGRESS`` -> ``Means of Egress``.

    Words with digits, agency markers in brackets and short words in parentheses
    (``(LRA)``) keep their case; small words such as ``of`` and ``and`` are lowercase.
    """
    words = []
    for n, word in enumerate(text.split()):
        core = word.strip("()[],.;:")
        if any(ch.isdigit() for ch in word) or word.startswith("[") or word.endswith("]"):
            words.append(word)
        elif word.startswith("(") and len(core) <= 4:
            words.append(word)
        elif n > 0 and word.lower() in _SMALL_WORDS:
            words.append(word.lower())
        else:
            # capitalize each part of hyphenated or slashed words: "Fire-Resistance"
            words.append(re.sub(r"[A-Za-z]+", lambda m: m[0].capitalize(), word.lower()))
    return " ".join(words)


# --- step 2: pages -> numbered sections ---------------------------------------------------


def _content_pages(pages: Iterable[_Page]) -> Iterator[_Page]:
    """Yield the pages that hold code text, from the first chapter's first page on.

    A page without a footer (a chapter's first page, a blank page) counts as content once
    the first chapter has started.
    """
    started = False
    for page in pages:
        if page.chapter is not None:
            started = True
        if not started or page.is_matrix:
            continue
        printed = page.printed
        if printed is not None and (
            printed.startswith(_NOT_CONTENT_PAGE) or not _CONTENT_PAGE.match(printed)
        ):
            continue  # index, history notes or front matter
        yield page


def _clauses(pages: Iterable[_Page]) -> Iterator[_Clause]:
    """Group the lines of the content pages into numbered sections, in document order."""
    chapter: str | None = None
    section: tuple[str, str] | None = None  # number and heading of the current SECTION
    clause: _Clause | None = None
    previous: _Line | None = None
    pending_section_title = False  # a SECTION title can wrap onto a second line
    division: str | None = None  # "Division 5.1 Planning and Design" in CALGreen chapters
    division_parts = ("", "")  # its number and title: "5.1", "Planning and Design"
    pending_division_title = False  # a DIVISION title can be on the next line
    in_contents = False  # inside a division's table of contents, which is dropped

    for page in pages:
        if page.chapter is not None:
            if clause is not None:
                yield clause
            chapter, section, clause, previous = page.chapter, None, None, None
            division, division_parts = None, ("", "")
        for line in page.lines:
            if line.bold.startswith("FIGURE ") or line.text.startswith("FIGURE "):
                previous = None
                continue

            # SECTION in a smaller size is table text: "SECTION 716" in Table 1010.2.4
            heading_size = line.bold and line.size >= _BODY_SIZE
            match = _SECTION_HEADING.match(line.text) if heading_size else None
            if match is None and heading_size and line.x0 > _CENTERED:
                match = _BARE_SECTION.match(line.text)
            if match:
                if clause is not None:
                    yield clause
                title = match.groupdict().get("title") or ""
                heading = f"Section {match['number']} {_title_case(title)}".strip()
                section, clause, previous = (match["number"], heading), None, None
                pending_section_title = True  # the title may go on in the next line
                in_contents = False  # a table of contents ends at the first SECTION
                continue
            if pending_section_title and section and _continues_title(line):
                # "SECTION 1.10—DEPARTMENT OF HEALTH CARE ACCESS AND" / "INFORMATION/…"
                heading = f"{section[1]} {_title_case(line.text)}"
                section = (section[0], heading)
                continue
            pending_section_title = False
            if pending_division_title and _continues_title(line):
                # "DIVISION II" / "SCOPE AND ADMINISTRATION"
                division = f"{division} {_title_case(line.text)}"
                division_parts = (division_parts[0], _title_case(line.text))
                continue
            pending_division_title = False
            if in_contents:
                continue  # a division's table of contents, up to the next SECTION: not code

            divided = _DIVISION.match(line.text) if line.bold else None
            if (divided and _CONTENTS.match(divided["title"])) or _CONTENTS_LINE.match(line.text):
                # "DIVISION III Table of Contents" right after the real heading (Chapter 11A)
                in_contents, previous = True, None
                continue
            if divided and _is_division_size(line.size):
                # "DIVISION 5.1 – PLANNING AND DESIGN": a level between chapter and SECTION
                if clause is not None:
                    yield clause
                title = _title_case(divided["title"])
                division = f"Division {divided['number']} {title}".strip()
                # "5.1" and "A6.1" name their chapter; "I" or "1" alone would repeat across
                # chapters (Chapter 1 Division I, Appendix I): "1-I", "11B-1"
                label = _chapter_parts(chapter)[0] if chapter else ""
                own = (
                    divided["number"]
                    if "." in divided["number"]
                    else f"{label}-{divided['number']}"
                )
                division_parts = (own, title or division)
                section, clause, previous = None, None, None
                pending_division_title = not title  # "DIVISION II", title on the next line
                in_contents = False
                continue

            heading = _clause_heading(line, section[0] if section else None)
            if heading is None and chapter is not None:
                # a section of this chapter printed without a SECTION line: all of
                # Chapter 31F ("3101F.1 Authority."), "11B-102 …" right after 11B-101
                heading = _clause_heading(line, _new_section(line, chapter))
                if heading is not None:
                    number = _new_section(line, chapter)
                    section = (number, f"Section {number}")
            if heading is not None:
                if clause is not None:
                    yield clause
                number, title, body = heading
                clause = _Clause(
                    number=number,
                    title=title,
                    heading_path=tuple(h for h in (chapter, division, section and section[1]) if h),
                    page=line.page,
                    printed=page.printed,
                )
                previous = None
                if body:
                    line = _Line(body, line.page, line.x0, line.top, line.size, "")
                else:
                    continue

            if clause is None and section is not None:
                # body right under a SECTION heading with no numbered section, such as
                # the definitions in Section 202: the SECTION itself is the section
                clause = _Clause(
                    number=section[0],
                    title=_section_title(section[1]),
                    heading_path=tuple(h for h in (chapter, division) if h),
                    page=line.page,
                    printed=page.printed,
                )
            elif clause is None:
                if chapter is None:
                    continue
                # chapter text before its first SECTION ("The provisions contained in this
                # appendix are not mandatory unless ..."), or a chapter without SECTIONs
                # (Chapter 35 Referenced Standards): the chapter itself is the section.
                # Text between a DIVISION heading and its first SECTION is the division's.
                number, title = division_parts if division else _chapter_parts(chapter)
                clause = _Clause(
                    number=number,
                    title=title,
                    heading_path=(chapter,) if division else (),
                    whole_chapter=True,
                    page=line.page,
                    printed=page.printed,
                )
            if previous is None or _starts_paragraph(line, previous):
                clause.paragraphs.append([])
            clause.paragraphs[-1].append(line)
            clause.printed_pages.setdefault(line.page, page.printed)
            previous = line
    if clause is not None:
        yield clause


def _clause_heading(line: _Line, section: str | None) -> tuple[str, str, str] | None:
    """If ``line`` starts a numbered section, return its number, title and rest of the line.

    The number must be bold and belong to the current SECTION (``1011.5.2`` under
    ``SECTION 1011``), so bold list items (``1.``) and numbers in tables are not headings.
    The title is the bold text after the number, without its final period.
    """
    if section is None or not line.bold:
        return None
    quoted = _CLAUSE_HEADING.match(line.bold)
    if quoted and _CCR.match(quoted["number"]) and line.size >= _BODY_SIZE:
        section = quoted["number"]  # a state regulation quoted in Appendix H: its own section
    only_number = _BOLD_NUMBER.match(line.bold.strip())
    if only_number:
        number = only_number["number"]
        if number != section and not number.startswith(section + "."):
            return None
        return number, *_regular_title(line.text, line.bold.strip())
    match = _CLAUSE_HEADING.match(line.bold)
    if match is None:
        return None
    number = match["number"]
    if number != section and not number.startswith(section + "."):
        return None
    title = match["rest"].strip()
    if not title.endswith("."):
        # the bold title runs on past the period ("Scope. [HCD]") or the line holds no
        # period at all; keep up to the last period of the bold run, if any
        cut = title.rfind(". ")
        title = title[: cut + 1] if cut >= 0 else title
    title = title.rstrip(".").strip()
    if not title:
        return None
    # the body is what follows the bold title in the full line text
    start = line.text.find(title)
    rest = line.text[start + len(title) :].lstrip(".").strip() if start >= 0 else ""
    return number, title, rest


def _continues_title(line: _Line) -> bool:
    """Whether ``line`` is the second line of a SECTION or DIVISION title.

    It is all bold, in capitals, at body size or larger, and starts with no number or
    heading word of its own (a numbered section, ``SECTION``, ``DIVISION``).
    """
    text = line.text.strip()
    if not text or line.size < _BODY_SIZE or line.bold.strip() != text or not text.isupper():
        return False
    if _RESERVED.match(text):
        return False  # "(RESERVED)" is the body of a reserved section, which stays a chunk
    first = text.split()[0]
    return not (any(ch.isdigit() for ch in first) or first in ("SECTION", "DIVISION"))


def _is_division_size(size: float) -> bool:
    """Whether a DIVISION line of this size is a heading, not a row of a checklist.

    Headings are 9.5 pt (left-aligned in the CALGreen appendices) or 12 to 14 pt (centered).
    Checklists repeat their division names as rows: 8.5 pt in most, 10 pt in the A6.505.2
    checklist (pages 270 to 272 of the green code).
    """
    return _BODY_SIZE <= size < _CHECKLIST_SIZE or size >= _BIG_HEADING


def _regular_title(text: str, bold: str) -> tuple[str, str]:
    """Title and body of a heading whose number alone is bold.

    The first sentence is the title when it is short and states no requirement
    (``1231.6.7 Fire alarm systems.``); otherwise the section has no title and the whole
    sentence is body (``455.2. For purposes of clarification, …``): the title is ``""``.
    """
    rest = text[len(bold) :].strip() if text.startswith(bold) else text.split(" ", 1)[-1]
    first, _, after = rest.partition(". ")
    words = first.split()
    if first and len(words) <= _TITLE_WORDS and not _REQUIREMENT.search(f" {first} "):
        return first.rstrip("."), after.strip()
    return "", rest


def _new_section(line: _Line, chapter: str) -> str | None:
    """The whole-section number a bold line starts with, if it is a section of ``chapter``.

    ``3101F.1`` gives ``3101F`` in Chapter 31F, ``11B-102`` gives itself in Chapter 11B,
    ``426.1`` gives ``426`` in Chapter 4, ``A101.1`` gives ``A101`` in Appendix A. Numbers
    of other documents quoted in an amendment (ASCE 7 ``12.3.3.1``, NFPA 72 ``29.11.3.4``)
    have fewer digits than a section of the chapter and give ``None``. CALGreen sections
    are ``<chapter>.<3 digits>``: ``A4.701.1`` gives ``A4.701`` in Appendix A4.
    """
    if line.size < _BODY_SIZE:
        return None  # a bold number in a table row, not a heading
    bold = line.bold.strip()
    match = _BOLD_NUMBER.match(bold) or _CLAUSE_HEADING.match(bold) if bold else None
    if match is None:
        return None
    number = match["number"]
    label = _chapter_parts(chapter)[0]  # "31F", "11B", "4", "A", "A4"
    # CALGreen numbers a section "<chapter>.<3 digits>": "A4.701.1" is in A4.701, "5.508.1"
    # in 5.508
    green = ".".join(number.split(".")[:2])
    if number.startswith(label + ".") and re.fullmatch(r"[A-Z]?\d+\.\d{3}", green):
        return green
    base = number.split(".")[0]
    if not _SECTION_NUMBER.match(base):
        return None
    if "-" in base:
        return base if base.split("-")[0] == label else None
    letters = re.match(r"[A-Z]*", base)[0]  # "A" of "A101"
    if letters:
        return base if letters == label else None
    digits = re.match(r"\d+", base)[0]  # "3101" of "3101F"
    label_digits = re.match(r"\d*", label)[0]
    same_suffix = base[len(digits) :] == label[len(label_digits) :]  # "F" of 31F and 3101F
    if label_digits and digits.startswith(label_digits) and same_suffix:
        return base if len(digits) == len(label_digits) + 2 else None
    return None


def _chapter_parts(heading: str) -> tuple[str, str]:
    """``Chapter 35 Referenced Standards`` -> ``("35", "Referenced Standards")``.

    The number is the chapter number or appendix letter as printed (``35``, ``11B``,
    ``A``); a heading without a title gives the heading itself as the title.
    """
    parts = heading.split(" ", 2)
    return parts[1], parts[2] if len(parts) > 2 else heading


def _section_title(heading: str) -> str:
    """``Section 202 Definitions`` -> ``Definitions``."""
    return heading.split(" ", 2)[2] if heading.count(" ") >= 2 else heading


def _starts_paragraph(line: _Line, previous: _Line) -> bool:
    """Whether ``line`` starts a new paragraph after ``previous``.

    A line with a bold start (``Exception:``, a defined term) always does, and so does a
    line after a short one: the text is justified, so only a paragraph's last line ends
    short of the right edge. Line spacing alone is not enough (11 to 13 points inside a
    paragraph, 12 to 15 between paragraphs), so only a clearly larger gap counts. A page
    break alone does not, so a paragraph continued on the next page stays whole.
    """
    if line.bold or previous.short:
        return True
    if line.page != previous.page:
        return False
    return line.top - previous.top > _PARAGRAPH_GAP * max(line.size, previous.size)


# --- step 3: numbered sections -> chunks --------------------------------------------------


@dataclass
class _Text:
    """One paragraph of a section, ready to be packed into chunks."""

    text: str
    page: int  # PDF page of its first line
    term: str | None = None  # the defined term it starts with, in a definitions section


def _texts(clause: _Clause, counts: HyphenCounts) -> list[_Text]:
    """The section's paragraphs as text, without the legislative notes at its end."""
    texts = []
    for lines in clause.paragraphs:
        text = paragraph_text([line.text for line in lines], counts)
        if not text or text.startswith(_AUTHORITY):
            continue
        texts.append(_Text(text, lines[0].page, _defined_term(lines[0].bold)))
    return texts


def _defined_term(bold: str) -> str | None:
    """The term a definition starts with: ``[BE] DIRECT ACCESS.`` -> ``DIRECT ACCESS``.

    A term is the bold start up to its first period, without agency markers, and in
    capitals: the run of words with no lowercase letter (``ESSENTIAL EQUIPMENT [DSA-SS]
    means`` -> ``ESSENTIAL EQUIPMENT``). ``Exception:``, ``Note:`` and sub-terms such as
    ``Specified.`` are not terms.
    """
    term = re.sub(r"\[[^\]]*\]", " ", bold)
    term = re.split(r"\.(?:\s|$)", term, maxsplit=1)[0]
    words = []
    for word in term.split():
        if any(ch.islower() for ch in word):
            break
        words.append(word)
    term = " ".join(words).rstrip(",;:")
    if sum(ch.isalpha() for ch in term) < 2:
        return None
    return term


def _groups(clause: _Clause, texts: Sequence[_Text]) -> list[tuple[str | None, list[_Text]]]:
    """Split a section's paragraphs into the groups that are chunked on their own.

    In a definitions section each term with the paragraphs under it is a group, named by
    its term; a lead-in ending in a colon stays with the term after it. Any other section
    is one group with no name.
    """
    if clause.title.lower() not in _DEFINITIONS or not any(t.term for t in texts):
        return [(None, list(texts))]
    groups: list[tuple[str | None, list[_Text]]] = []
    for text in texts:
        lead_in = groups and groups[-1][1][-1].text.endswith(":")
        if text.term and not lead_in:
            groups.append((text.term, [text]))
        elif groups:
            groups[-1][1].append(text)
        else:
            groups.append((None, [text]))  # text before the first term
    return groups


def _with_parents(path: Sequence[str], parents: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """Add the heading-only parents to ``path``; a parent that is the SECTION itself merges.

    When a SECTION's own short body is the heading-only parent (``449`` under ``SECTION 449``),
    its body is added to the ``Section 449 …`` entry instead of repeating the heading:
    ``Section 449 Public Libraries [SL and SFM]: Public libraries funded …``.
    """
    entries = list(path)
    for number, heading in parents:
        prefix = f"Section {number}"
        same = [
            i
            for i, entry in enumerate(entries)
            if entry == prefix or entry.startswith(prefix + " ")
        ]
        _, _, body = heading.partition(": ")
        if same and body:
            entries[same[-1]] = f"{entries[same[-1]]}: {body}"
        elif not same:
            entries.append(heading)
    return tuple(entries)


def _chunks(row: ManifestRow, clauses: Sequence[_Clause], counts: HyphenCounts) -> Iterator[Chunk]:
    """Turn numbered sections into chunks.

    A section with under ``_HEADING_ONLY_TOKENS`` tokens of body and subsections after it
    is not a chunk: ``"<number> <title>: <body>"`` goes into the ``heading_path`` of every
    subsection under it. Each part cites the page it starts on.
    """
    copied = manifest_fields(row)
    make_ids = ChunkIdMaker(row.file_id)
    parents: list[tuple[str, str]] = []  # heading-only sections above the current one
    for n, clause in enumerate(clauses):
        texts = _texts(clause, counts)
        body = " ".join(t.text for t in texts)
        # keep only the parents this section is a subsection of
        parents = [p for p in parents if clause.number.startswith(p[0] + ".")]
        following = clauses[n + 1].number if n + 1 < len(clauses) else ""
        has_subsections = following.startswith(clause.number + ".")
        if (
            has_subsections
            and not clause.whole_chapter
            and count_tokens(body) < _HEADING_ONLY_TOKENS
        ):
            heading = f"{clause.number} {clause.title}".strip()  # title can be ""
            parents.append((clause.number, f"{heading}: {body}" if body else heading))
            continue

        above = _with_parents(clause.heading_path, parents)
        pieces: list[tuple[str, int, tuple[str, ...]]] = []  # text, page, heading_path
        for term, group in _groups(clause, texts):
            paragraphs = [t.text for t in group]
            parts = split_long(paragraphs)
            pages = part_pages(parts, [(t.text, t.page) for t in group])
            path = (*above, term) if term else above
            pieces.extend((part, page, path) for part, page in zip(parts, pages, strict=True))
        if not pieces:
            pieces = [(clause.title, clause.page, above)]  # a section with only a title
        ids = make_ids.ids(clause.number, f"p{clause.page}", len(pieces))
        for chunk_id, (text, page, path) in zip(ids, pieces, strict=True):
            citation = Citation(
                url=fill_url(row.citation_url_template, pdf_page=page),
                pdf_page=page,
                printed_page=clause.printed_pages.get(page, clause.printed),
            )
            yield Chunk(
                chunk_id=chunk_id,
                **copied,
                section=clause.number,
                section_title=clause.title,
                heading_path=path,
                text=text,
                citation=citation,
                labels=(),
                tokens=count_tokens(text),
            )
