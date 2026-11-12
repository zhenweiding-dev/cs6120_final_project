"""Parser for the 2025 California state code PDFs (``format = state_code_pdf``).

Files: ``gov.ca.bsc.*.2025.pdf`` (G04, G07, G09).

Splitting:

- A section heading is an optional agency marker, the section number and a title ending
  in a period: ``[F] 916.5 Emergency and standby power.`` Parent headings look like
  ``SECTION 917—MASS NOTIFICATION SYSTEMS``.
- Section numbers come in several shapes: ``1604A.3``, ``11B-208.3.2``, ``J101.1``,
  ``4.106.4.2``.
- Section 202 (definitions) has no numbered subsections; split it by the 512-token limit.
- The adoption matrix table at the start of each chapter is not chunked.

Cleaning:

- Stacked fractions extract as run-together digits (7¾ becomes ``73/4``); detect them by
  font size or position and write ``7 3/4``.

Citation: ``pdf_page`` is the 1-based page where the chunk starts and fills
``{pdf_page_minus_1}`` in the template; ``printed_page`` is the page number printed in the
footer, e.g. ``10-30``.

Layout of these PDFs (measured on all four files, 2026-11-11):

- One text column, 612 x 792 points. Body text is 9.5 pt; table text 8.5 pt and table
  notes 7 pt (kept as extracted); the running header (chapter name, 8 pt) is above
  ``_BODY_TOP`` and the footer (printed page, book title, copyright line) below
  ``_BODY_BOTTOM``.
- A stacked fraction is a small raised numerator, a normal-size ``/`` and a small lowered
  denominator (about 5.7 pt): ``7``, ``3``, ``/``, ``4`` become ``7 3/4``. Fractions typed
  at full size (``11/4`` in the wildland code) cannot be told apart from text and stay.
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
    fill_url,
    fix_section_spaces,
    join_broken_lines,
    manifest_fields,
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
_SMALL = 7.5  # chars below this size are fraction parts, subscripts or footnote marks
_BIG = 20  # chapter number or appendix letter on a chapter's first page
_OPENER_BOTTOM = 100  # the chapter number, word and title are above this line
_LINE_TOLERANCE = 2.5  # chars whose tops differ by less than this are on one line
_PARAGRAPH_GAP = 1.7  # a line gap over this many times the font size starts a paragraph
_HEADING_ONLY_TOKENS = 20  # parent sections with less body than this join heading_path

# printed page in the footer: "10-30 2025 CALIFORNIA ..." or "2025 CALIFORNIA ... 11B-51",
# with "APPENDIX " before the number in appendices
_FOOTER_PAGE = re.compile(
    r"^(?:APPENDIX )?(?P<first>\S+) 2025 CALIFORNIA|CODE (?:APPENDIX )?(?P<last>\S+)$"
)
_CONTENT_PAGE = re.compile(r"^[0-9A-Z][0-9A-Z.]*-\d+$")  # "7-6", "11B-51", "A6.1-8"
_NOT_CONTENT_PAGE = ("INDEX-", "HIST-")
_MATRIX = "MATRIX ADOPTION TABLE"

# "SECTION 1011—STAIRWAYS", "SECTION 11B-404—DOORS, DOORWAYS AND GATES"
_SECTION_HEADING = re.compile(r"^SECTION (?P<number>[0-9A-Z][0-9A-Z.\-]*)\s*[—–-]\s*(?P<title>.*)$")
# agency markers before a section number: "[F] ", "[BS] ", "[DSA-AC, HCD 1] "
_AGENCY = r"(?:\[[^\]]{1,60}\]\s*)*"
# a section number: "701.1", "1604A.3", "11B-208.3.2", "J101.1", "4.106.4.2", "A6.205.1"
_NUMBER = r"(?:\d{1,2}[A-Z]-)?[A-Z]{0,2}\d+[A-Z]{0,2}(?:\.\d+[A-Z]{0,2})*"
_CLAUSE_HEADING = re.compile(rf"^{_AGENCY}(?P<number>{_NUMBER})\s+(?P<rest>\S.*)$")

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


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one 2025 state code PDF in document order."""
    import pdfplumber  # imported here: only this parser needs it, and it is slow to import

    with pdfplumber.open(path) as pdf:
        pages = (_read_page(page) for page in pdf.pages)
        clauses = list(_clauses(_content_pages(pages)))
    yield from _chunks(row, clauses)


# --- step 1: PDF page -> lines ------------------------------------------------------------


def _read_page(page: Any) -> _Page:
    """Read one pdfplumber page: footer page number, chapter opener and body lines."""
    page = page.dedupe_chars()  # the copyright line prints some letters twice
    images = [(i["x0"], i["top"], i["x1"], i["bottom"]) for i in page.images]
    body: list[dict[str, Any]] = []
    footer: list[dict[str, Any]] = []
    for char in page.chars:
        if not char.get("upright", True):  # rotated "(cont'd)" labels beside tables
            continue
        if char["top"] > _BODY_BOTTOM:
            # only normal-size text: the 6 pt "EMERGENCY SUPPLEMENT-BLUE" under the page
            # number would otherwise join its line
            if char["size"] >= _SMALL:
                footer.append(char)
        elif char["top"] < _BODY_TOP:
            continue  # running header
        elif char["x0"] < _LEFT_EDGE or char["x1"] > _RIGHT_EDGE:
            continue  # revision bar
        else:
            body.append(char)

    footer_lines = [_line_text(chars) for chars in _group_lines(footer)]
    result = _Page(number=page.page_number, printed=_printed_page(footer_lines), lines=[])
    # the chapter number sits on a decorative image, so look before dropping image text
    result.chapter = _chapter_heading(body)
    if result.chapter is not None:
        # drop the opener's own lines and its 8 pt "User notes"
        body = [c for c in body if c["size"] < 10.5 and not 7.75 <= c["size"] <= 8.25]
    body = [c for c in body if not any(_inside(c, box) for box in images)]  # figure text
    for chars in _group_lines(body):
        line = _make_line(chars, page.page_number)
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
    A small char (fraction part, subscript, footnote mark) is attached to the line whose
    height range contains its middle, so a raised numerator and a lowered denominator
    join the line they belong to.
    """
    chars = list(chars)  # read twice below
    normal = sorted((c for c in chars if c["size"] >= _SMALL), key=lambda c: (c["top"], c["x0"]))
    lines: list[list[dict[str, Any]]] = []
    for char in normal:
        if lines and abs(char["top"] - lines[-1][0]["top"]) < tolerance:
            lines[-1].append(char)
        else:
            lines.append([char])
    for char in chars:
        if char["size"] >= _SMALL:
            continue
        middle = (char["top"] + char["bottom"]) / 2
        home = None
        for line in lines:
            top = min(c["top"] for c in line) - 3
            bottom = max(c["bottom"] for c in line) + 3
            if top <= middle <= bottom:
                home = line
                break
        if home is None:
            lines.append([char])  # a label on its own, e.g. inside a drawing
        else:
            home.append(char)
    lines.sort(key=lambda line: min(c["top"] for c in line))
    return [sorted(line, key=lambda c: c["x0"]) for line in lines]


def _line_text(chars: Sequence[dict[str, Any]]) -> str:
    """Join the chars of one line, writing stacked fractions as ``7 3/4``.

    A fraction is small digits, a ``/`` and small digits; a digit right before it is the
    whole number and gets a space. Other small chars (subscripts, footnote marks) are kept
    in place. A space is added where two chars are far apart without a space char.
    """
    out: list[str] = []
    i = 0
    previous: dict[str, Any] | None = None
    while i < len(chars):
        fraction = _fraction_at(chars, i)
        if fraction is not None:
            text, i = fraction
            if out and out[-1][-1:].isdigit():
                out.append(" ")
            out.append(text)
            previous = chars[i - 1]
            continue
        char = chars[i]
        if previous is not None and char["text"] != " " and not out[-1].endswith(" "):
            gap = char["x0"] - previous["x1"]
            if gap > 0.25 * max(char["size"], previous["size"]):
                out.append(" ")
        out.append(char["text"])
        previous = char
        i += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _fraction_at(chars: Sequence[dict[str, Any]], i: int) -> tuple[str, int] | None:
    """If a stacked fraction starts at ``chars[i]``, return its text and the next index."""

    def small_digits(j: int) -> int:
        while j < len(chars) and chars[j]["size"] < _SMALL and chars[j]["text"].isdigit():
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
    """Build a ``_Line`` from its chars: text, position, main font size and bold start."""
    sizes = [c["size"] for c in chars if c["text"].strip()]
    size = max(set(sizes), key=sizes.count) if sizes else 0.0  # the most common size
    bold_chars = []
    for char in chars:
        if char["text"].strip() and "Bold" not in char["fontname"]:
            break
        bold_chars.append(char)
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

    for page in pages:
        if page.chapter is not None:
            if clause is not None:
                yield clause
            chapter, section, clause, previous = page.chapter, None, None, None
        for line in page.lines:
            if line.bold.startswith("FIGURE ") or line.text.startswith("FIGURE "):
                previous = None
                continue

            match = _SECTION_HEADING.match(line.text) if line.bold else None
            if match:
                if clause is not None:
                    yield clause
                heading = f"Section {match['number']} {_title_case(match['title'])}"
                section, clause, previous = (match["number"], heading), None, None
                pending_section_title = not match["title"] or line.text.endswith(",")
                continue
            if pending_section_title and section and line.bold and line.x0 > 100:
                heading = f"{section[1]} {_title_case(line.text)}"
                section = (section[0], heading)
                pending_section_title = line.text.endswith(",")
                continue
            pending_section_title = False

            heading = _clause_heading(line, section[0] if section else None)
            if heading is not None:
                if clause is not None:
                    yield clause
                number, title, body = heading
                clause = _Clause(
                    number=number,
                    title=title,
                    heading_path=tuple(h for h in (chapter, section and section[1]) if h),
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
                    heading_path=(chapter,) if chapter else (),
                    page=line.page,
                    printed=page.printed,
                )
            elif clause is None:
                if chapter is None:
                    continue
                # chapter text before its first SECTION ("The provisions contained in this
                # appendix are not mandatory unless ..."), or a chapter without SECTIONs
                # (Chapter 35 Referenced Standards): the chapter itself is the section
                number, title = _chapter_parts(chapter)
                clause = _Clause(
                    number=number,
                    title=title,
                    heading_path=(),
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


def _paragraph_text(lines: Sequence[_Line]) -> str:
    """Join the lines of one paragraph into one line of text, mending broken words."""
    text = join_broken_lines("\n".join(line.text for line in lines))
    return re.sub(r"\s+", " ", text).strip()


def _part_pages(parts: Sequence[str], texts: Sequence[tuple[str, int]], first: int) -> list[int]:
    """Return the PDF page each part starts on: the page of the paragraph it starts in.

    ``split_long`` returns plain strings, so each part is matched back to the paragraphs
    in order by its first words. A part that starts inside a paragraph too long for one
    chunk gets that paragraph's first page. ``first`` (the section's page) is used when
    nothing matches, as for a section with only a title.
    """
    pages = []
    cursor = 0  # parts are in paragraph order, so search on from the last match
    for part in parts:
        # its first paragraph only: split_long joins paragraphs with a line break
        start = part.split("\n", 1)[0][:40]
        page = first
        for i in range(cursor, len(texts)):
            if start in texts[i][0]:
                page, cursor = texts[i][1], i
                break
        pages.append(page)
    return pages


def _chunks(row: ManifestRow, clauses: Sequence[_Clause]) -> Iterator[Chunk]:
    """Turn numbered sections into chunks.

    A section with under ``_HEADING_ONLY_TOKENS`` tokens of body and subsections after it
    is not a chunk: ``"<number> <title>"`` goes into the ``heading_path`` of its
    subsections instead.
    """
    copied = manifest_fields(row)
    make_ids = ChunkIdMaker(row.file_id)
    parents: list[tuple[str, str]] = []  # heading-only sections above the current one
    for n, clause in enumerate(clauses):
        # each paragraph's text with the PDF page of its first line
        texts = [(_paragraph_text(p), p[0].page) for p in clause.paragraphs]
        texts = [(text, page) for text, page in texts if text]
        paragraphs = [text for text, _ in texts]
        # keep only the parents this section is a subsection of
        parents = [p for p in parents if clause.number.startswith(p[0] + ".")]
        following = clauses[n + 1].number if n + 1 < len(clauses) else ""
        has_subsections = following.startswith(clause.number + ".")
        if has_subsections and count_tokens(" ".join(paragraphs)) < _HEADING_ONLY_TOKENS:
            parents.append((clause.number, f"{clause.number} {clause.title}"))
            continue

        parts = split_long(paragraphs) if paragraphs else [clause.title]  # "Reserved."
        ids = make_ids.ids(clause.number, f"p{clause.page}", len(parts))
        heading_path = (*clause.heading_path, *(heading for _, heading in parents))
        pages = _part_pages(parts, texts, clause.page)
        for chunk_id, text, page in zip(ids, parts, pages, strict=True):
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
                heading_path=heading_path,
                text=text,
                citation=citation,
                labels=(),
                tokens=count_tokens(text),
            )
