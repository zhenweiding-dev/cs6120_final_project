"""Parser for the 2010 ADA Standards for Accessible Design PDF (``format = ada_pdf``).

File: ``2010-design-standards.pdf`` (G12).

Splitting:

- Sections look like ``309.4 Operation.``. They are preceded by federal regulation text
  with sections such as ``§ 35.151``.
- Each paragraph starting with ``Advisory`` and a section number is its own chunk, with
  ``section`` set to e.g. ``Advisory 206.2.1`` and the ``advisory_nonbinding`` label
  (explanatory text from the Department of Justice, not a requirement).
- An Advisory headed ``(Continued)`` on the next page joins the previous paragraph. A
  further note under the same number (``Advisory 206.2.1 … Exception 2.``, 11 cases) is a
  repeat: ``ChunkIdMaker`` adds ``@p`` plus its start page.
- Each defined term of 106.5 (``Accessible. A site, …``) is a chunk of its own, with the
  term last in ``heading_path``.

Cleaning:

- Superscripts are digits printed smaller and higher than the letter before them, written
  with ``^``: ``m^2``, ``seats^1`` (a table note). The endings of ``2nd`` and ``3rd`` stay
  as they are.

Citation: ``pdf_page`` fills ``{pdf_page}`` in the template. Pages carry two or three
printed numbering schemes, so ``printed_page`` is ``None``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from operator import attrgetter
from pathlib import Path

import pdfplumber
from pdfplumber.page import Page
from pdfplumber.table import Table

from sfcode.ingest.parsers.common import (
    ChunkIdMaker,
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

_CONTENT_PAGES = ((10, 18), (23, 34), (41, 256))  # pages of the regulation text and the Standards
_BODY_TOP = 94  # points from the page top to where body text starts
_BODY_BOTTOM = 706  # points from the page top to where body text ends
_PARAGRAPH_GAP = 6  # points between lines; a larger gap starts a new paragraph
_HEADING_ONLY_TOKENS = 20  # a heading with subsections and fewer tokens of text is no chunk
_WORD_GAP = 1.5  # points between letters; a larger gap starts a new word
_COPY_PROBE = 40  # characters compared to find a page that prints its text twice
_SCRIPT_RATIO = 0.9  # a superscript digit is under 0.9 of the size of the letter before it
_DEFINITIONS = "106.5"  # the section of defined terms

# "§ 35.151 New construction and alterations."
_PART = re.compile(r"^§ (?P<number>\d+\.\d+) (?P<title>.+?)\.?$")
# "(b) Alterations." or "(d) Landlord/tenant: If a tenant ..." in a regulation section
_SUBSECTION = re.compile(
    r"^\((?P<letter>[a-z])\) (?P<title>.+?)[.:](?:\s+(?P<rest>.*))?$", re.DOTALL
)
# "§§ 36.407—36.499 [Reserved]" and the note "The remaining text of the 2010 Standards ..."
_PART_END = ("§§", "The remaining text")
# "ADA CHAPTER 1: APPLICATION AND ADMINISTRATION", "CHAPTER 4: ACCESSIBLE ROUTES"
_CHAPTER = re.compile(r"^(?:ADA )?CHAPTER (?P<number>\d+): (?P<title>.+)$")
# "404 Doors, Doorways, and Gates"
_HEADING = re.compile(r"^(?P<number>\d{3,4}) (?P<title>[A-Z][^.]*)$")
# "404.2.3 Clear Width. Door openings shall ..."
_NUMBERED = re.compile(
    r"^(?P<number>\d{3,4}(?:\.\d+)+) (?P<title>.+?)\.(?:\s+(?P<rest>.*))?$", re.DOTALL
)
# "Advisory 404.2.3 Clear Width. ...", "Advisory 202.4 ... Areas (Continued). Also, ..."
_ADVISORY = re.compile(
    r"^Advisory (?P<number>\d{3,4}(?:\.\d+)*) (?P<title>.+?)\.(?:\s+(?P<rest>.*))?$", re.DOTALL
)
# a bold "221.2 Wheelchair Spaces." or "Advisory 221.2 ..." starts a paragraph even without a gap
_SECTION_START = re.compile(r"^(?:Advisory )?\d{3,4}(?:\.\d+)* [A-Z]")
_CONTINUED = " (Continued)"
_FIGURE = re.compile(r"^Figure \d")  # figure captions are not text
_SPACED_OUT = re.compile(r"(?:\b\w \b){8,}")  # "G e n e r a l": a line read letter by letter

_ADVISORY_LABEL = "advisory_nonbinding"
_SMALL_WORDS = ("a", "an", "and", "for", "in", "of", "on", "or", "the", "to", "with")


@dataclass
class _Line:
    text: str
    page: int
    top: float
    bottom: float
    bold: bool  # starts in bold, as section and Advisory titles do
    row: bool = False  # a table row, its cells joined by " | "


@dataclass
class _Paragraph:
    text: str
    page: int
    bold: bool


@dataclass
class _Section:
    kind: str  # "part", "subsection", "heading", "numbered" or "advisory"
    number: str  # "35.151(b)", "404.2.3", "Advisory 404.2.3"
    title: str
    page: int  # where the heading is
    top: str = ""  # the chapter, or the CFR part of a regulation section
    paragraphs: list[_Paragraph] = field(default_factory=list)


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of the ADA Standards PDF in document order."""
    with pdfplumber.open(path) as pdf:
        lines = _read_pages(pdf)
    yield from _chunks(row, _sections(_paragraphs(lines)))


def _read_pages(pdf: pdfplumber.PDF) -> list[_Line]:
    """Read the body lines and table rows of the content pages, in reading order."""
    lines = []
    for first, last in _CONTENT_PAGES:
        for number in range(first, last + 1):
            page = pdf.pages[number - 1].dedupe_chars()  # page 85 prints each char 2 or 3 times
            page = _first_copy(page)
            x0, top, x1, _ = page.bbox
            page = page.crop((x0, top + _BODY_TOP, x1, top + _BODY_BOTTOM))
            _mark_superscripts(page)  # before any text is read: the page keeps what it reads
            lines.extend(_page_lines(page, number))
    return lines


def _mark_superscripts(page: Page) -> None:
    """Write superscript digits with ``^`` in the page's characters: ``m^2``, ``seats^1``."""
    previous = None
    for char in page.chars:
        if previous is not None and char["text"].isdigit():
            smaller = char["size"] < _SCRIPT_RATIO * previous["size"]
            higher = char["bottom"] < previous["bottom"]  # not "101" under a chapter title
            if smaller and higher:
                char["text"] = "^" + char["text"]
                # on the line of the letter before it: "Slope^1", not "^1 Slope"
                char["top"] = previous["top"]
                char["bottom"] = previous["bottom"]
        previous = char


def _first_copy(page: Page) -> Page:
    """Drop the second copy of a page that prints its whole text twice (page 82)."""
    chars = page.chars
    start = _copy_start(chars)
    if start is None:
        return page
    copy = set()
    for char in chars[start:]:
        copy.add(_char_key(char))

    # the table lines on that page match the copy, not the text kept, so they go too
    def is_kept(obj: dict) -> bool:
        return obj["object_type"] == "char" and _char_key(obj) not in copy

    return page.filter(is_kept)


def _copy_start(chars: Sequence[dict]) -> int | None:
    """Where the text of a page starts over from its first characters, if it does."""
    start = _chars_text(chars[:_COPY_PROBE])
    # a whole copy starts about halfway through; a chapter title repeating the header does not
    middle = len(chars) // 2
    margin = len(chars) // 20
    for index in range(max(_COPY_PROBE, middle - margin), middle + margin + 1):
        if chars[index]["text"] != chars[0]["text"]:
            continue
        if _chars_text(chars[index : index + _COPY_PROBE]) == start:
            return index
    return None


def _chars_text(chars: Sequence[dict]) -> str:
    texts = []
    for char in chars:
        texts.append(char["text"])
    return "".join(texts)


def _char_key(char: dict) -> tuple[str, float, float]:
    return (char["text"], round(char["x0"], 1), round(char["top"], 1))


def _page_lines(page: Page, number: int) -> list[_Line]:
    """Read one page: each table row becomes one line; other lines outside tables as they are."""
    tables = page.find_tables()
    lines = []
    for table in tables:
        top = table.bbox[1]
        for cells in table.extract():
            texts = []
            for cell in cells:
                if cell:
                    texts.append(" ".join(cell.split()))
            if texts:  # the cells of frames around figures are empty
                lines.append(_Line(" | ".join(texts), number, top, top, False, row=True))
    for line in page.extract_text_lines():
        if not _in_a_table(line, tables):
            text = line["text"]
            if _SPACED_OUT.search(text):
                text = _without_blanks(line["chars"])
            bold = "Bold" in line["chars"][0]["fontname"]
            lines.append(_Line(text, number, line["top"], line["bottom"], bold))
    lines.sort(key=attrgetter("top"))  # stable: the rows of a table keep their order
    return lines


def _without_blanks(chars: Sequence[dict]) -> str:
    """Read a line again without its space characters (a row of them lies over one line)."""
    texts = []
    previous = None
    for char in chars:
        if char["text"] == " ":
            continue
        if previous is not None and char["x0"] - previous["x1"] > _WORD_GAP:
            texts.append(" ")
        texts.append(char["text"])
        previous = char
    return "".join(texts)


def _in_a_table(line: dict, tables: Sequence[Table]) -> bool:
    """Whether the middle of ``line`` is inside one of the tables."""
    x = (line["x0"] + line["x1"]) / 2
    y = (line["top"] + line["bottom"]) / 2
    for table in tables:
        x0, top, x1, bottom = table.bbox
        if x0 < x < x1 and top < y < bottom:
            return True
    return False


def _paragraphs(lines: Sequence[_Line]) -> list[_Paragraph]:
    """Join lines into paragraphs at gaps; each table row is a paragraph of its own."""
    paragraphs = []
    current: list[_Line] = []
    for line in lines:
        if line.row:
            if current:
                paragraphs.append(_paragraph(current))
                current = []
            paragraphs.append(_Paragraph(fix_section_spaces(line.text), line.page, False))
            continue
        if current and _starts_paragraph(line, current[-1]):
            paragraphs.append(_paragraph(current))
            current = []
        current.append(line)
    if current:
        paragraphs.append(_paragraph(current))
    return paragraphs


def _starts_paragraph(line: _Line, previous: _Line) -> bool:
    """Whether ``line`` starts a new paragraph after ``previous``."""
    if line.page != previous.page:
        # a paragraph carried over to the next page goes on in lowercase
        return not line.text[:1].islower()
    if line.bold and _SECTION_START.match(line.text):
        return True
    return line.top - previous.bottom > _PARAGRAPH_GAP


def _paragraph(lines: Sequence[_Line]) -> _Paragraph:
    """Join lines into one paragraph, mending words broken at line ends."""
    texts = []
    for line in lines:
        texts.append(line.text)
    text = paragraph_text(texts)
    return _Paragraph(fix_section_spaces(text), lines[0].page, lines[0].bold)


def _sections(paragraphs: Sequence[_Paragraph]) -> list[_Section]:
    """Group the paragraphs into sections and Advisory notes, in document order."""
    sections: list[_Section] = []
    current = None  # where body text goes: the last section or Advisory
    top = ""
    part = None  # the regulation section being read, "35.151"
    letter = ""  # its last subsection letter
    for paragraph in paragraphs:
        text = paragraph.text
        if _FIGURE.match(text):
            continue
        if text.startswith(_PART_END):
            current = None
            part = None
            continue
        chapter = _CHAPTER.match(text)
        if paragraph.bold and chapter:
            top = f"Chapter {chapter['number']}: {_title_case(chapter['title'])}"
            current = None
            continue

        section = _start(paragraph, part, letter)
        if section is None:
            if current is not None:
                current.paragraphs.append(paragraph)
            continue
        if section.kind == "part":
            part = section.number
            letter = ""
            top = f"28 CFR Part {part.split('.')[0]}"
        elif section.kind == "subsection":
            letter = section.number[-2]  # "35.151(b)" -> "b"
        elif section.kind == "advisory" and section.title.endswith(_CONTINUED):
            current = _last_advisory(sections, section.number)
            current.paragraphs.extend(section.paragraphs)
            continue
        section.top = top
        sections.append(section)
        current = section
    return sections


def _start(paragraph: _Paragraph, part: str | None, letter: str) -> _Section | None:
    """Return the section or Advisory that ``paragraph`` starts, or ``None`` for body text."""
    text = paragraph.text
    match = _ADVISORY.match(text)
    if match:
        return _section("advisory", f"Advisory {match['number']}", match, paragraph)
    if not paragraph.bold:
        return None
    if part is not None:
        match = _SUBSECTION.match(text)
        if match and match["letter"] == _next_letter(letter):
            return _section("subsection", f"{part}({match['letter']})", match, paragraph)
    match = _PART.match(text)
    if match:
        return _Section("part", match["number"], match["title"], paragraph.page)
    if part is not None:
        return None  # numbers in the regulation text are not sections of the Standards
    match = _NUMBERED.match(text)
    if match:
        return _section("numbered", match["number"], match, paragraph)
    match = _HEADING.match(text)
    if match:
        return _Section("heading", match["number"], match["title"], paragraph.page)
    return None


def _section(kind: str, number: str, match: re.Match[str], paragraph: _Paragraph) -> _Section:
    """Make a section from a heading match; the text after the title is its first paragraph."""
    section = _Section(kind, number, match["title"], paragraph.page)
    if match["rest"]:
        section.paragraphs.append(_Paragraph(match["rest"], paragraph.page, False))
    return section


def _next_letter(letter: str) -> str:
    if not letter:
        return "a"
    return chr(ord(letter) + 1)


def _last_advisory(sections: Sequence[_Section], number: str) -> _Section:
    """The Advisory with ``number`` that a ``(Continued)`` paragraph goes on from."""
    for section in reversed(sections):
        if section.number == number:
            return section
    raise ValueError(f"{number} (Continued) follows no {number}")


def _title_case(text: str) -> str:
    """``SPECIAL ROOMS, SPACES, AND ELEMENTS`` -> ``Special Rooms, Spaces, and Elements``."""
    words = []
    for word in text.split():
        if words and word.lower() in _SMALL_WORDS:
            words.append(word.lower())
        else:
            words.append(word.capitalize())
    return " ".join(words)


def _chunks(row: ManifestRow, sections: Sequence[_Section]) -> Iterator[Chunk]:
    """Turn sections and Advisories into chunks; heading-only sections go into heading_path."""
    copied = manifest_fields(row)
    make_ids = ChunkIdMaker(row.file_id)
    parents: list[_Section] = []  # heading-only sections above the current one
    for n, section in enumerate(sections):
        labels: tuple[str, ...] = ()
        if section.kind == "advisory":
            labels = (_ADVISORY_LABEL,)
        else:
            kept = []
            for parent in parents:
                if _is_inside(section.number, parent.number):
                    kept.append(parent)
            parents = kept
            if _heading_only(section, _next_section(sections, n)):
                parents.append(section)
                continue

        heading_path = [section.top]
        for parent in parents:
            heading_path.append(_label(parent))

        parts, pages, terms = _parts(section)
        if not parts:
            parts = [section.title]  # "Reserved": the title is all there is
            pages = [section.page]
            terms = [""]
        pages[0] = section.page
        ids = make_ids.ids(section.number, f"p{section.page}", len(parts))
        for chunk_id, text, page, term in zip(ids, parts, pages, terms, strict=True):
            path = tuple(heading_path)
            if term:
                path = (*heading_path, term)
            citation = Citation(
                url=fill_url(row.citation_url_template, pdf_page=page),
                pdf_page=page,
                printed_page=None,
            )
            yield Chunk(
                chunk_id=chunk_id,
                **copied,
                section=section.number,
                section_title=section.title,
                heading_path=path,
                text=text,
                citation=citation,
                labels=labels,
                tokens=count_tokens(text),
            )


def _parts(section: _Section) -> tuple[list[str], list[int], list[str]]:
    """Split a section into chunk texts, their pages and their terms (in 106.5 only)."""
    groups: list[tuple[str, list[_Paragraph]]] = [("", section.paragraphs)]
    if section.number == _DEFINITIONS:
        groups = []
        for paragraph in section.paragraphs:
            term = paragraph.text.split(". ", 1)[0]  # "Accessible. A site, …"
            groups.append((term, [paragraph]))
    parts = []
    pages = []
    terms = []
    for term, paragraphs in groups:
        texts = []
        starts = []  # (text, page) of each paragraph
        for paragraph in paragraphs:
            texts.append(paragraph.text)
            starts.append((paragraph.text, paragraph.page))
        pieces = split_long(texts)
        parts.extend(pieces)
        pages.extend(part_pages(pieces, starts))
        terms.extend([term] * len(pieces))
    return parts, pages, terms


def _next_section(sections: Sequence[_Section], n: int) -> _Section | None:
    """The first section after ``sections[n]`` that is not an Advisory."""
    for section in sections[n + 1 :]:
        if section.kind != "advisory":
            return section
    return None


def _heading_only(section: _Section, following: _Section | None) -> bool:
    if following is None or not _is_inside(following.number, section.number):
        return False
    return count_tokens(_body(section)) < _HEADING_ONLY_TOKENS


def _body(section: _Section) -> str:
    texts = []
    for paragraph in section.paragraphs:
        texts.append(paragraph.text)
    return " ".join(texts)


def _is_inside(number: str, parent: str) -> bool:
    """``404.2.3`` is inside ``404.2`` and ``404``; ``35.151(b)`` is inside ``35.151``."""
    return number.startswith(parent + ".") or number.startswith(parent + "(")


def _label(section: _Section) -> str:
    """A heading-only section in ``heading_path``, with its short text if it has one."""
    number = section.number
    if section.kind == "part":
        number = f"§ {number}"
    label = f"{number} {section.title}"
    body = _body(section)
    if body:
        label = f"{label}: {body}"
    return label
