"""Parser for short PDFs (``format = short_pdf``).

Files: enacting ordinances, state filing determination letters and local findings
(G04, G09).

Splitting: ordinances are split at ``Section N.``; letters and findings have no numbered
sections and are split by paragraph.

Cleaning: dropped are letterhead addresses and phone numbers, recipient names and emails,
and the ``Dear ...`` salutation.

Citation: ``pdf_page`` fills ``{pdf_page}`` in the template.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path

import pdfplumber
from pdfplumber.table import Table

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

_ORDINANCE_LEFT = 70  # cuts off the line numbers
_ORDINANCE_FOOTER = 75  # cuts off the footer
_ORDINANCE_INDENT = 105  # paragraphs start at x = 122, other lines at 87
_PARAGRAPH_GAP = 6  # lines are 2 to 4 points apart, paragraphs 9 or more

# "Section 1. Environmental Findings"
_ORDINANCE_SECTION = re.compile(
    r"^Section (?P<number>\d+)\.\s+(?P<title>.+?)\.(?:\s+(?P<rest>.*))?$", re.DOTALL
)
_ORDINANCE_START = "Section 1."
_ORDINANCE_END = "APPROVED AS TO FORM"  # the City Attorney's signature

_SALUTATION = "Dear "
_CHECKED = "☒"
_UNCHECKED = "☐"
_CRITERION = re.compile(r"^\(\d\)$")  # "(1)": a row of the AB 130 criteria
_NO_DEFICIENCY = ("None", "N/A")

_DIGIT = re.compile(r"\d")


@dataclass
class _Line:
    text: str
    page: int  # PDF page, from 1
    top: float
    bottom: float
    x0: float


@dataclass
class _Table:
    rows: list[list[str | None]]
    page: int
    top: float


@dataclass
class _Paragraph:
    text: str
    page: int  # where it starts


@dataclass
class _Section:
    number: str
    title: str
    page: int  # where the heading is
    paragraphs: list[_Paragraph]


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one short PDF in document order."""
    left = 0
    footer = 0
    if row.doc_type == "legislation":
        left = _ORDINANCE_LEFT
        footer = _ORDINANCE_FOOTER
    with pdfplumber.open(path) as pdf:
        items = _read_pages(pdf, left, footer)

    make_ids = ChunkIdMaker(row.file_id)
    if row.doc_type == "legislation":
        for section in _ordinance_sections(_ordinance_paragraphs(items)):
            yield from _chunks(
                row, make_ids, section.number, section.title, section.paragraphs, section.page
            )
    elif row.doc_type == "letter":
        yield from _chunks(row, make_ids, None, None, _letter_paragraphs(items), None)
    elif row.doc_type == "findings":
        yield from _chunks(row, make_ids, None, None, _paragraphs(items), None)
    else:
        raise ValueError(f"{row.source_path}: no short_pdf rule for doc_type {row.doc_type!r}")


def _read_pages(pdf: pdfplumber.PDF, left: float, footer: float) -> list[_Line | _Table]:
    """Read the lines and tables of every page in reading order, without the cut-off margins."""
    items: list[_Line | _Table] = []
    for number, page in enumerate(pdf.pages, start=1):
        x0, top, x1, bottom = page.bbox
        page = page.crop((x0 + left, top, x1, bottom - footer))
        tables = page.find_tables()
        page_items: list[_Line | _Table] = []
        for table in tables:
            page_items.append(_Table(table.extract(), number, table.bbox[1]))
        for line in page.extract_text_lines():
            if not _in_a_table(line, tables):
                text = line["text"]
                page_items.append(_Line(text, number, line["top"], line["bottom"], line["x0"]))
        page_items.sort(key=attrgetter("top"))
        items.extend(page_items)
    return items


def _in_a_table(line: dict, tables: Sequence[Table]) -> bool:
    """Whether the middle of ``line`` is inside one of the tables."""
    middle = (line["top"] + line["bottom"]) / 2
    for table in tables:
        if table.bbox[1] < middle < table.bbox[3]:
            return True
    return False


def _ordinance_paragraphs(items: Sequence[_Line | _Table]) -> list[_Paragraph]:
    """Join the lines of an ordinance into paragraphs, from Section 1 to the signature."""
    paragraphs = []
    lines: list[_Line] = []
    started = False
    for item in items:
        if not isinstance(item, _Line):
            continue
        if item.text.startswith(_ORDINANCE_END):
            break
        indented = item.x0 > _ORDINANCE_INDENT
        if not started:
            started = indented and item.text.startswith(_ORDINANCE_START)
            if not started:
                continue  # the title, the notes on fonts and "Be it ordained ..."
        if indented and lines:
            paragraphs.append(_paragraph(lines))
            lines = []
        lines.append(item)
    if lines:
        paragraphs.append(_paragraph(lines))
    return paragraphs


def _ordinance_sections(paragraphs: Sequence[_Paragraph]) -> list[_Section]:
    """Group the paragraphs of an ordinance into its sections."""
    sections: list[_Section] = []
    for paragraph in paragraphs:
        match = _ORDINANCE_SECTION.match(paragraph.text)
        if match is None:
            sections[-1].paragraphs.append(paragraph)
            continue
        section = _Section(match["number"], match["title"], paragraph.page, [])
        if match["rest"]:
            section.paragraphs.append(_Paragraph(match["rest"], paragraph.page))
        sections.append(section)
    return sections


def _letter_paragraphs(items: Sequence[_Line | _Table]) -> list[_Paragraph]:
    """Keep the text of a letter after ``Dear ...:`` and the checked items of its checklist."""
    lines = []
    rows = []
    checklist_page = 1
    started = False
    for item in items:
        if isinstance(item, _Table):
            if not rows:
                checklist_page = item.page
            rows.extend(item.rows)
            continue
        if rows:
            break  # the notes after the checklist are the same in every letter
        if started:
            lines.append(item)
        elif item.text.startswith(_SALUTATION):
            started = True

    paragraphs = _paragraphs(lines)
    for text in _checklist_lines(rows):
        paragraphs.append(_Paragraph(fix_section_spaces(text), checklist_page))
    return paragraphs


def _checklist_lines(rows: Sequence[Sequence[str | None]]) -> list[str]:
    """Return the checked items of a letter's checklist, each with its deficiencies."""
    lines = []
    checked = False
    for row in rows:
        cells = []
        for cell in row:
            if cell:
                cells.append(" ".join(cell.split()))
        if not cells:
            continue
        first = cells[0]
        if first == _CHECKED or first == _UNCHECKED:
            checked = first == _CHECKED
            if checked and len(cells) > 1:
                lines.append(cells[1])
            continue
        if not checked or len(cells) < 2 or cells[-1].startswith(_NO_DEFICIENCY):
            continue
        if first == "Deficiencies:":
            lines.append(f"Deficiencies: {cells[-1]}")
        elif _CRITERION.match(first):
            lines.append(f"Deficiency under criterion {first}: {cells[-1]}")
    return lines


def _paragraphs(items: Sequence[_Line | _Table]) -> list[_Paragraph]:
    """Join lines into paragraphs; each section of a findings table becomes one paragraph."""
    paragraphs = []
    lines: list[_Line] = []
    for item in items:
        if isinstance(item, _Table):
            if lines:
                paragraphs.append(_paragraph(lines))
                lines = []
            for text in _finding_lines(item.rows):
                paragraphs.append(_Paragraph(text, item.page))
            continue
        if lines and _starts_paragraph(item, lines[-1]):
            paragraphs.append(_paragraph(lines))
            lines = []
        lines.append(item)
    if lines:
        paragraphs.append(_paragraph(lines))
    return paragraphs


def _starts_paragraph(line: _Line, previous: _Line) -> bool:
    """Whether ``line`` starts a new paragraph after ``previous``."""
    if line.page != previous.page:
        # a paragraph carried over to the next page goes on in lowercase
        return not line.text[:1].islower()
    return line.top - previous.bottom > _PARAGRAPH_GAP


def _paragraph(lines: Sequence[_Line]) -> _Paragraph:
    """Join lines into one paragraph, mending words broken at line ends."""
    texts = []
    for line in lines:
        texts.append(line.text)
    text = join_broken_lines("\n".join(texts))
    text = " ".join(text.split())
    return _Paragraph(fix_section_spaces(text), lines[0].page)


def _finding_lines(rows: Sequence[Sequence[str | None]]) -> list[str]:
    """Read a findings table column by column"""
    table = []
    width = 0
    for row in rows:
        cells = []
        for cell in row:
            if cell is not None:
                cells.append(" ".join(cell.split()))
        if cells and not cells[0].startswith("Section"):  # "Section # Finding # ..."
            table.append(cells)
            width = max(width, len(cells))

    lines = []
    # each row has up to three pairs of columns: section, then its finding numbers
    for column in range(0, width, 2):
        for cells in table:
            if column < len(cells) and cells[column]:
                findings = ""
                if column + 1 < len(cells):
                    findings = cells[column + 1]
                lines.append(_finding_line(cells[column], findings))
    return lines


def _finding_line(section: str, findings: str) -> str:
    """Write one section of a findings table on one line."""
    if not findings:
        return section
    if _DIGIT.search(findings) is None:
        return f"{section}: {findings}"  # "101A.8: Reserved"
    numbers = []
    for number in findings.replace(" ", "").split(","):  # "5,7,11,12,13, 14,15"
        if number:
            numbers.append(number)
    return f"{section}: Findings {', '.join(numbers)}"


def _chunks(
    row: ManifestRow,
    make_ids: ChunkIdMaker,
    number: str | None,
    title: str | None,
    paragraphs: Sequence[_Paragraph],
    heading_page: int | None,
) -> Iterator[Chunk]:
    """Split the paragraphs of one section, or of a whole file without sections, into chunks."""
    texts = []
    for paragraph in paragraphs:
        texts.append(paragraph.text)
    parts = split_long(texts)
    if not parts:
        return
    pages = _part_pages(parts, paragraphs)
    if heading_page is not None:
        pages[0] = heading_page  # a heading at the bottom of a page, its text on the next
    middle = number
    if number is None:
        middle = Path(row.source_path).stem
    ids = make_ids.ids(middle, f"p{pages[0]}", len(parts))
    copied = manifest_fields(row)
    for chunk_id, text, page in zip(ids, parts, pages, strict=True):
        citation = Citation(
            url=fill_url(row.citation_url_template, pdf_page=page),
            pdf_page=page,
            printed_page=None,
        )
        yield Chunk(
            chunk_id=chunk_id,
            **copied,
            section=number,
            section_title=title,
            heading_path=(),
            text=text,
            citation=citation,
            labels=(),
            tokens=count_tokens(text),
        )


def _part_pages(parts: Sequence[str], paragraphs: Sequence[_Paragraph]) -> list[int]:
    """Return the PDF page each part starts on, from the paragraph its first line is in."""
    pages = []
    index = 0
    for part in parts:
        start = part.split("\n")[0][:40]
        while index < len(paragraphs) - 1 and start not in paragraphs[index].text:
            index += 1
        pages.append(paragraphs[index].page)
    return pages
