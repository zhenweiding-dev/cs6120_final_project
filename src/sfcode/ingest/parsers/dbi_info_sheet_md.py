"""Parser for Department of Building Inspection information sheets (``dbi_info_sheet_md``).

Files: ``information_sheets/*.md`` (G13), one Markdown file per sheet, converted from the
PDF in ``_sources/``. The format is fixed: a ``<!-- page <PDF page> printed <printed page or
-> -->`` line starts each page, ``# <title>`` is the first line of sheets without a header
block, header fields are ``LABEL: text`` paragraphs, and only the outermost sections are
``## <heading>``. Letterhead, footers, signatures and blank forms are already left out.

Splitting: one chunk per ``##`` section; the header fields and any text before the first
``##`` form the first chunk. The heading goes into ``heading_path`` and ``text`` holds the
body, one line per paragraph or list item. A section over 1024 tokens is split at line
boundaries, every part keeping the same headings. A heading with nothing under it (a group
title such as ``GENERAL INFORMATION:``) is a chunk whose text is the heading. On numbered
sheets every chunk after the first starts its ``heading_path`` with the ``SECTIONS
INVOLVED`` / ``REFERENCE`` field as one line, so each chunk names the code it explains.

``doc_title`` and ``version`` come from the manifest; the ``# <title>`` line is not in any
chunk. ``section`` and ``section_title`` are ``None``. The middle part of ``chunk_id`` is the
file name without the ``IS_`` prefix and the extension (``IS_M-06.md`` -> ``G13.3:M-06:0``).

Citation: ``pdf_page`` and ``printed_page`` come from the page marker where the chunk
starts (its heading, or its first line); a printed ``-`` becomes ``None``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from sfcode.ingest.parsers.common import (
    ChunkIdMaker,
    fill_url,
    manifest_fields,
    part_pages,
    split_long,
)
from sfcode.ingest.tokens import count_tokens
from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk, Citation

# "<!-- page 3 printed 2 -->"; "printed -" when the page prints no number
_PAGE = re.compile(r"^<!-- page (?P<page>\d+) printed (?P<printed>\S+) -->$")
# the header fields that name the code a numbered sheet explains
_CODE_FIELD = re.compile(r"^(SECTIONS INVOLVED|REFERENCE):")


@dataclass
class _Line:
    """One non-blank content line and the PDF page it is on."""

    text: str
    page: int


@dataclass
class _Section:
    """A ``##`` section, or the header part before the first one (``heading`` is ``None``)."""

    heading: str | None
    page: int | None  # page of the heading line
    lines: list[_Line] = field(default_factory=list)


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one information sheet Markdown file in document order."""
    raw = path.read_text(encoding="utf-8").splitlines()
    lines, printed = _read_lines(raw)
    yield from _chunks(row, _sections(lines), _code_reference(raw), printed)


def _read_lines(raw: Sequence[str]) -> tuple[list[_Line], dict[int, str | None]]:
    """Return the content lines with their pages, and the printed page number of each page.

    Blank lines, the source line and the ``# <title>`` line are dropped.
    """
    lines = []
    printed: dict[int, str | None] = {}
    page = 0  # every file has a page marker before its first content line
    for line in raw:
        marker = _PAGE.match(line)
        if marker:
            page = int(marker["page"])
            printed[page] = None if marker["printed"] == "-" else marker["printed"]
            continue
        text = line.strip()
        # "<!-- source: ... -->" and the title, which is the same as doc_title
        if not text or text.startswith("<!--") or text.startswith("# "):
            continue
        lines.append(_Line(text, page))
    return lines, printed


def _sections(lines: Sequence[_Line]) -> list[_Section]:
    """Split the lines at ``##`` headings; the first section is the header part."""
    sections = [_Section(None, None)]
    for line in lines:
        if line.text.startswith("## "):
            sections.append(_Section(line.text[3:].strip(), line.page))
        else:
            sections[-1].lines.append(line)
    return sections


def _code_reference(raw: Sequence[str]) -> str | None:
    """Return the ``SECTIONS INVOLVED`` and ``REFERENCE`` fields as one line, or ``None``.

    A field's list ends at the blank line after it. Only the header part is searched.
    """
    found = []
    for i, line in enumerate(raw):
        if line.startswith("## "):
            break  # header fields come before the first section
        if not _CODE_FIELD.match(line):
            continue
        field_lines = [line.strip()]
        for following in raw[i + 1 :]:
            if not following.strip() or following.startswith(("#", "<!--")):
                break
            field_lines.append(following.strip())
        found.append(" ".join(field_lines))  # one line, so heading_path stays flat
    if not found:
        return None
    return " ".join(found)


def _chunks(
    row: ManifestRow,
    sections: Sequence[_Section],
    reference: str | None,
    printed: dict[int, str | None],
) -> Iterator[Chunk]:
    """Turn the sections into chunks; ``chunk_id`` parts count up through the whole file."""
    pieces = []  # (heading_path, text, page) of every chunk, in order
    for section in sections:
        texts = []
        starts = []  # (text, page) of each line, to find the page each part starts on
        for line in section.lines:
            texts.append(line.text)
            starts.append((line.text, line.page))
        if not texts:
            if section.heading is None:
                continue  # a sheet without header fields and with a # title
            texts = [section.heading]  # a group title: the heading is all there is
            starts = [(section.heading, section.page)]
        heading_path: tuple[str, ...] = ()
        if reference and section.heading is not None:
            heading_path += (reference,)
        if section.heading is not None:
            heading_path += (section.heading,)
        parts = split_long(texts)
        pages = part_pages(parts, starts)
        if section.page is not None:
            pages[0] = section.page  # the chunk starts at its heading
        for text, page in zip(parts, pages, strict=True):
            pieces.append((heading_path, text, page))

    copied = manifest_fields(row)
    middle = Path(row.source_path).stem.removeprefix("IS_")
    ids = ChunkIdMaker(row.file_id).ids(middle, "", len(pieces))
    for chunk_id, (heading_path, text, page) in zip(ids, pieces, strict=True):
        citation = Citation(
            url=fill_url(row.citation_url_template, pdf_page=page),
            pdf_page=page,
            printed_page=printed[page],
        )
        yield Chunk(
            chunk_id=chunk_id,
            **copied,
            section=None,
            section_title=None,
            heading_path=heading_path,
            text=text,
            citation=citation,
            labels=(),
            tokens=count_tokens(text),
        )
