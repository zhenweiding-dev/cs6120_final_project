"""Format-independent helpers shared by all parsers.

How headings and sections are recognized differs per format and stays in each parser.
What happens after that is the same for every format (chunk spec sections 2 to 4), so it
lives here once: splitting long sections, cleaning extracted text, building ``chunk_id``,
filling the citation URL and copying the manifest fields.

Helpers go in this module, not in ``parsers/__init__.py``: that file imports every parser,
so a parser importing from it would be a circular import.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from sfcode.ingest.tokens import count_tokens
from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk

# A parser takes one manifest row and the path of its file and yields the file's chunks in
# document order. Defined here, not in parsers/__init__.py, so parsers can import it.
type Parser = Callable[[ManifestRow, Path], Iterator[Chunk]]

# Where to cut a too-long piece, in order: sentence ends or line breaks, then spaces.
_CUTS = (re.compile(r"(?<=[.!?])\s+|\n\s*"), re.compile(r"\s+"))


def split_long(paragraphs: Sequence[str], limit: int = 1024) -> list[str]:
    """Group consecutive paragraphs into parts of at most ``limit`` tokens.

    Parts break at paragraph or subsection boundaries; tokens are counted with
    ``sfcode.ingest.tokens.count_tokens``. A single paragraph over the limit is split again
    at sentence or line boundaries, so no part exceeds ``limit``. Returns one string per
    part, in order.

    Paragraphs in a part are joined with a line break; blank ones are dropped.
    """
    pieces = []
    for paragraph in paragraphs:
        text = paragraph.strip()
        if text:
            pieces.append(text + "\n")
    return _pack(pieces, limit, _CUTS)


def _pack(pieces: Sequence[str], limit: int, cuts: Sequence[re.Pattern[str]]) -> list[str]:
    """Pack ``pieces`` in order into parts of at most ``limit`` tokens."""
    parts: list[str] = []
    part = ""
    for piece in pieces:
        if _fits(part + piece, limit):
            part += piece
            continue
        if part.strip():
            parts.append(part.strip())
        part = ""
        if _fits(piece, limit):
            part = piece
        elif len(piece.strip()) > 1:  # too long alone: cut it smaller, then pack the bits
            if cuts:
                smaller = _cut(piece, cuts[0])
            else:
                smaller = list(piece)  # no pattern left: one piece per character
            parts.extend(_pack(smaller, limit, cuts[1:]))
        else:
            raise ValueError(f"limit={limit} is too small for {piece.strip()!r}")
    if part.strip():
        parts.append(part.strip())
    return parts


def _fits(text: str, limit: int) -> bool:
    """Whether ``text`` has at most ``limit`` tokens, counted as one text (never sum counts)."""
    return count_tokens(text.strip()) <= limit


def _cut(text: str, boundary: re.Pattern[str]) -> list[str]:
    """Cut ``text`` after each match of ``boundary``; the pieces join back into ``text``."""
    pieces = []
    start = 0
    for match in boundary.finditer(text):
        pieces.append(text[start : match.end()])
        start = match.end()
    if start < len(text):
        pieces.append(text[start:])
    return pieces


def part_pages(parts: Sequence[str], paragraphs: Sequence[tuple[str, int]]) -> list[int]:
    """Return the page each part of ``split_long`` starts on, from ``(text, page)`` paragraphs."""
    pages = []
    index = 0  # parts are in order, so the search goes on from the last match
    for part in parts:
        start = part.split("\n")[0][:40]  # split_long joins paragraphs with a line break
        while index < len(paragraphs) - 1 and start not in paragraphs[index][0]:
            index += 1
        pages.append(paragraphs[index][1])
    return pages


# A hyphen at the end of a line after a letter or digit, with any spaces around the break.
_LINE_END_HYPHEN = r"(?<=\w)-[ \t]*\n[ \t]*"
_BROKEN_WORD = re.compile(_LINE_END_HYPHEN + r"(?=[a-z])")
_KEPT_HYPHEN = re.compile(_LINE_END_HYPHEN + r"(?=[0-9A-Z])")


def join_broken_lines(text: str) -> str:
    """Join lines broken by PDF extraction.

    A line ending in a hyphen followed by a lowercase letter is a broken word: drop the
    hyphen and join. Followed by a digit (``U-`` then ``0.069``) or a capital letter
    (``Type I-`` then ``A``), the hyphen is part of the text: join and keep it.
    """
    text = _BROKEN_WORD.sub("", text)
    return _KEPT_HYPHEN.sub("-", text)


# Whitespace after a number (or a number and a capital letter) and before . , ; : or ).
_SECTION_SPACE = re.compile(r"(?:(?<=\d)|(?<=\d[A-Z]))\s+(?=[.,;:)])")


def fix_section_spaces(text: str) -> str:
    """Remove spaces that extraction inserts in section references.

    ``104A .2.7`` becomes ``104A.2.7`` and ``Section 136 ,`` becomes ``Section 136,``.
    """
    return _SECTION_SPACE.sub("", text)


def paragraph_text(lines: Sequence[str]) -> str:
    """Join the lines of one paragraph into one line, mending words broken at line ends."""
    text = join_broken_lines("\n".join(lines))
    return " ".join(text.split())


_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def fill_url(template: str, *, pdf_page: int | None = None, rid: str | None = None) -> str:
    """Fill a manifest ``citation.url_template``.

    Placeholders: ``{pdf_page}`` (1-based page), ``{pdf_page_minus_1}`` (the same page minus
    one) and ``{rid}`` (record id without the ``rid-`` prefix, e.g. ``0-0-0-22334``).
    """
    if pdf_page is not None and pdf_page < 1:
        raise ValueError(f"pdf_page must be 1 or more, got {pdf_page}")
    values = {"pdf_page": pdf_page, "pdf_page_minus_1": None, "rid": None}
    if pdf_page is not None:
        values["pdf_page_minus_1"] = pdf_page - 1
    if rid is not None:
        values["rid"] = rid.removeprefix("rid-")

    def fill(match: re.Match[str]) -> str:
        placeholder = match[0]  # e.g. "{pdf_page}"
        name = match[1]  # e.g. "pdf_page"
        if name not in values:
            raise ValueError(f"Unknown placeholder {placeholder} in {template!r}")
        if values[name] is None:
            raise ValueError(f"No value given for {placeholder} in {template!r}")
        return str(values[name])

    return _PLACEHOLDER.sub(fill, template)


_MANIFEST_FIELDS = (
    "group",
    "file_id",
    "source_path",
    "doc_title",
    "jurisdiction",
    "doc_type",
    "version",
)


def manifest_fields(row: ManifestRow) -> dict[str, Any]:
    """Return the ``Chunk`` fields copied from the manifest, keyed by field name.

    ``group``, ``file_id``, ``source_path``, ``doc_title``, ``jurisdiction``, ``doc_type`` and
    ``version``.
    """
    copied = {}
    for name in _MANIFEST_FIELDS:
        copied[name] = getattr(row, name)
    return copied


class ChunkIdMaker:
    """Builds the ``chunk_id`` values of one file and applies the repeat rule.

    Create one per file. The rule is in ``parsers/__init__.py``: ``<file_id>:<middle>:<part>``,
    and a middle already used in this file gets ``@`` plus ``repeat_marker`` (a record id for
    HTML, ``p`` plus the start page for PDF). For a file without numbered sections, call
    ``ids`` once for the whole file.

    G04.3 (two volumes) and G08.1 (main volume and appendices) each have two files under one
    ``file_id``. Their section numbers did not overlap when checked on 2026-11-04, and
    ``validate`` reports any duplicate ``chunk_id`` across files.
    """

    def __init__(self, file_id: str) -> None:
        self.file_id = file_id
        self._used: set[str] = set()  # middles already given out in this file

    def ids(self, middle: str, repeat_marker: str, parts: int) -> list[str]:
        """Return the ids for one section split into ``parts`` parts, numbered from 0.

        Raises ``ValueError`` if a middle repeats with the same marker.
        """
        if parts < 1:
            raise ValueError(f"parts must be 1 or more, got {parts}")
        if middle in self._used:
            middle = f"{middle}@{repeat_marker}"
            if middle in self._used:
                raise ValueError(f"{self.file_id}:{middle} is already used in this file")
        self._used.add(middle)
        chunk_ids = []
        for part in range(parts):
            chunk_ids.append(f"{self.file_id}:{middle}:{part}")
        return chunk_ids
