"""Format-independent helpers shared by all parsers.

How headings and sections are recognized differs per format and stays in each parser.
What happens after that is the same for every format (chunk spec sections 2 to 4), so it
lives here once: splitting long sections, cleaning extracted text, building ``chunk_id``,
filling the citation URL and copying the manifest fields.

Helpers go in this module, not in ``parsers/__init__.py``: that file imports every parser,
so a parser importing from it would be a circular import.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk

# A parser takes one manifest row and the path of its file and yields the file's chunks in
# document order. Defined here, not in parsers/__init__.py, so parsers can import it.
type Parser = Callable[[ManifestRow, Path], Iterator[Chunk]]


def split_long(paragraphs: Sequence[str], limit: int = 512) -> list[str]:
    """Group consecutive paragraphs into parts of at most ``limit`` tokens.

    Parts break at paragraph or subsection boundaries; tokens are counted with
    ``sfcode.ingest.tokens.count_tokens``. A single paragraph over the limit is split again
    at sentence or line boundaries, so no part exceeds ``limit``. Returns one string per
    part, in order.
    """
    raise NotImplementedError


def join_broken_lines(text: str) -> str:
    """Join lines broken by PDF extraction.

    A line ending in a hyphen followed by a lowercase letter is a broken word: drop the
    hyphen and join. Followed by a digit (``U-`` then ``0.069``), the hyphen is part of the
    text: join and keep it.
    """
    raise NotImplementedError


def fix_section_spaces(text: str) -> str:
    """Remove spaces that extraction inserts in section references.

    ``104A .2.7`` becomes ``104A.2.7`` and ``Section 136 ,`` becomes ``Section 136,``.
    """
    raise NotImplementedError


def fill_url(template: str, *, pdf_page: int | None = None, rid: str | None = None) -> str:
    """Fill a manifest ``citation.url_template``.

    Placeholders: ``{pdf_page}`` (1-based page), ``{pdf_page_minus_1}`` (the same page minus
    one) and ``{rid}`` (record id without the ``rid-`` prefix, e.g. ``0-0-0-22334``).
    """
    raise NotImplementedError


def manifest_fields(row: ManifestRow) -> dict[str, Any]:
    """Return the ``Chunk`` fields copied from the manifest, keyed by field name.

    ``group``, ``file_id``, ``source_path``, ``doc_title``, ``jurisdiction``, ``doc_type`` and
    ``version``.
    """
    raise NotImplementedError


class ChunkIdMaker:
    """Builds the ``chunk_id`` values of one file and applies the repeat rule.

    Create one per file. The rule is in ``parsers/__init__.py``: ``<file_id>:<middle>:<part>``,
    and a middle already used in this file gets ``@`` plus ``repeat_marker`` (a record id for
    HTML, ``p`` plus the start page for PDF).

    G04.3 (two volumes) and G08.1 (main volume and appendices) each have two files under one
    ``file_id``. Their section numbers did not overlap when checked on 2026-11-04, and
    ``validate`` reports any duplicate ``chunk_id`` across files.
    """

    def __init__(self, file_id: str) -> None:
        raise NotImplementedError

    def ids(self, middle: str, repeat_marker: str, parts: int) -> list[str]:
        """Return the ids for one section split into ``parts`` parts, numbered from 0."""
        raise NotImplementedError
