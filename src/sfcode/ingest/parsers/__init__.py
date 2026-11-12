"""Parsers: one module per manifest ``format``, each with one owner.

Every parser has the ``Parser`` signature (defined in ``common.py``): it takes a manifest
row and the path of that row's file and yields the file's chunks in document order.
Formats of later batches are added here when work on them starts.

PDF parsers use pdfplumber, which gives the position and font size of every character.
Format-independent helpers (splitting long sections, line and space cleanup, ``chunk_id``,
citation URL, manifest fields) are in ``common.py``; do not add helpers to this file.

Rules shared by all formats (format-specific points are in each module):

- One chunk per lowest-level numbered section. A section over 512 tokens is split at
  paragraph or subsection boundaries (``(a)``, ``1.``); every part keeps the same
  ``section`` and titles, and the last part of ``chunk_id`` counts up from 0. A single
  paragraph over 512 tokens (the state code definitions in Section 202 run to about 70k
  tokens) is split again at sentence or line boundaries. No chunk exceeds 512 tokens.
- A heading whose own body is under 20 tokens and that has subsections is not a chunk; it
  goes into the ``heading_path`` of the next chunk. A short section without subsections is
  still a chunk (e.g. a one-line "This appendix is not adopted in San Francisco").
- Files without numbered sections are split by paragraph, at most 512 tokens per chunk,
  with ``section`` and ``section_title`` set to ``None``.
- ``chunk_id`` is ``<file_id>:<middle>:<part from 0>``. The middle is the section number
  when there is one. Without one, it is the file's own identifier: the file name without
  its extension, and without the ``IS_`` prefix for information sheets (``IS_M-06.pdf`` ->
  ``G13.3:M-06:0``, ``AB-020.html`` -> ``G13.7:AB-020:0``). It depends only on
  ``row.source_path``; parts count up from 0 through the whole file.
  When a section number repeats within one file (the Planning Code appendices restart at
  ``SEC. 1.``), the first occurrence is unchanged and later ones get a marker: ``@`` plus
  the record id for HTML, ``@p`` plus the start page for PDF (``G09.3:A6.205.1@p270:0``).
  ``ChunkIdMaker`` in ``common.py`` applies this rule.
- Tables keep their text; HTML tables become one line per row with cells joined by
  `` | ``. Tables broken up by PDF extraction are left as extracted.
- A chunk never spans two files.
- Not in any chunk: running headers and footers, page numbers, tables of contents,
  indexes, covers and prefaces, text inside figures and figure captions.
- Line breaks: a line ending in a hyphen followed by a lowercase letter is a broken word
  (drop the hyphen and join); followed by a digit or a capital letter, the hyphen is part
  of the text (join and keep it).
- Spaces inserted inside section numbers are removed (``104A .2.7`` -> ``104A.2.7``).
"""

from __future__ import annotations

from sfcode.ingest.parsers import (
    ada_pdf,
    amlegal_html,
    dbi_info_sheet_pdf,
    energy_code_pdf,
    short_pdf,
    state_code_pdf,
)
from sfcode.ingest.parsers.common import Parser

PARSERS: dict[str, Parser] = {
    "amlegal_html": amlegal_html.parse,
    "ada_pdf": ada_pdf.parse,
    "short_pdf": short_pdf.parse,
    "state_code_pdf": state_code_pdf.parse,
    "energy_code_pdf": energy_code_pdf.parse,
    "dbi_info_sheet_pdf": dbi_info_sheet_pdf.parse,
}
