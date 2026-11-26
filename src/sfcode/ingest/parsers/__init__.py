"""Parsers: one module per manifest ``format``, each with one owner.

Every parser has the ``Parser`` signature (defined in ``common.py``): it takes a manifest
row and the path of that row's file and yields the file's chunks in document order.
Formats of later batches are added here when work on them starts.

PDF parsers use pdfplumber, which gives the position and font size of every character.
Format-independent helpers (splitting long sections, line and space cleanup, ``chunk_id``,
citation URL, manifest fields) are in ``common.py``; do not add helpers to this file.

Rules shared by all formats (format-specific points are in each module):

- One chunk per lowest-level numbered section. A section over 1024 tokens is split at
  paragraph or subsection boundaries (``(a)``, ``1.``); every part keeps the same
  ``section`` and titles, and the last part of ``chunk_id`` counts up from 0. A single
  paragraph over 1024 tokens is split again at line, then sentence boundaries
  (``split_long``). No chunk exceeds 1024 tokens. A repealed or reserved section (its text
  is only ``[Repealed.]`` or ``Reserved``) is still a chunk.
- Numbered items inside a section (``(a)``, ``1.``, ``A.``, ``i.``; the styles differ per
  code) are numbered three levels deep at most; deeper items are text of their level-3
  item. Chunks hold whole items where they fit, and the last entry of ``heading_path`` is
  the item the chunk starts in: the section number, the item number and the item's title
  if it has one (``180.2(b)1A Space-conditioning systems``, ``303(c)(5)(B)``;
  ``NA5.5.1 item 1`` when both numbers end in a digit).
- A heading whose own body is under 20 tokens and that has subsections is not a chunk; the
  heading and that body go into the ``heading_path`` of every chunk below it
  (``110.3.12 Final inspection: The final inspection shall be made …``). A short section
  without subsections is still a chunk (e.g. a one-line "This appendix is not adopted in
  San Francisco").
- Definitions: each term with its definition is one chunk, with the term as the last entry
  of ``heading_path``. A lead-in ending in a colon goes in the same chunk as the terms
  under it. A term over 1024 tokens is split at paragraph boundaries.
- Files without numbered sections are split at their own headings, one chunk per part:
  all-caps short lines in administrative bulletins, ``##`` in information sheets; the
  heading goes into ``heading_path``. Parts over 1024 tokens, and files without such
  headings, are split by paragraph. ``section`` and ``section_title`` are ``None``.
- ``chunk_id`` is ``<file_id>:<middle>:<part from 0>``. The middle is the section number
  when there is one. Without one, it is the file's own identifier: the file name without
  its extension, and without the ``IS_`` prefix for information sheets (``IS_M-06.md`` ->
  ``G13.3:M-06:0``, ``AB-020.html`` -> ``G13.7:AB-020:0``). It depends only on
  ``row.source_path``; parts count up from 0 through the whole file.
  When a section number repeats within one file (the Planning Code appendices restart at
  ``SEC. 1.``), the first occurrence is unchanged and later ones get a marker: ``@`` plus
  the record id for HTML, ``@p`` plus the start page for PDF (``G09.3:A6.205.1@p270:0``).
  ``ChunkIdMaker`` in ``common.py`` applies this rule.
- Tables in every format are rebuilt row by row: one line per row with cells joined by
  `` | ``, and a table chunk starts with the table title. A table split over several
  chunks repeats its title and header row in each, and the notes under a table stay with
  it. A table right after the item citing it goes with that item; other tables go with the
  section of the same number.
- A chunk never spans two files.
- Not in any chunk: running headers and footers, page numbers, tables of contents,
  indexes, covers and prefaces, text inside figures and figure captions, amendment
  history and editor's notes in HTML, authority notes at the end of PDF sections
  (``Authority cited—…``, ``Reference—…``, ``NOTE: Authority: …``), names and addresses in
  letterheads, and signatures.
- Line breaks: a line ending in a hyphen followed by a digit or a capital letter keeps the
  hyphen (join and keep it: ``U-0.069``, ``Type I-A``). Followed by a lowercase letter, it
  is a broken word (drop the hyphen and join), unless the file itself writes the two
  halves with a hyphen more often than as one word (``fire-resistance``). Files that never
  break words at line ends (the energy code, the ADA standards) also keep the hyphen when
  the file has neither spelling. Call ``count_hyphens`` on the whole file first and pass
  the result as ``counts`` to ``paragraph_text`` or ``join_broken_lines``, with
  ``keep_unknown=True`` for those files.
- Superscripts and subscripts are written with ``^`` and ``_`` (``ft^2``, ``CO_2``,
  ``AFUE^10``); stacked fractions are written ``7 3/4``.
- Spaces inserted inside section numbers are removed (``104A .2.7`` -> ``104A.2.7``,
  ``Section 136 ,`` -> ``Section 136,``); ``fix_section_spaces`` does this.
"""

from __future__ import annotations

from sfcode.ingest.parsers import (
    ada_pdf,
    amlegal_html,
    dbi_info_sheet_md,
    energy_code_pdf,
    state_code_pdf,
)
from sfcode.ingest.parsers.common import Parser

PARSERS: dict[str, Parser] = {
    "amlegal_html": amlegal_html.parse,
    "ada_pdf": ada_pdf.parse,
    "state_code_pdf": state_code_pdf.parse,
    "energy_code_pdf": energy_code_pdf.parse,
    "dbi_info_sheet_md": dbi_info_sheet_md.parse,
}
