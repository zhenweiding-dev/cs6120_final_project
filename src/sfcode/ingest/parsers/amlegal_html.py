"""Parser for American Legal Publishing HTML exports (``format = amlegal_html``).

Files: the ``sf_*.html`` code exports (G01, G04, G09) and one file per Administrative
Bulletin (``administrative_bulletins/AB-xxx.html``, G13).

Splitting:

- Each record is a ``<div id="rid-0-0-0-N" class="...">``.
- Planning Code sections look like ``SEC. 311.  PERMIT REVIEW PROCEDURES.``; ``section`` is
  ``311``. The SF building-type codes follow the state code's SECTION numbering.
- Subsections such as ``(a)(1)`` are body text, not headings; long sections are split at
  their boundaries.
- Administrative Bulletins have no numbered sections and are split by paragraph. Their
  header is a table; its number, date and title are already in the manifest's
  ``doc_title`` and ``version`` and are not repeated in ``text``.

Cleaning:

- Each SF amendment is preceded by an ``Explanation`` record (``Revise this section as
  follows:``). It stays out of ``text`` but may be appended to ``section_title``, e.g.
  ``Equivalency (Revise this section as follows)``.
- ``<span class="Unchanged">`` (state code wording) and the ``[←]`` deletion marker are
  kept as text for now.
- Dropped: amendment history (``AMENDMENT HISTORY``, ``History``, e.g. ``(Added by Ord.
  ...)``), editor's notes (mostly ``(See Interpretations related to this Section.)``),
  section lists, and the signature at the end of bulletins (``Originally Signed By:`` and
  the name).
- ``<Link class="Jump">`` text ends in newlines and tabs, which leave spaces inside section
  references (``Section 136 ,``); join them back.

Citation: ``url`` fills ``{rid}`` with the record id without the ``rid-`` prefix
(``0-0-0-N``); ``pdf_page`` and ``printed_page`` are ``None``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one American Legal HTML file in document order."""
    raise NotImplementedError
