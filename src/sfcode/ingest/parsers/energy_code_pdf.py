"""Parser for the 2025 California Energy Code PDFs (``format = energy_code_pdf``).

Files: ``CEC-400-2025-010-F.pdf`` (main volume) and ``CEC-400-2025-010-AP.pdf`` (reference
appendices), G08.

Splitting:

- Headings look like ``SECTION 140.3 – PRESCRIPTIVE REQUIREMENTS FOR BUILDING ENVELOPES``;
  the appendix volume has three numbering series, ``JA``, ``NA`` and ``RA`` (``JA4.2.1``).
- Every page repeats the current section's title at the top. It is a running header, not
  a heading, and must be dropped; a page can carry the header of a section other than the
  one its body belongs to.
- Sections are long; over 512 tokens, split at the ``(a)`` level, with the letter in
  ``section`` (e.g. ``150.0(c)``).

Cleaning: line breaks after ``U-`` and similar are common here (``U-`` then ``0.069``):
join them and keep the hyphen.

Citation: ``pdf_page`` fills ``{pdf_page}`` in the template. In the main volume the printed
page number is the PDF page minus 16; the appendix volume prints numbers such as ``JA1-11``
and ``RA2-6``, so read them from the page.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one Energy Code PDF in document order."""
    raise NotImplementedError
