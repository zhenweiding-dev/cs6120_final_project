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
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one 2025 state code PDF in document order."""
    raise NotImplementedError
