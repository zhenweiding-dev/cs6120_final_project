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

from collections.abc import Iterator
from pathlib import Path

from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one short PDF in document order."""
    raise NotImplementedError
