"""Parser for Department of Building Inspection information sheets (``dbi_info_sheet_pdf``).

Files: ``information_sheets/*.pdf`` (G13).

Splitting: no numbered sections, so the sheet is split by paragraph. The first page has a
header block with ``NO.``, ``DATE``, ``SUBJECT``, ``SECTIONS INVOLVED`` and
``DISCUSSION``.

``doc_title`` and ``version`` (the printed date) come from the manifest; they are not read
from the header. The middle part of ``chunk_id`` is the file name without the ``IS_`` prefix
and the extension (``IS_M-06.pdf`` -> ``G13.3:M-06:0``, ``IS_G-29_ResourceSheet.pdf`` ->
``G13.3:G-29_ResourceSheet:0``), not the OCR'd header, which is unreliable.

Cleaning: dropped are the names, address and phone numbers above the header, and the
``Page x of y`` lines.

Citation: ``pdf_page`` fills ``{pdf_page}`` in the template; ``printed_page`` is the page
number printed on the page.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of one information sheet PDF in document order."""
    raise NotImplementedError
