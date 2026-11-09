"""Parser for the 2010 ADA Standards for Accessible Design PDF (``format = ada_pdf``).

File: ``2010-design-standards.pdf`` (G12).

Splitting:

- Sections look like ``309.4 Operation.``. They are preceded by federal regulation text
  with sections such as ``§ 35.151``.
- Each paragraph starting with ``Advisory`` and a section number is its own chunk, with
  ``section`` set to e.g. ``Advisory 206.2.1`` and the ``advisory_nonbinding`` label
  (explanatory text from the Department of Justice, not a requirement).
- An Advisory headed ``(Continued)`` on the next page joins the previous paragraph. A
  further note under the same number (``Advisory 206.2.1 … Exception 2.``, 11 cases) is a
  repeat: ``ChunkIdMaker`` adds ``@p`` plus its start page.

Citation: ``pdf_page`` fills ``{pdf_page}`` in the template. Pages carry two or three
printed numbering schemes, so ``printed_page`` is ``None``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sfcode.manifest import ManifestRow
from sfcode.schema import Chunk


def parse(row: ManifestRow, path: Path) -> Iterator[Chunk]:
    """Yield the chunks of the ADA Standards PDF in document order."""
    raise NotImplementedError
