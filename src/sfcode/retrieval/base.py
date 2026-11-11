"""The interface every retrieval method implements.

BM25, dense and hybrid retrieval all implement ``Retriever``, so evaluation can swap one
method for another by changing a single argument. All methods index the text that
``index_text`` builds, so they are compared on the same input.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from sfcode.schema import Chunk


def index_text(chunk: Chunk) -> str:
    """Return the text every retrieval method indexes for ``chunk``.

    The first line joins ``doc_title``, each ``heading_path`` item and
    ``section section_title`` with `` > ``, leaving out the parts a chunk does not have
    (no headings, no numbered section); then a newline and ``text``.
    """
    # section and section_title are either both set or both None (checked by validate)
    section = f"{chunk.section} {chunk.section_title}" if chunk.section is not None else None
    # (a, *b, c) builds one tuple from a, every item of b, and c
    parts = (chunk.doc_title, *chunk.heading_path, section)
    title_line = " > ".join(part for part in parts if part)  # skip None and empty parts
    return f"{title_line}\n{chunk.text}"


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk."""

    chunk_id: str  # Chunk.chunk_id of the retrieved chunk
    score: float  # higher is more relevant; scales differ between methods


class Retriever(Protocol):
    def search(self, query: str, k: int, groups: Sequence[str] | None = None) -> list[Hit]:
        """Return up to ``k`` hits for ``query``, best first.

        ``groups`` limits results to chunks whose ``group`` is in it (e.g. ``["G04"]``);
        ``None`` searches all groups.
        """
        ...
