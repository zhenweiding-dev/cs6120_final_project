"""Checks that every chunk must pass before chunk files are written.

Checks done by ``validate``:

- required fields are not empty: ``doc_title``, ``text`` and ``citation.url``;
  ``section`` and ``section_title`` are either both set or both ``None`` (files without
  numbered sections);
- ``tokens`` is at most 512;
- ``chunk_id`` is unique across all chunks, not only within one file;
- ``labels`` only contains values from ``LABELS``.
"""

from __future__ import annotations

from collections.abc import Iterable

from sfcode.schema import Chunk


def validate(chunks: Iterable[Chunk]) -> list[str]:
    """Run every check and return one description per problem; empty means all passed.

    Each description starts with the ``chunk_id`` and names the failed check.
    """
    raise NotImplementedError
