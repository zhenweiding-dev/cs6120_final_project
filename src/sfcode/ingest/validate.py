"""Checks that every chunk must pass before chunk files are written.

Checks done by ``validate``:

- required fields are not empty: ``doc_title``, ``text`` and ``citation.url``;
  ``section`` and ``section_title`` are either both set or both ``None`` (files without
  numbered sections);
- ``tokens`` is at most 1024;
- ``chunk_id`` is unique across all chunks, not only within one file;
- ``labels`` only contains values from ``LABELS``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from sfcode.schema import LABELS, Chunk

MAX_TOKENS = 1024


def validate(chunks: Iterable[Chunk]) -> list[str]:
    """Run every check and return one description per problem; empty means all passed.

    Each description starts with the ``chunk_id`` and names the failed check.
    """
    problems: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen:
            problems.append(f"{chunk.chunk_id}: duplicate chunk_id")
        seen.add(chunk.chunk_id)
        problems.extend(f"{chunk.chunk_id}: {problem}" for problem in _check(chunk))
    return problems


def _check(chunk: Chunk) -> Iterator[str]:
    """Yield the checks one chunk fails, except the chunk_id check that needs all chunks."""
    required = {
        "doc_title": chunk.doc_title,
        "text": chunk.text,
        "citation.url": chunk.citation.url,
    }
    for name, value in required.items():
        if not value.strip():
            yield f"{name} is empty"
    if (chunk.section is None) != (chunk.section_title is None):
        yield "section and section_title must both be set or both be None"
    if chunk.tokens > MAX_TOKENS:
        yield f"{chunk.tokens} tokens, over {MAX_TOKENS}"
    unknown = sorted(set(chunk.labels) - LABELS)
    if unknown:
        yield f"unknown label(s): {', '.join(unknown)}"
