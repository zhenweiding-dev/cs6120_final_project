"""The chunk: the unit that parsers produce, retrievers index and answers cite.

Field names and meanings follow the team's chunk spec. Fields that share a name with a
manifest column are copied from the manifest, never hard-coded in a parser. On disk a chunk
is one JSON object per line, with ``citation`` as a nested object. Everything that writes or
reads chunk files goes through the three functions at the end of this module, so that the
nested ``Citation`` and the tuple fields come back the same way everywhere.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LABELS: frozenset[str] = frozenset(
    {
        # SF amendment the state did not accept for filing. Added by ingest after parsing,
        # by matching chunks against not_accepted_by_state.csv.
        "not_accepted_by_state",
        # "Advisory" paragraph of the 2010 ADA Standards (G12.1): explanatory, not a
        # requirement. Added by the ada_pdf parser.
        "advisory_nonbinding",
    }
)


@dataclass(frozen=True)
class Citation:
    """Where the chunk can be read online."""

    url: str  # manifest citation.url_template with its placeholder filled in
    pdf_page: int | None  # 1-based PDF page where the chunk starts; None for HTML
    printed_page: str | None  # page number printed on that page, e.g. "9-59"; None if absent


@dataclass(frozen=True)
class Chunk:
    """One retrievable, citable piece of a regulation file."""

    # "<file_id>:<section number or file stem>:<part from 0>", with a marker after the middle
    # when a section number repeats in one file; same input, same id. The rule is in
    # sfcode.ingest.parsers.
    chunk_id: str
    group: str  # copied from the manifest
    file_id: str  # copied from the manifest
    source_path: str  # copied from the manifest; relative to DATA_DIR
    doc_title: str  # copied from the manifest
    jurisdiction: str  # copied from the manifest: "CA", "SF" or "US"
    doc_type: str  # copied from the manifest
    version: str  # copied from the manifest
    section: str | None  # section number as printed ("11B-208.3.2"); None if unnumbered
    section_title: str | None  # section heading from the source; None if unnumbered
    heading_path: tuple[str, ...]  # parent headings from the source, outermost first
    text: str  # cleaned body text from the source, without the section number and title
    citation: Citation  # built from the manifest template and the source page or record id
    labels: tuple[str, ...]  # values from LABELS, set during ingest (see LABELS); usually empty
    tokens: int  # number of tokens in text, counted with the bge-m3 tokenizer


def chunk_to_dict(chunk: Chunk) -> dict[str, Any]:
    """Return ``chunk`` as a JSON-ready dict: ``citation`` nested, tuples as lists."""
    data = asdict(chunk)
    data["heading_path"] = list(chunk.heading_path)  # convert tuple to list for JSON
    data["labels"] = list(chunk.labels)
    return data


def chunk_from_dict(data: dict[str, Any]) -> Chunk:
    """Rebuild a ``Chunk`` from ``chunk_to_dict`` output.

    ``chunk_from_dict(chunk_to_dict(c)) == c`` for every chunk.
    """
    fields = dict(data)
    fields["heading_path"] = tuple(fields["heading_path"])
    fields["labels"] = tuple(fields["labels"])
    # **: unpack the nested dict into Citation's keyword arguments
    fields["citation"] = Citation(**fields["citation"])
    return Chunk(**fields)


def load_chunks(chunks_dir: Path) -> dict[str, Chunk]:
    """Read every ``.jsonl`` file under ``chunks_dir`` and return the chunks by ``chunk_id``.

    Retrieval, evaluation, answer generation, the API and the UI all use this to look up a
    chunk's text and citation from a ``Hit``. Raises ``ValueError`` when two files hold the
    same ``chunk_id``, which usually means stale chunk files are left in ``chunks_dir``.
    Raises ``FileNotFoundError`` when ``chunks_dir`` does not exist, so a wrong ``CHUNKS_DIR``
    fails loudly instead of returning no chunks."""
    if not chunks_dir.is_dir():
        raise FileNotFoundError(
            f"No chunk folder at {chunks_dir}. Build the chunks first with "
            "`uv run --env-file .env python -m sfcode.ingest`, or set CHUNKS_DIR in .env."
        )
    chunks: dict[str, Chunk] = {}
    for path in sorted(chunks_dir.rglob("*.jsonl")):
        # One .jsonl file per source file, one chunk per line.
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                chunk = chunk_from_dict(json.loads(line))
                if chunk.chunk_id in chunks:
                    raise ValueError(f"Duplicate chunk_id {chunk.chunk_id!r} in {path}")
                chunks[chunk.chunk_id] = chunk
    return chunks
