"""Build chunk files from the regulation files listed in the manifest.

Usage::

    uv run --env-file .env python -m sfcode.ingest

Pipeline:

1. Load settings (``DATA_DIR``, ``CHUNKS_DIR``).
2. Read the manifest and select rows: status ``in_use``, batch ``1`` by default.
3. For each row, pick the parser by ``row.format`` from ``PARSERS`` and run it on
   ``DATA_DIR / row.source_path``.
4. Add the ``not_accepted_by_state`` label to chunks that match a row of
   ``not_accepted_by_state.csv`` (see ``NotAccepted``). Parsers only see their own file,
   so this is done here, once for all formats.
5. Validate all chunks together with ``validate(chunks)``: ``chunk_id`` must be unique
   across files, not only within one.
6. Write ``CHUNKS_DIR/<group folder>/<source file stem>.jsonl`` with ``chunk_to_dict``,
   one chunk per line as JSON, UTF-8. The group folder is the folder right under
   ``in_use/`` in ``source_path`` (e.g. ``G04_building``). A run over all formats first
   deletes the ``.jsonl`` files in ``CHUNKS_DIR``, so files of sources that are no longer
   in the manifest do not linger; a run limited to some formats (``--format``) replaces
   only their files. When validation finds a problem, nothing is written or deleted.

Chunks are build output: they are not committed or shared. The same code and the same input
must give the same chunks.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path

from sfcode.config import load_settings
from sfcode.ingest.parsers import PARSERS
from sfcode.ingest.validate import validate
from sfcode.manifest import NotAccepted, load_manifest, load_not_accepted, select_rows
from sfcode.schema import Chunk, chunk_to_dict

NOT_ACCEPTED_LABEL = "not_accepted_by_state"


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline and return the exit code: 0 if no validation problem was found.

    ``argv`` defaults to ``sys.argv[1:]``.
    """
    args = _parse_args(argv)  # argv is None or a list of command-line arguments
    settings = load_settings()  # the data path and chunks path
    # all the in_use and batch 1 files in manifest
    rows = select_rows(load_manifest(settings.data_dir))
    # with --format, parse only the files of those formats
    todo = [row for row in rows if not args.format or row.format in args.format]
    not_accepted = load_not_accepted(settings.data_dir)

    chunks_by_file: dict[str, list[Chunk]] = {}
    # enumerate(..., start=1) gives (1, row), (2, row), ... for the progress count
    for number, row in enumerate(todo, start=1):
        # progress on stderr; the last line shows which file a parser failed on
        print(f"[{number}/{len(todo)}] {row.source_path}", file=sys.stderr)
        parse = PARSERS[row.format]
        chunks = parse(row, settings.data_dir / row.source_path)
        chunks_by_file[row.source_path] = [
            add_not_accepted_label(chunk, not_accepted) for chunk in chunks
        ]

    # validate all files together, so a chunk_id repeated across files is caught too
    all_chunks = [chunk for chunks in chunks_by_file.values() for chunk in chunks]
    problems = validate(all_chunks)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"{len(problems)} problem(s) found; no chunk files were written.", file=sys.stderr)
        return 1  # return before deleting or writing, so the last good chunks stay

    if not args.format:
        _remove_old_chunk_files(settings.chunks_dir)
    for source_path, chunks in chunks_by_file.items():
        write_chunk_file(settings.chunks_dir / chunk_file_path(source_path), chunks)
    print(f"Wrote {len(all_chunks)} chunks from {len(todo)} files to {settings.chunks_dir}")
    return 0


def chunk_file_path(source_path: str) -> Path:
    """Return the chunk file for a source file, relative to ``CHUNKS_DIR``.

    Files in subfolders still go straight into the group folder, so every group is one
    flat folder: ``in_use/G13_dbi_guidance/administrative_bulletins/AB-001.html`` ->
    ``G13_dbi_guidance/AB-001.jsonl``.
    """
    path = Path(source_path)
    # parts splits a path into its pieces: ("in_use", "G13_dbi_guidance", ...)
    # stem is the file name without its last extension: "AB-001.html" -> "AB-001"
    # each chunk file is located only in its group folder, not in nested subfolders
    return Path(path.parts[1]) / f"{path.stem}.jsonl"


def write_chunk_file(path: Path, chunks: Iterable[Chunk]) -> None:
    """Write ``chunks`` to ``path`` as JSON Lines, one chunk per line.

    An existing file is replaced, not appended to, so running ingest twice gives the same
    file. ``load_chunks`` in ``schema.py`` reads these files back.
    """
    path.parent.mkdir(parents=True, exist_ok=True)  # create the group folder if missing
    with path.open("w", encoding="utf-8") as f:  # "w" empties an existing file first
        for chunk in chunks:
            # ensure_ascii=False keeps characters like ¾ as they are instead of \u00be
            # json.dumps converts the chunk dictionary to a JSON string
            f.write(json.dumps(chunk_to_dict(chunk), ensure_ascii=False) + "\n")


def add_not_accepted_label(chunk: Chunk, not_accepted: Sequence[NotAccepted]) -> Chunk:
    """Return ``chunk`` with the ``not_accepted_by_state`` label if any list row matches it.

    Parsers only see their own file, so the label is added here, once for all formats.
    """
    # any() is True as soon as one row matches, and stops checking the rest
    if not any(_matches(chunk, row) for row in not_accepted):
        return chunk
    # Chunk is frozen: replace() makes a copy with new labels; (*a, b) is tuple a plus b
    return replace(chunk, labels=(*chunk.labels, NOT_ACCEPTED_LABEL))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line options; ``--format`` lets each member run only their parser."""
    parser = argparse.ArgumentParser(prog="python -m sfcode.ingest")
    parser.add_argument(
        "--format",
        action="append",  # can be given more than once: --format a --format b
        choices=sorted(PARSERS),  # names other than the PARSERS keys are rejected
        help="only parse files of this format; repeatable; default: all formats",
    )
    return parser.parse_args(argv)  # argv=None makes argparse read sys.argv[1:]


def _matches(chunk: Chunk, row: NotAccepted) -> bool:
    """Apply the chunk spec's rule for one row of ``not_accepted_by_state.csv``."""
    if chunk.file_id != row.target_file_id:
        return False
    if row.section is not None:
        # "307.1" matches "307.1" and subsections like "307.1.1", but not "307.10"
        return chunk.section is not None and (
            chunk.section == row.section or chunk.section.startswith(row.section + ".")
        )
    # no section in the list: the heading may be split between section and section_title
    joined = " ".join(part for part in (chunk.section, chunk.section_title, chunk.text) if part)
    return any(text in joined for text in row.match_text)


def _remove_old_chunk_files(chunks_dir: Path) -> None:
    """Delete the ``.jsonl`` files of earlier runs, so sources no longer in the manifest go.

    Only ``.jsonl`` files are deleted, never folders or other files, so a mistyped
    ``CHUNKS_DIR`` cannot wipe out anything else.
    """
    # rglob("*.jsonl") finds matching files in all subfolders; a missing folder finds none
    for path in chunks_dir.rglob("*.jsonl"):
        path.unlink()  # unlink deletes one file


if __name__ == "__main__":
    raise SystemExit(main())
