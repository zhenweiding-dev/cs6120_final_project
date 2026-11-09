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
   empties ``CHUNKS_DIR``, so files of sources that are no longer in the manifest do not
   linger; a run limited to some formats replaces only their files.

Chunks are build output: they are not committed or shared. The same code and the same input
must give the same chunks.
"""

from __future__ import annotations


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline and return the exit code: 0 if no validation problem was found.

    ``argv`` defaults to ``sys.argv[1:]``.
    """
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
