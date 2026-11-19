"""Read the file manifest and the list of SF amendments the state did not accept.

Which files to read always comes from ``DATA_DIR/manifest.csv``. Never walk the data
directory: it also contains Drive upload temp folders, ``.DS_Store`` and ``Icon\\r`` files
that are not data and are not listed in the manifest.

Both CSV files are UTF-8 with a header row. The file for a row is at
``DATA_DIR / row.source_path``.
"""

from __future__ import annotations

import csv
from collections.abc import Collection, Iterable
from dataclasses import dataclass, fields
from pathlib import Path

MANIFEST_FILE = "manifest.csv"
NOT_ACCEPTED_FILE = "not_accepted_by_state.csv"


@dataclass(frozen=True)
class ManifestRow:
    """One row of ``manifest.csv``, limited to the columns the code uses."""

    source_path: str  # path relative to DATA_DIR: "in_use/<group folder>/.../<file>"
    group: str  # regulation group "G01" to "G16"; "S03" on the American Legal export row
    file_id: str  # e.g. "G04.3"; several files can share one (a multi-volume set, a series)
    status: str  # "in_use" files are read; "source" (the originals) and "reference" files never are
    batch: str  # "1" for the first batch, "later" for the rest, empty when not in use
    format: str  # selects the parser, see sfcode.ingest.parsers.PARSERS
    jurisdiction: str  # "CA" state, "SF" city, "US" federal
    # code, amendment, interpretation, guideline, legislation, letter or findings;
    # "source" on the American Legal export row
    doc_type: str
    doc_title: str  # document title shown with every citation
    version: str  # edition, ordinance coverage or printed date, shown with every citation
    # Column "citation.url_template"; placeholders {pdf_page}, {pdf_page_minus_1} or {rid}.
    citation_url_template: str


@dataclass(frozen=True)
class NotAccepted:
    """One row of ``not_accepted_by_state.csv``: an SF amendment the state did not accept."""

    target_file_id: str  # file_id of the SF code file that contains the amendment
    # A chunk matches this section or any subsection ("307.1" also matches "307.1.1").
    # None when the CSV cell is empty; match_text is used instead.
    section: str | None
    # The CSV cell holds alternatives separated by "|"; a chunk matches when its section,
    # section_title and text joined with spaces contain any of them (case-sensitive).
    # Empty pieces are dropped, so an empty cell gives () and matches nothing.
    match_text: tuple[str, ...]
    what_was_not_accepted: str  # the change, as described in the state's letter
    legal_basis: str  # the statute the letter cites
    letter_file_id: str  # file_id of the state's determination letter
    letter_date: str  # date of that letter, YYYY-MM-DD


# ManifestRow field -> CSV column. They are the same except one: a field name cannot
# contain the dot in "citation.url_template".
_MANIFEST_COLUMNS: dict[str, str] = {f.name: f.name for f in fields(ManifestRow)} | {
    "citation_url_template": "citation.url_template"
}
_NOT_ACCEPTED_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(NotAccepted))


def load_manifest(data_dir: Path) -> list[ManifestRow]:
    """Read ``data_dir / "manifest.csv"`` and return every row in file order."""
    records = _read_csv(data_dir / MANIFEST_FILE, _MANIFEST_COLUMNS.values())
    return [
        ManifestRow(**{field: record[column] for field, column in _MANIFEST_COLUMNS.items()})
        for record in records
    ]


def select_rows(rows: Iterable[ManifestRow], batch: str | None = "1") -> list[ManifestRow]:
    """Keep rows whose status is ``in_use`` and, when ``batch`` is given, whose batch equals it.

    ``batch=None`` keeps every in-use row regardless of batch.
    """
    return [row for row in rows if row.status == "in_use" and (batch is None or row.batch == batch)]


def load_not_accepted(data_dir: Path) -> list[NotAccepted]:
    """Read ``data_dir / "not_accepted_by_state.csv"``.

    An empty ``section`` becomes ``None``; ``match_text`` is split on ``"|"``.
    """
    records = _read_csv(data_dir / NOT_ACCEPTED_FILE, _NOT_ACCEPTED_COLUMNS)
    return [
        NotAccepted(
            target_file_id=record["target_file_id"],
            section=record["section"] or None,
            match_text=tuple(piece for piece in record["match_text"].split("|") if piece),
            what_was_not_accepted=record["what_was_not_accepted"],
            legal_basis=record["legal_basis"],
            letter_file_id=record["letter_file_id"],
            letter_date=record["letter_date"],
        )
        for record in records
    ]


def _read_csv(path: Path, columns: Collection[str]) -> list[dict[str, str]]:
    """Read a CSV file with a header row and return one dict per row.

    Raises ``ValueError`` listing the ``columns`` missing from the header. ``utf-8-sig``
    also reads files that Excel saved with a byte-order mark.
    """
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [column for column in columns if column not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"{path}: missing column(s): {', '.join(missing)}")
        return list(reader)
