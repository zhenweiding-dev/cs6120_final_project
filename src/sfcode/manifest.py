"""Read the file manifest and the list of SF amendments the state did not accept.

Which files to read always comes from ``DATA_DIR/manifest.csv``. Never walk the data
directory: it also contains Drive upload temp folders, ``.DS_Store`` and ``Icon\\r`` files
that are not data and are not listed in the manifest.

Both CSV files are UTF-8 with a header row. The file for a row is at
``DATA_DIR / row.source_path``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ManifestRow:
    """One row of ``manifest.csv``, limited to the columns the code uses."""

    source_path: str  # path relative to DATA_DIR: "in_use/<group folder>/.../<file>"
    group: str  # regulation group "G01" to "G16"; "S03" on the American Legal export row
    file_id: str  # e.g. "G04.3"; several files can share one (a multi-volume set, a series)
    status: str  # "in_use" files are read; "source" files (the originals) never are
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
    match_text: tuple[str, ...]
    what_was_not_accepted: str  # the change, as described in the state's letter
    legal_basis: str  # the statute the letter cites
    letter_file_id: str  # file_id of the state's determination letter
    letter_date: str  # date of that letter, YYYY-MM-DD


def load_manifest(data_dir: Path) -> list[ManifestRow]:
    """Read ``data_dir / "manifest.csv"`` and return every row in file order."""
    raise NotImplementedError


def select_rows(rows: Iterable[ManifestRow], batch: str | None = "1") -> list[ManifestRow]:
    """Keep rows whose status is ``in_use`` and, when ``batch`` is given, whose batch equals it.

    ``batch=None`` keeps every in-use row regardless of batch.
    """
    raise NotImplementedError


def load_not_accepted(data_dir: Path) -> list[NotAccepted]:
    """Read ``data_dir / "not_accepted_by_state.csv"``.

    An empty ``section`` becomes ``None``; ``match_text`` is split on ``"|"``.
    """
    raise NotImplementedError
