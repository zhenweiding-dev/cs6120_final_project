"""Smoke test: every module imports, and every batch-1 format has a parser."""

from __future__ import annotations

import importlib
import pkgutil

import sfcode

BATCH_1_FORMATS = {
    "amlegal_html",
    "ada_pdf",
    "short_pdf",
    "state_code_pdf",
    "energy_code_pdf",
    "dbi_info_sheet_pdf",
}


def test_modules_import_and_parsers_cover_batch_1() -> None:
    for module in pkgutil.walk_packages(sfcode.__path__, prefix="sfcode."):
        importlib.import_module(module.name)

    from sfcode.ingest.parsers import PARSERS

    # Later batches add formats; the first batch must always stay covered.
    assert set(PARSERS) >= BATCH_1_FORMATS
