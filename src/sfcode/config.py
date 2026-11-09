"""Runtime settings.

This is the only module that reads environment variables; everything else receives a
``Settings`` object.

- ``DATA_DIR``: folder that holds ``manifest.csv``, ``not_accepted_by_state.csv`` and the
  regulation files. Default ``./data``.
- ``CHUNKS_DIR``: folder where ingest writes the chunk files. Default ``./build/chunks``.

An empty value counts as unset.

Relative paths are relative to the working directory, so commands are run from the
repository root.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_DIR = "./data"
DEFAULT_CHUNKS_DIR = "./build/chunks"


@dataclass(frozen=True)
class Settings:
    data_dir: Path  # DATA_DIR
    chunks_dir: Path  # CHUNKS_DIR


def load_settings() -> Settings:
    """Read ``DATA_DIR`` and ``CHUNKS_DIR``, using the defaults for any that are unset."""
    return Settings(
        data_dir=_env_path("DATA_DIR", DEFAULT_DATA_DIR),
        chunks_dir=_env_path("CHUNKS_DIR", DEFAULT_CHUNKS_DIR),
    )


def _env_path(name: str, default: str) -> Path:
    """Return ``name`` as a path, or ``default`` when unset or blank."""
    value = os.environ.get(name, "").strip()
    return Path(value or default)
