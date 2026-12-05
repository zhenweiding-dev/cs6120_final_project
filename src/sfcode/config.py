"""Runtime settings.

This is the only module that reads environment variables; everything else receives a
``Settings`` object.

- ``DATA_DIR``: folder that holds ``manifest.csv``, ``not_accepted_by_state.csv`` and the
  regulation files. Default ``./data``.
- ``CHUNKS_DIR``: folder where ingest writes the chunk files. Default ``./build/chunks``.
- ``LLM_BASE_URL``: OpenAI-compatible endpoint of the model that writes answers, such as
  ``http://<host>:8000/v1``. No default.
- ``LLM_MODEL``: name of the model served there. No default.
- ``LLM_API_KEY``: key for that endpoint. Default ``EMPTY``, for a server without a key.
- ``API_URL``: address of the API that the web page asks. Default ``http://localhost:8000``,
  the API on the same machine; Docker Compose sets it to the API's container.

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
DEFAULT_LLM_API_KEY = "EMPTY"
DEFAULT_API_URL = "http://localhost:8000"


@dataclass(frozen=True)
class Settings:
    data_dir: Path  # DATA_DIR
    chunks_dir: Path  # CHUNKS_DIR
    llm_base_url: str | None = None  # LLM_BASE_URL
    llm_model: str | None = None  # LLM_MODEL
    llm_api_key: str = DEFAULT_LLM_API_KEY  # LLM_API_KEY
    api_url: str = DEFAULT_API_URL  # API_URL


def load_settings() -> Settings:
    """Read the variables above, using the defaults for any that are unset."""
    return Settings(
        data_dir=_env_path("DATA_DIR", DEFAULT_DATA_DIR),
        chunks_dir=_env_path("CHUNKS_DIR", DEFAULT_CHUNKS_DIR),
        llm_base_url=_env_text("LLM_BASE_URL"),
        llm_model=_env_text("LLM_MODEL"),
        llm_api_key=_env_text("LLM_API_KEY") or DEFAULT_LLM_API_KEY,
        api_url=_env_text("API_URL") or DEFAULT_API_URL,
    )


def _env_path(name: str, default: str) -> Path:
    """Return ``name`` as a path, or ``default`` when unset or blank."""
    value = os.environ.get(name, "").strip()
    return Path(value or default)


def _env_text(name: str) -> str | None:
    """Return ``name`` without surrounding spaces, or ``None`` when unset or blank."""
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    return value
