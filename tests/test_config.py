from pathlib import Path

import pytest

from sfcode.config import load_settings


def test_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("CHUNKS_DIR", raising=False)
    monkeypatch.delenv("API_URL", raising=False)
    monkeypatch.delenv("MAX_CONCURRENT_QUESTIONS", raising=False)
    settings = load_settings()
    assert (settings.data_dir, settings.chunks_dir) == (Path("data"), Path("build/chunks"))
    assert settings.api_url == "http://localhost:8000"
    assert settings.max_concurrent_questions == 1


def test_reads_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "shared drive" / "data"))
    monkeypatch.setenv("CHUNKS_DIR", str(tmp_path / "chunks"))
    monkeypatch.setenv("API_URL", "http://api:8000")
    monkeypatch.setenv("MAX_CONCURRENT_QUESTIONS", "2")
    settings = load_settings()
    assert settings.data_dir == tmp_path / "shared drive" / "data"
    assert settings.chunks_dir == tmp_path / "chunks"
    assert settings.api_url == "http://api:8000"
    assert settings.max_concurrent_questions == 2


def test_blank_value_means_default(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "")
    monkeypatch.setenv("CHUNKS_DIR", "  ")
    settings = load_settings()
    assert (settings.data_dir, settings.chunks_dir) == (Path("data"), Path("build/chunks"))


def test_zero_questions_at_once_is_refused(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_QUESTIONS", "0")  # 0 would make every question wait
    with pytest.raises(ValueError, match="MAX_CONCURRENT_QUESTIONS=0"):
        load_settings()
