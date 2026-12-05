from pathlib import Path

from sfcode.config import load_settings


def test_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("CHUNKS_DIR", raising=False)
    monkeypatch.delenv("API_URL", raising=False)
    settings = load_settings()
    assert (settings.data_dir, settings.chunks_dir) == (Path("data"), Path("build/chunks"))
    assert settings.api_url == "http://localhost:8000"


def test_reads_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "shared drive" / "data"))
    monkeypatch.setenv("CHUNKS_DIR", str(tmp_path / "chunks"))
    monkeypatch.setenv("API_URL", "http://api:8000")
    settings = load_settings()
    assert settings.data_dir == tmp_path / "shared drive" / "data"
    assert settings.chunks_dir == tmp_path / "chunks"
    assert settings.api_url == "http://api:8000"


def test_blank_value_means_default(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "")
    monkeypatch.setenv("CHUNKS_DIR", "  ")
    settings = load_settings()
    assert (settings.data_dir, settings.chunks_dir) == (Path("data"), Path("build/chunks"))
