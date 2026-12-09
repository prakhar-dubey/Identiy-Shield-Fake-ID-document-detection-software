"""Pytest fixtures providing isolated databases and temporary storage."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest

from config.settings import Settings, reload_settings
from database.connection import init_db, reset_engine


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    """Configure an isolated database and private storage directory per test."""
    db_file = (tmp_path / "test_identityshield.db").as_posix()
    storage_root = tmp_path / "storage" / "private"
    temp_dir = tmp_path / "storage" / "tmp"
    models_dir = Path(__file__).resolve().parent.parent / "storage" / "models"

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("STORAGE_ROOT", str(storage_root))
    monkeypatch.setenv("TEMP_DIR", str(temp_dir))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("APP_SECRET_KEY", "test-only-secret-key-not-for-prod")
    monkeypatch.setenv("ALLOW_MODEL_DOWNLOAD", "false")

    cfg = reload_settings()
    reset_engine(cfg.database_url)
    init_db()
    yield cfg
    reset_engine()
