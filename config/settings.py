"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _get_config_value(key: str, default: str | None = None) -> str | None:
    """Read configuration from environment variables, falling back to Streamlit Cloud secrets."""
    val = os.getenv(key)
    if val is not None and val.strip():
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            sec_val = str(st.secrets[key])
            if sec_val.strip():
                return sec_val
    except Exception:
        pass
    return default


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def _as_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value.strip())
    except ValueError:
        return default


def _resolve_path(raw: str | None, default_rel: str) -> Path:
    path = Path(raw) if raw else Path(default_rel)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def _default_database_url() -> str:
    env_url = (_get_config_value("DATABASE_URL") or "").strip()
    if env_url:
        if env_url.startswith("postgres://"):
            env_url = "postgresql+psycopg2://" + env_url[len("postgres://"):]
        elif env_url.startswith("postgresql://"):
            env_url = "postgresql+psycopg2://" + env_url[len("postgresql://"):]
        return env_url
    # Safe local development fallback path when DATABASE_URL is not configured.
    # Docker Compose and production environments set DATABASE_URL to PostgreSQL.
    local_db = (PROJECT_ROOT / "storage" / "identityshield_local.db").as_posix()
    return f"sqlite:///{local_db}"


@dataclass
class Settings:
    """Central runtime configuration for IdentityShield."""

    app_name: str = field(default_factory=lambda: _get_config_value("APP_NAME", "IdentityShield") or "IdentityShield")
    app_env: str = field(default_factory=lambda: _get_config_value("APP_ENV", "development") or "development")
    secret_key: str = field(
        default_factory=lambda: _get_config_value("APP_SECRET_KEY") or secrets.token_urlsafe(32)
    )
    database_url: str = field(default_factory=_default_database_url)

    storage_root: Path = field(
        default_factory=lambda: _resolve_path(_get_config_value("STORAGE_ROOT"), "storage/private")
    )
    temp_dir: Path = field(
        default_factory=lambda: _resolve_path(_get_config_value("TEMP_DIR"), "storage/tmp")
    )
    models_dir: Path = field(
        default_factory=lambda: _resolve_path(_get_config_value("MODELS_DIR"), "storage/models")
    )

    max_upload_mb: int = field(default_factory=lambda: _as_int(_get_config_value("MAX_UPLOAD_MB"), 10))
    max_pdf_pages: int = field(default_factory=lambda: _as_int(_get_config_value("MAX_PDF_PAGES"), 10))
    document_retention_days: int = field(
        default_factory=lambda: _as_int(_get_config_value("DOCUMENT_RETENTION_DAYS"), 30)
    )
    rate_limit_uploads_per_min: int = field(
        default_factory=lambda: _as_int(_get_config_value("RATE_LIMIT_UPLOADS_PER_MIN"), 12)
    )

    min_image_width: int = 320
    min_image_height: int = 200
    max_image_pixels: int = 40_000_000
    blur_variance_threshold: float = 45.0
    low_ocr_confidence_threshold: float = 0.65

    ocr_language: str = field(default_factory=lambda: _get_config_value("OCR_LANGUAGE", "en") or "en")
    face_similarity_threshold: float = field(
        default_factory=lambda: _as_float(_get_config_value("FACE_SIMILARITY_THRESHOLD"), 0.363)
    )
    allow_model_download: bool = field(
        default_factory=lambda: _as_bool(_get_config_value("ALLOW_MODEL_DOWNLOAD"), True)
    )
    official_verification_provider: str = field(
        default_factory=lambda: _get_config_value("OFFICIAL_VERIFICATION_PROVIDER", "none") or "none"
    )

    allowed_extensions: tuple[str, ...] = ("jpg", "jpeg", "png", "pdf")
    allowed_mime_types: Dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "jpg": ("image/jpeg",),
            "jpeg": ("image/jpeg",),
            "png": ("image/png",),
            "pdf": ("application/pdf",),
        }
    )

    def ensure_directories(self) -> None:
        """Create required private storage and temporary directories."""
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_directories()
    return _settings


def reload_settings() -> Settings:
    """Reload settings from environment."""
    global _settings
    _settings = Settings()
    _settings.ensure_directories()
    return _settings
