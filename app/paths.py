"""Cross-platform path resolution and non-secret application settings.

Resolves read-only bundled assets via ``sys._MEIPASS`` when frozen with
PyInstaller and writable application data via ``platformdirs`` (overridable
through the ``ANALYTICSAGENT_DATA_DIR`` environment variable for tests and CI).

Security invariant: API keys, OAuth tokens, and passwords are NEVER stored in
``settings.json``. They belong strictly in the OS keyring (``app/security.py``).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Literal

import platformdirs
from pydantic import BaseModel, ConfigDict, Field, field_validator

APP_NAME = "AnalyticsAgent"
DATA_DIR_ENV_VAR = "ANALYTICSAGENT_DATA_DIR"

LLMProvider = Literal["gemini", "openai", "anthropic", "openai_compatible"]

DEFAULT_LLM_PROVIDER: LLMProvider = "gemini"
DEFAULT_LLM_MODEL = "gemini-2.5-flash"

# Guardrail against accidentally serializing credentials into settings.json.
_FORBIDDEN_SETTING_KEYS = frozenset(
    {
        "api_key",
        "llm_api_key",
        "secret",
        "token",
        "session_token",
        "access_token",
        "refresh_token",
        "password",
        "db_password",
    }
)


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def get_bundle_dir() -> Path:
    """Return the root directory containing read-only bundled assets."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS")).resolve()
    return Path(__file__).resolve().parent.parent


def get_ui_index_path() -> Path:
    """Return the absolute path to the bundled 3-pane ``index.html`` UI."""
    return get_bundle_dir() / "app" / "ui" / "index.html"


def get_data_dir(create: bool = True) -> Path:
    """Return the writable application data directory.

    Honors ``ANALYTICSAGENT_DATA_DIR`` when set (used by pytest and CI
    ``--self-test``), falling back to the OS user data directory via
    ``platformdirs``.
    """
    override = os.environ.get(DATA_DIR_ENV_VAR, "").strip()
    if override:
        data_dir = Path(override).expanduser().resolve()
    else:
        data_dir = Path(platformdirs.user_data_dir(APP_NAME, appauthor=False)).resolve()

    if create:
        data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_log_path() -> Path:
    """Return the path to the application log file."""
    return get_data_dir(create=True) / "app.log"


def get_settings_path() -> Path:
    """Return the path to the non-secret ``settings.json`` file."""
    return get_data_dir(create=True) / "settings.json"


def get_state_db_path() -> Path:
    """Return the path to the SQLite workflow/session state database."""
    return get_data_dir(create=True) / "state.db"


def get_staging_root(create: bool = True) -> Path:
    """Return the root directory for per-run isolated input/output staging."""
    staging = get_data_dir(create=create) / "staging"
    if create:
        staging.mkdir(parents=True, exist_ok=True)
    return staging


def get_recipes_dir(create: bool = True) -> Path:
    """Return the directory for saved deterministic recipes (Phase 2)."""
    recipes = get_data_dir(create=create) / "recipes"
    if create:
        recipes.mkdir(parents=True, exist_ok=True)
    return recipes


def get_default_allowlisted_dirs() -> list[str]:
    """Return the default allowlisted input directory list (OS Downloads)."""
    try:
        downloads = platformdirs.user_downloads_path()
    except Exception:
        downloads = Path.home() / "Downloads"
    return [str(Path(downloads).expanduser().resolve())]


def get_default_output_dir() -> str:
    """Return the default directory for exported workbooks and audit bundles."""
    try:
        docs = platformdirs.user_documents_path()
    except Exception:
        docs = Path.home() / "Documents"
    return str((Path(docs).expanduser() / "AnalyticsAgent_Outputs").resolve())


class AppSettings(BaseModel):
    """Non-secret user configuration persisted in ``<data_dir>/settings.json``."""

    model_config = ConfigDict(extra="ignore")

    llm_provider: LLMProvider = DEFAULT_LLM_PROVIDER
    llm_model: str = DEFAULT_LLM_MODEL
    llm_base_url: str | None = None
    allowlisted_folders: list[str] = Field(default_factory=get_default_allowlisted_dirs)
    output_dir: str = Field(default_factory=get_default_output_dir)
    sandbox_timeout_sec: int = Field(default=60, ge=5, le=600)
    sandbox_memory_mb: int = Field(default=2048, ge=256, le=16384)
    mask_sensitive_default: bool = False

    @field_validator("llm_model")
    @classmethod
    def _clean_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("llm_model must not be empty")
        return cleaned

    @field_validator("llm_base_url")
    @classmethod
    def _clean_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("allowlisted_folders")
    @classmethod
    def _normalize_allowlisted_folders(cls, folders: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in folders:
            text = str(raw).strip()
            if not text:
                continue
            resolved = str(Path(text).expanduser().resolve())
            if resolved not in seen:
                seen.add(resolved)
                normalized.append(resolved)
        return normalized

    @field_validator("output_dir")
    @classmethod
    def _normalize_output_dir(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            return get_default_output_dir()
        return str(Path(cleaned).expanduser().resolve())

    def allowlisted_paths(self) -> list[Path]:
        """Return allowlisted input directories as resolved ``Path`` objects."""
        return [Path(p) for p in self.allowlisted_folders]

    def output_path(self) -> Path:
        """Return the export output directory as a resolved ``Path``."""
        return Path(self.output_dir)


def _assert_no_secret_keys(payload: dict) -> None:
    """Raise ``ValueError`` if any secret-looking key appears in settings JSON."""
    for key in payload:
        if key.lower() in _FORBIDDEN_SETTING_KEYS:
            raise ValueError(
                f"Refusing to persist secret key '{key}' in settings.json; use keyring."
            )


def load_settings() -> AppSettings:
    """Load settings from ``<data_dir>/settings.json``, returning defaults if absent."""
    path = get_settings_path()
    if not path.exists():
        return AppSettings()

    raw_text = path.read_text(encoding="utf-8")
    if not raw_text.strip():
        return AppSettings()

    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return AppSettings.model_validate(data)


def save_settings(settings: AppSettings) -> Path:
    """Atomically write validated non-secret settings to ``<data_dir>/settings.json``."""
    path = get_settings_path()
    payload = settings.model_dump(mode="json")
    _assert_no_secret_keys(payload)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".settings_", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return path

