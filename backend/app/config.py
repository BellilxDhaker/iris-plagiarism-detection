"""Application configuration loaded from environment variables.

All tunable research parameters live here so that experiments are reproducible
and secrets never need to appear in source code.
"""

from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_tuple(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = _env(name)
    if raw is None:
        return default
    try:
        parts = shlex.split(raw.replace(",", " "))
    except ValueError:
        parts = raw.replace(",", " ").split()
    return tuple(part for part in parts if part)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration."""

    data_dir: Path
    database_path: Path
    uploads_dir: Path
    datasets_dir: Path
    experiments_dir: Path

    max_upload_bytes: int
    max_text_chars: int

    embedding_backend: str
    embedding_model: str
    embedding_device: str
    embedding_batch_size: int

    chunk_target_chars: int
    chunk_overlap_chars: int
    chunk_min_chars: int
    chunk_max_chars: int

    candidate_threshold: float
    passage_threshold: float
    report_threshold: float
    top_k_candidates: int
    max_matches_per_source: int

    fixed_weights: tuple[float, float, float]

    web_provider: str
    web_max_results: int
    web_timeout_seconds: float
    web_cache_ttl_seconds: int
    web_user_agent: str

    cors_origins: tuple[str, ...]
    log_level: str
    allow_sync_experiments: bool

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.uploads_dir,
            self.datasets_dir,
            self.experiments_dir,
            self.database_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


def _build_settings() -> Settings:
    data_dir = Path(_env("IRIS_DATA_DIR", str(BACKEND_DIR / "data"))).resolve()
    database_path = Path(_env("IRIS_DB_PATH", str(data_dir / "iris.sqlite3"))).resolve()

    fixed = (
        _env_float("IRIS_FIXED_WEIGHT_LEXICAL", 0.30),
        _env_float("IRIS_FIXED_WEIGHT_SEMANTIC", 0.55),
        _env_float("IRIS_FIXED_WEIGHT_CHARACTER", 0.15),
    )

    return Settings(
        data_dir=data_dir,
        database_path=database_path,
        uploads_dir=Path(_env("IRIS_UPLOADS_DIR", str(data_dir / "uploads"))).resolve(),
        datasets_dir=Path(_env("IRIS_DATASETS_DIR", str(data_dir / "datasets"))).resolve(),
        experiments_dir=Path(
            _env("IRIS_EXPERIMENTS_DIR", str(data_dir / "experiments"))
        ).resolve(),
        max_upload_bytes=_env_int("IRIS_MAX_UPLOAD_BYTES", 25 * 1024 * 1024),
        max_text_chars=_env_int("IRIS_MAX_TEXT_CHARS", 1_000_000),
        embedding_backend=_env("IRIS_EMBEDDING_BACKEND", "auto").lower(),
        embedding_model=_env(
            "IRIS_EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
        embedding_device=_env("IRIS_EMBEDDING_DEVICE", "auto").lower(),
        embedding_batch_size=_env_int("IRIS_EMBEDDING_BATCH_SIZE", 32),
        chunk_target_chars=_env_int("IRIS_CHUNK_TARGET_CHARS", 900),
        chunk_overlap_chars=_env_int("IRIS_CHUNK_OVERLAP_CHARS", 150),
        chunk_min_chars=_env_int("IRIS_CHUNK_MIN_CHARS", 120),
        chunk_max_chars=_env_int("IRIS_CHUNK_MAX_CHARS", 1800),
        candidate_threshold=_env_float("IRIS_CANDIDATE_THRESHOLD", 0.15),
        passage_threshold=_env_float("IRIS_PASSAGE_THRESHOLD", 0.35),
        report_threshold=_env_float("IRIS_REPORT_THRESHOLD", 0.45),
        top_k_candidates=_env_int("IRIS_TOP_K_CANDIDATES", 25),
        max_matches_per_source=_env_int("IRIS_MAX_MATCHES_PER_SOURCE", 25),
        fixed_weights=fixed,
        web_provider=_env("IRIS_WEB_PROVIDER", "none").lower(),
        web_max_results=_env_int("IRIS_WEB_MAX_RESULTS", 8),
        web_timeout_seconds=_env_float("IRIS_WEB_TIMEOUT_SECONDS", 12.0),
        web_cache_ttl_seconds=_env_int("IRIS_WEB_CACHE_TTL_SECONDS", 86_400),
        web_user_agent=_env(
            "IRIS_WEB_USER_AGENT",
            "IrisResearchBot/0.2 (+https://example.invalid/iris; research use)",
        ),
        cors_origins=_env_tuple(
            "IRIS_CORS_ORIGINS",
            ("http://localhost:3000", "http://127.0.0.1:3000"),
        ),
        log_level=_env("IRIS_LOG_LEVEL", "INFO").upper(),
        allow_sync_experiments=_env_bool("IRIS_ALLOW_SYNC_EXPERIMENTS", False),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = _build_settings()
    settings.ensure_directories()
    return settings


def reset_settings_cache() -> None:
    """Clear cached settings (used by tests and CLI entry points)."""

    get_settings.cache_clear()
