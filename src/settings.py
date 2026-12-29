"""Environment-driven application settings using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppSettings(BaseSettings):
    """Runtime settings controllable via environment variables (`RANKER_*`)."""

    model_config = SettingsConfigDict(
        env_prefix="RANKER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = Field(default="development")
    log_level: str = Field(default="INFO")
    log_json: bool = Field(default=True)

    config_path: Path = Field(default=PROJECT_ROOT / "configs" / "default.yaml")
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")
    data_dir: Path = Field(default=PROJECT_ROOT / "data" / "processed")
    experiments_dir: Path = Field(default=PROJECT_ROOT / "experiments" / "runs")

    # API safety & resource controls
    api_max_batch_size: int = Field(default=200, ge=1, le=5000)
    api_max_text_length: int = Field(default=10_000, ge=10, le=50_000)
    api_max_request_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    api_fail_fast_on_startup: bool = Field(default=False)
    api_verify_checksums: bool = Field(default=True)
    api_cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])
    api_url: str = Field(default="http://127.0.0.1:8000")

    # Serving defaults
    default_reference_date: str = Field(default="2023-10-01")
    require_single_product: bool = Field(default=True)
    enable_explanations_by_default: bool = Field(default=False)


def load_yaml_config(path: Path | None = None) -> dict[str, Any]:
    """Load YAML configuration file with validation."""
    cfg_path = path or get_settings().config_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Configuration must be a mapping, got {type(data).__name__}")
    return data


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings instance."""
    return AppSettings()
