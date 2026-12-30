from __future__ import annotations

import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    api_key: SecretStr = Field(default=SecretStr(""))
    base_url: str = Field(default="https://api.deepseek.com/v1")
    model: str = Field(default="deepseek-chat")
    reasoning_effort: Literal["", "none", "minimal", "low", "medium", "high", "xhigh", "max"] = ""

    workspace_root: str = Field(default="")
    db_path: str = Field(default=".forge_data/forge.db")
    mcp_config_path: str = Field(default=".forge/mcp.json")
    max_steps: int = Field(default=12, ge=1, le=50)
    tool_timeout_seconds: float = Field(default=20.0, gt=0, le=300.0)
    max_output_chars: int = Field(default=8000, ge=500, le=100000)
    context_token_budget: int = Field(default=32000, ge=1000, le=500000)
    compact_trigger_ratio: float = Field(default=0.75, gt=0.2, lt=0.98)
    offload_threshold_chars: int = Field(default=4000, ge=500, le=50000)
    keep_recent_units: int = Field(default=4, ge=1, le=20)
    sandbox_mode: Literal["auto", "native", "docker", "basic"] = "auto"
    sandbox_memory_mb: int = Field(default=512, ge=64, le=8192)
    sandbox_max_processes: int = Field(default=32, ge=4, le=512)
    sandbox_docker_image: str = Field(default="python:3.12-slim")
    sandbox_docker_network_none: bool = True
    log_level: str = Field(default="INFO")

    def resolved_workspace_root(self, override: str | Path | None = None) -> Path:
        raw = override or self.workspace_root or "."
        return Path(raw).expanduser().resolve()

    def resolved_db_path(self, workspace: Path | None = None) -> Path:
        candidate = Path(self.db_path).expanduser()
        if not candidate.is_absolute():
            base = workspace or self.resolved_workspace_root()
            candidate = (base / candidate).resolve()
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate

    def resolved_mcp_config_path(self, workspace: Path | None = None) -> Path:
        candidate = Path(self.mcp_config_path).expanduser()
        if not candidate.is_absolute():
            base = workspace or self.resolved_workspace_root()
            candidate = (base / candidate).resolve()
        return candidate


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stderr)],
        force=True,
    )
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
