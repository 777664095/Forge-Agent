from __future__ import annotations

import logging
import sys
from functools import lru_cache
from pathlib import Path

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

    workspace_root: str = Field(default="")
    db_path: str = Field(default=".forge_data/forge.db")
    max_steps: int = Field(default=12, ge=1, le=50)
    tool_timeout_seconds: float = Field(default=20.0, gt=0, le=300.0)
    max_output_chars: int = Field(default=8000, ge=500, le=100000)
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
