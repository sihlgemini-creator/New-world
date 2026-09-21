"""Runtime configuration, loaded from environment variables.

Values from a local .env file (if present) are loaded first; real environment
variables always win over the file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


@dataclass
class Settings:
    """Application settings. Every value can be overridden via environment variables."""

    database_url: str = field(
        default_factory=lambda: _env(
            "DATABASE_URL",
            "postgresql://postgres:postgres@localhost:5432/stgy01",
        )
    )
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", ""))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-4o-mini"))
    market_provider: str = field(default_factory=lambda: _env("MARKET_PROVIDER", "mock"))
    mock_scenario: str = field(default_factory=lambda: _env("MOCK_SCENARIO", "pass"))
    poll_seconds: int = field(default_factory=lambda: int(_env("POLL_SECONDS", "30")))
    auto_approve: bool = field(default_factory=lambda: _env("AUTO_APPROVE", "0") == "1")
    chroma_dir: str = field(default_factory=lambda: _env("CHROMA_DIR", "./chroma_db"))
    no_new_entries_after: str = field(default_factory=lambda: _env("NO_NEW_ENTRIES_AFTER", "15:00"))
    max_consecutive_losses: int = field(default_factory=lambda: int(_env("MAX_CONSECUTIVE_LOSSES", "3")))
    telegram_bot_token: str = field(default_factory=lambda: _env("TELEGRAM_BOT_TOKEN", ""))
    telegram_chat_id: str = field(default_factory=lambda: _env("TELEGRAM_CHAT_ID", ""))
    base_capital: float = field(default_factory=lambda: float(_env("BASE_CAPITAL", "400000")))
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"


def get_settings() -> Settings:
    return Settings()
