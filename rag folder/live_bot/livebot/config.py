"""Bot settings, loaded from the environment (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines); no external dependency."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    capital: float = float(os.getenv("BOT_CAPITAL", "400000"))
    scenario: str = os.getenv("MOCK_SCENARIO", "trending")  # trending/ranging/choppy
    fast: bool = _flag("FAST", False)  # no real-time sleeping (tests/demos)
    poll_seconds: float = float(os.getenv("POLL_SECONDS", "5"))
    telegram_bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "")
    fyers_client_id: str = os.getenv("FYERS_CLIENT_ID", "")
    fyers_access_token: str = os.getenv("FYERS_ACCESS_TOKEN", "")
    log_dir: str = os.getenv("LOG_DIR", "logs")
