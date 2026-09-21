"""Telegram alerting via the Bot API (stdlib only, no extra dependencies).

Sends are best-effort: any network/HTTP failure is logged as a warning and
never propagates — a broken notifier must never crash the monitoring loop.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

API_BASE = "https://api.telegram.org"


class TelegramNotifier:
    """Posts alert messages to a Telegram chat through a bot token."""

    def __init__(self, token: str = "", chat_id: str = "", timeout: float = 10.0) -> None:
        self.token = (token or "").strip()
        self.chat_id = (chat_id or "").strip()
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str) -> bool:
        if not self.configured:
            return False
        url = f"{API_BASE}/bot{self.token}/sendMessage"
        payload = urllib.parse.urlencode(
            {"chat_id": self.chat_id, "text": text}
        ).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=payload, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                ok = resp.status == 200
                if not ok:
                    logger.warning("telegram sendMessage returned HTTP %s", resp.status)
                return ok
        except Exception as exc:  # noqa: BLE001 - alerting must never crash the pipeline
            logger.warning("telegram send failed: %s", exc)
            return False


def get_me(token: str, timeout: float = 10.0) -> dict:
    """Return bot identity (id, first_name, username) for a token, or {} if invalid."""
    url = f"{API_BASE}/bot{token}/getMe"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload.get("result", {}) if payload.get("ok") else {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("telegram getMe failed: %s", exc)
        return {}


def fetch_updates(token: str, timeout: float = 10.0) -> list:
    """Return raw getUpdates results (messages users sent to the bot)."""
    url = f"{API_BASE}/bot{token}/getUpdates"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload.get("result", []) if payload.get("ok") else []
    except Exception as exc:  # noqa: BLE001
        logger.warning("telegram getUpdates failed: %s", exc)
        return []
