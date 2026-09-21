"""Best-effort alerting: console + Telegram (stdlib Bot API, no dependencies).

A failed Telegram send logs a warning and never breaks the trading loop.
"""

from __future__ import annotations

import json
import urllib.request


class Notifier:
    def __init__(self, bot_token: str = "", chat_id: str = "") -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def alert(self, message: str) -> None:
        print(f"[ALERT] {message}")
        if not self.enabled:
            return
        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = json.dumps({
                "chat_id": self.chat_id,
                "text": message,
                "disable_web_page_preview": True,
            }).encode()
            req = urllib.request.Request(url, data=payload,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read()
        except Exception as exc:  # best-effort by design
            print(f"[warn] telegram delivery failed: {exc}")
