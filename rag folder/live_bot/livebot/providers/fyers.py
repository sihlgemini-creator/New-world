"""Fyers live adapter — skeleton.

Fill this in before wiring real money. Steps:
  1. Create an app at https://myapi.fyers.in (API v3) and note client_id/secret.
  2. Complete the auth-code flow daily to obtain a fresh access_token.
  3. Implement candles_2m/10m/15m via GET /data/history, option_chain via
     GET /data/option-chain, and execute via POST /orders (placement +
     status polling).

Until every method below is implemented, run with the paper provider
(--mode paper, the default): the bot's strategy layer is identical either way.
"""

from __future__ import annotations

from datetime import datetime


class FyersAuthError(RuntimeError):
    pass


class FyersProvider:
    def __init__(self, client_id: str, access_token: str) -> None:
        if not client_id or not access_token:
            raise FyersAuthError(
                "FYERS_CLIENT_ID / FYERS_ACCESS_TOKEN missing — "
                "paper mode is the default; see providers/fyers.py"
            )
        self.client_id = client_id
        self.access_token = access_token

    def now(self) -> datetime:  # pragma: no cover - needs live session
        from ..ist import now_ist

        return now_ist()

    def candles_2m(self, now: datetime):  # pragma: no cover
        raise NotImplementedError("implement GET /data/history (resolution 2)")

    def candles_10m(self, now: datetime):  # pragma: no cover
        raise NotImplementedError("implement GET /data/history (resolution 10)")

    def candles_15m(self, now: datetime):  # pragma: no cover
        raise NotImplementedError("implement GET /data/history (resolution 15)")

    def spot(self, now: datetime):  # pragma: no cover
        raise NotImplementedError("implement GET /data/quotes (NIFTY 50 index)")

    def option_chain(self, spot: float, now: datetime):  # pragma: no cover
        raise NotImplementedError("implement GET /data/option-chain")

    def execute(self, legs, qty, tag, now):  # pragma: no cover
        raise NotImplementedError("implement POST /orders + status polling")
