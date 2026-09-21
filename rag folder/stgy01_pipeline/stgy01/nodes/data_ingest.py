"""Fetch a live market snapshot and validate freshness."""

from __future__ import annotations

import traceback
from datetime import datetime

from .. import runtime
from ..constants import STALENESS_SECONDS
from . import is_market_open, now_ist, now_ist_iso


async def data_ingest(state: dict) -> dict:
    try:
        snapshot = runtime.get_provider().fetch()
        ts = datetime.fromisoformat(snapshot.ts)
        age = (now_ist() - ts).total_seconds()
        data_fresh = age < STALENESS_SECONDS
        data_error = None if data_fresh else (
            f"stale market data: snapshot age {age:.0f}s >= {STALENESS_SECONDS}s"
        )
        market_data = snapshot.to_dict()
    except Exception as exc:  # provider failure must halt the cycle
        traceback.print_exc()
        data_fresh = False
        data_error = f"market data fetch failed: {exc}"
        market_data = {}

    market_open = True if runtime.market_hours_ignored() else is_market_open()
    return {
        "cycle": state.get("cycle", 0) + 1,
        "timestamp": now_ist_iso(),
        "market_open": market_open,
        "market_data": market_data,
        "data_fresh": data_fresh,
        "data_error": data_error,
        "decision_path": ["data_ingest"],
        "decision": "data ingested" if data_fresh else f"data ingest FAILED: {data_error}",
    }
