"""Market snapshot model and provider protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol


@dataclass
class MarketSnapshot:
    ts: str  # ISO with IST offset
    spot: float
    signal_30m: Optional[str]  # "BUY" / "SELL" / None
    candles_10m: list  # [{close_time, supertrend: GREEN/RED}], last entry = current candle
    option_chain: list  # [{strike, right: PE/CE, premium, delta}]
    spread_value: float
    hawkeye_intensity: float
    normal_intensity: float
    intensity_score: int
    trade_class: str  # "STANDARD" / "BULL_BEAR"

    def to_dict(self) -> dict:
        return {
            "ts": self.ts,
            "spot": self.spot,
            "signal_30m": self.signal_30m,
            "candles_10m": [dict(c) for c in self.candles_10m],
            "option_chain": [dict(o) for o in self.option_chain],
            "spread_value": self.spread_value,
            "hawkeye_intensity": self.hawkeye_intensity,
            "normal_intensity": self.normal_intensity,
            "intensity_score": self.intensity_score,
            "trade_class": self.trade_class,
        }


class MarketDataProvider(Protocol):
    def fetch(self) -> MarketSnapshot: ...
