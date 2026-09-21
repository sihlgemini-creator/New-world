"""Paper provider: a deterministic simulated live NIFTY feed + paper fills.

Two modes:
  real-time — only candles whose close has actually passed are visible; the
              runner sleeps to candle boundaries (used during live market hours).
  fast      — the whole synthetic session is visible immediately (tests, demos).

Candles come from a seeded random walk per scenario so runs are reproducible.
Option premiums/deltas are closed-form approximations — good enough to exercise
the 0.35d/0.15d trigger arming and the 85-premium strike selection, but they
are NOT a market model.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timedelta

from ..ist import IST, MARKET_OPEN_HM, at_hm

SESSION_MINUTES = 375  # 09:15-15:30
BAR2M = 188            # completed 2M bars in a session


class PaperProvider:
    def __init__(self, scenario: str = "trending", seed: int = 42,
                 start_spot: float = 24500.0, fast: bool = False) -> None:
        import random

        self._rng = random.Random(seed)
        self.fast = fast
        self._start_spot = start_spot
        self._bars_2m = self._gen_session(scenario)

    # ------------------------------------------------------------- generation

    def _gen_session(self, scenario: str) -> list[dict]:
        rng = self._rng
        spot = self._start_spot
        drift, vol, revert = {
            "trending": (0.00045, 0.0007, 0.0),
            "ranging": (0.0, 0.0007, 0.02),
            "choppy": (0.0, 0.0012, 0.05),
        }.get(scenario, (0.0002, 0.0008, 0.0))

        bars = []
        t = at_hm(datetime.now(IST), MARKET_OPEN_HM)  # anchored to today so
        prev_close = spot                            # wall-clock mode lines up
        for i in range(BAR2M):
            shock = rng.gauss(drift, vol)
            if revert:
                shock += revert * (math.log(self._start_spot / prev_close)) * 0.01
            o = prev_close
            c = prev_close * math.exp(shock)
            h = max(o, c) * (1 + abs(rng.gauss(0, vol / 2)))
            l = min(o, c) * (1 - abs(rng.gauss(0, vol / 2)))
            bars.append({
                "ts": t + timedelta(minutes=2 * (i + 1)),
                "open": round(o, 2), "high": round(h, 2),
                "low": round(l, 2), "close": round(c, 2),
            })
            prev_close = c
        return bars

    # --------------------------------------------------------------- protocol

    def now(self) -> datetime:
        return self._bars_2m[-1]["ts"] if self.fast else datetime.now(IST)

    def _visible(self, now: datetime) -> list[dict]:
        # Always honour `now`: in fast replay mode the runner feeds the
        # replayed candle-close clock, so this yields exactly the bars that
        # would be visible live at that instant.
        return [b for b in self._bars_2m if b["ts"] <= now]

    def candles_2m(self, now: datetime) -> list[dict]:
        return self._visible(now)

    @staticmethod
    def _resample(bars: list[dict], group: int) -> list[dict]:
        out = []
        for i in range(0, len(bars) - group + 1, group):
            chunk = bars[i:i + group]
            out.append({
                "ts": chunk[-1]["ts"],
                "open": chunk[0]["open"],
                "high": max(b["high"] for b in chunk),
                "low": min(b["low"] for b in chunk),
                "close": chunk[-1]["close"],
            })
        return out

    def candles_10m(self, now: datetime) -> list[dict]:
        return self._resample(self._visible(now), 5)

    def candles_15m(self, now: datetime) -> list[dict]:
        return self._resample(self._visible(now), 7)  # 15M ~= 7x2M; exactness unneeded for the proxy

    def spot(self, now: datetime) -> float:
        bars = self._visible(now)
        return bars[-1]["close"] if bars else self._start_spot

    # -------------------------------------------------------- option snapshot

    def _premium_delta(self, strike: float, right: str, spot: float) -> tuple[float, float]:
        """Black-Scholes-flavoured proxy: logistic delta + decaying time value."""
        width = 0.004 * spot
        if right == "PE":
            # delta magnitude -> 1 deep ITM (strike above spot), -> 0 OTM
            d = 1.0 / (1.0 + math.exp(-(strike - spot) / width))
        else:
            # delta magnitude -> 1 deep ITM (strike below spot), -> 0 OTM
            d = 1.0 / (1.0 + math.exp((strike - spot) / width))
        intrinsic = max(0.0, (spot - strike) if right == "CE" else (strike - spot))
        # Steep weekly-expiry skew: ~85 premium near 0.35 delta, ~48 at a
        # 200-point offset (gives the doc's 37-45 spread band).
        time_value = 0.0042 * spot * math.exp(-abs(math.log(strike / spot)) * 70.0)
        return round(intrinsic + time_value, 2), round(d, 3)

    def option_chain(self, spot: float, now: datetime) -> list[dict]:
        atm = round(spot / 50) * 50
        chain = []
        for k in range(-10, 11):
            strike = atm + 50 * k
            for right in ("PE", "CE"):
                premium, delta = self._premium_delta(strike, right, spot)
                chain.append({"strike": strike, "right": right,
                              "premium": premium, "delta": delta})
        return chain

    def execute(self, legs: list[dict], qty: int, tag: str, now: datetime) -> dict:
        return {
            "order_id": f"PPR-{uuid.uuid4().hex[:8].upper()}",
            "status": "FILLED",
            "legs": legs,
            "qty": qty,
            "tag": tag,
            "filled_at": now.isoformat(),
        }
