"""Deterministic mock NIFTY 50 market data provider for demos and tests."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

from ..constants import IST
from .provider import MarketSnapshot


def _now_ist_iso(offset_seconds: int = 0) -> str:
    return (datetime.now(IST) - timedelta(seconds=offset_seconds)).isoformat()


def _build_chain(seed: int = 42) -> list:
    """Plausible NIFTY option chain, strikes 23800-25200 step 50.

    Premiums/deltas are synthetic but internally consistent enough for the
    S3/S4 leg-decider logic (PE premiums fall, CE premiums rise with strike).
    """
    rng = random.Random(seed)
    chain = []
    for strike in range(23800, 25201, 50):
        dist = 24500 - strike  # >0: OTM put territory
        put_premium = max(2.0, 85.0 - abs(dist - 200) * 0.18 + rng.uniform(-1.5, 1.5))
        put_delta = max(0.05, min(0.49, 0.50 - dist / 4000 + rng.uniform(-0.02, 0.02)))
        call_premium = max(2.0, 85.0 - abs(dist + 200) * 0.18 + rng.uniform(-1.5, 1.5))
        call_delta = min(-0.05, max(-0.49, -0.50 - dist / 4000 + rng.uniform(-0.02, 0.02)))
        chain.append({"strike": strike, "right": "PE", "premium": round(put_premium, 2), "delta": round(put_delta, 3)})
        chain.append({"strike": strike, "right": "CE", "premium": round(call_premium, 2), "delta": round(call_delta, 3)})
    # Guarantee the exact fixtures the "pass" scenario needs.
    _override(chain, 24300, "PE", premium=82.0, delta=0.50)
    _override(chain, 24100, "PE", premium=45.0, delta=0.25)
    _override(chain, 24700, "CE", premium=82.0, delta=-0.50)
    _override(chain, 24900, "CE", premium=45.0, delta=-0.25)
    return chain


def _override(chain, strike, right, premium, delta):
    for row in chain:
        if row["strike"] == strike and row["right"] == right:
            row["premium"] = premium
            row["delta"] = delta
            return
    chain.append({"strike": strike, "right": right, "premium": premium, "delta": delta})


class MockNiftyProvider:
    """Scenario-driven mock market data provider.

    Scenarios: "pass" (full-pass path), "fail_hawkeye", "random", "stale".
    """

    def __init__(self, scenario: str = "pass", seed: int = 42):
        self.scenario = scenario
        self.rng = random.Random(seed)
        self._fetch_count = 0
        self._chain = _build_chain(seed)
        self._signal_active = True
        self._spread_value = 48.0

    def fetch(self) -> MarketSnapshot:
        self._fetch_count += 1

        if self.scenario == "stale":
            return MarketSnapshot(
                ts=_now_ist_iso(offset_seconds=60),
                spot=24500.0,
                signal_30m="BUY",
                candles_10m=[{"close_time": "10:00", "supertrend": "GREEN"}],
                option_chain=self._chain,
                spread_value=48.0,
                hawkeye_intensity=4.5,
                normal_intensity=0.35,
                intensity_score=5,
                trade_class="STANDARD",
            )

        if self.scenario == "random":
            walk = self.rng.uniform(-40, 40)
            signal = "BUY" if self.rng.random() < 0.15 else None
            color = self.rng.choice(["GREEN", "RED"])
            return MarketSnapshot(
                ts=_now_ist_iso(),
                spot=round(24500 + walk, 2),
                signal_30m=signal,
                candles_10m=[{"close_time": "now", "supertrend": color}],
                option_chain=self._chain,
                spread_value=round(48.0 + walk / 4, 2),
                hawkeye_intensity=round(self.rng.uniform(1.0, 10.0), 2),
                normal_intensity=round(self.rng.uniform(0.0, 0.5), 2),
                intensity_score=self.rng.randint(0, 7),
                trade_class=self.rng.choice(["STANDARD", "BULL_BEAR"]),
            )

        # "pass" and "fail_hawkeye" share the full-pass path (compression included);
        # fail_hawkeye only differs in the Hawkeye intensity.
        spread = 48.0 - 5.0 * (self._fetch_count - 1)  # 48 -> 43 -> 38 -> ...

        return MarketSnapshot(
            ts=_now_ist_iso(),
            spot=24500.0,
            signal_30m="BUY" if self._signal_active else None,
            candles_10m=[
                {"close_time": "t-2", "supertrend": "GREEN"},
                {"close_time": "t-1", "supertrend": "GREEN"},
                {"close_time": "current", "supertrend": "GREEN"},
            ],
            option_chain=self._chain,
            spread_value=round(spread, 2),
            hawkeye_intensity=2.0 if self.scenario == "fail_hawkeye" else 4.5,
            normal_intensity=0.35,
            intensity_score=5,
            trade_class="STANDARD",
        )
