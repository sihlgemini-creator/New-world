"""Deterministic SIMULATED demo price feed (PAPER mode only).

Generates a gentle mean-reverting oscillation around each stock's
reference_price (amplitude of a few sell-gaps) so price ladders actually
trigger and complete sell/buyback cycles while the user watches.

Every tick is timestamped and labeled ``simulated=True``. This feed must
NEVER drive real-trading decisions: core.engine.TradingEngine suppresses it
whenever a real market-data feed is healthy (real feed wins).

Pass a fixed ``seed`` for fully deterministic output (used by tests).
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, Optional

from .models import StockConfig


@dataclass
class Tick:
    symbol: str
    price: float
    ts: float                # epoch seconds
    simulated: bool = True   # always True: this feed fabricates demo prices

    def to_dict(self) -> dict:
        return {"symbol": self.symbol, "price": self.price, "ts": self.ts,
                "simulated": self.simulated}


class DemoFeed:
    """Per-stock oscillating random walk around reference_price.

    A slow wide wave (amplitude ~0.6 * sell_gap * levels) walks price up and
    down through the ladder levels; a fast narrow wave (amplitude
    ``amplitude_gaps`` * sell_gap) completes sell/buyback cycles around it;
    small uniform noise keeps ticks distinct.
    """

    def __init__(self, seed: Optional[int] = None, period_ticks: int = 12,
                 amplitude_gaps: float = 1.6, noise_gaps: float = 0.15):
        self._rng = random.Random(seed)
        self.period_ticks = max(4, period_ticks)
        self.amplitude_gaps = amplitude_gaps
        self.noise_gaps = noise_gaps
        self._t: Dict[str, int] = {}
        self._phase: Dict[str, float] = {}

    def tick(self, cfg: StockConfig) -> Tick:
        sym = cfg.symbol
        if sym not in self._phase:
            self._phase[sym] = self._rng.uniform(0.0, 2.0 * math.pi)
        t = self._t.get(sym, 0) + 1
        self._t[sym] = t

        ref = cfg.reference_price or 100.0
        gap = cfg.sell_gap or 1.0
        levels = max(cfg.level_count(), 1)
        slow_amp = 0.6 * gap * levels
        fast_amp = self.amplitude_gaps * gap
        w_slow = 2.0 * math.pi / (self.period_ticks * levels)
        w_fast = 2.0 * math.pi / self.period_ticks
        price = (ref
                 + slow_amp * math.sin(w_slow * t)
                 + fast_amp * math.sin(w_fast * t + self._phase[sym])
                 + self._rng.uniform(-1.0, 1.0) * self.noise_gaps * gap)
        price = max(round(price, 2), 0.05)
        return Tick(symbol=sym, price=price, ts=time.time(), simulated=True)
