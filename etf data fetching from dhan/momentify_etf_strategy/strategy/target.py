"""Target / take-profit evaluation."""

from __future__ import annotations

import pandas as pd

from momentify_etf_strategy.config import StrategyConfig


def evaluate_daily_high_target(
    symbol: str,
    entry_price: float,
    high: float,
    config: StrategyConfig,
) -> tuple[bool, float | None]:
    """Return (triggered, exit_price) for a daily-high target execution.

    The target fires when ``high >= entry_price * (1 + TARGET_PERCENT)``.
    The exit price is the target price itself.
    """
    if not config.TARGET_ENABLED:
        return False, None
    target_price = entry_price * (1.0 + config.TARGET_PERCENT)
    if pd.notna(high) and high >= target_price:
        return True, target_price
    return False, None
