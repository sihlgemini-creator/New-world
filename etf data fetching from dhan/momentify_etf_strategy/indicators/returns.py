"""Return-percent indicators used by the ranking engine."""

from __future__ import annotations

import pandas as pd


def calculate_return_percent(price_series: pd.Series, lookback: int) -> pd.Series:
    """Return simple percentage change over `lookback` periods.

    Result = current / lag(lookback) - 1.  Aligns with pandas default so the
    value at time t uses price[t] / price[t - lookback] - 1.
    """
    return price_series / price_series.shift(lookback) - 1.0
