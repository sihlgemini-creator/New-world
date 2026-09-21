"""EMA and SMA helpers."""

from __future__ import annotations

import pandas as pd


def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average using pandas ``ewm`` with span=period."""
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def calculate_sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(window=period, min_periods=period).mean()
