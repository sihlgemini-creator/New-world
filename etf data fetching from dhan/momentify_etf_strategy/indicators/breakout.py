"""52-week high / low breakout indicators."""

from __future__ import annotations

import pandas as pd


def calculate_52_week_high(series: pd.Series) -> pd.Series:
    """Rolling 252-trading-day high."""
    return series.rolling(window=252, min_periods=252).max()


def calculate_52_week_low(series: pd.Series) -> pd.Series:
    """Rolling 252-trading-day low."""
    return series.rolling(window=252, min_periods=252).min()
