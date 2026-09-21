"""Drawdown series helpers."""

from __future__ import annotations

import pandas as pd

from momentify_etf_strategy.analytics.metrics import calculate_drawdown_series


def build_drawdown_curve(equity: pd.Series) -> pd.Series:
    """Return date-indexed drawdown percentages."""
    return calculate_drawdown_series(equity)
