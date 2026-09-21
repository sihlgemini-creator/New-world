"""Retracement / drawdown-from-high filter helper."""

from __future__ import annotations

import pandas as pd


def calculate_retracement(
    current_price: pd.Series | float,
    reference_high: pd.Series | float,
    pct: float,
) -> pd.Series | bool:
    """Return True when current price is <= high * (1 - pct).

    The default config uses ``from_52w_high`` so the filter passes when the
    ETF has retraced no more than ``pct`` from the reference high.
    """
    return current_price <= reference_high * (1.0 - pct)
