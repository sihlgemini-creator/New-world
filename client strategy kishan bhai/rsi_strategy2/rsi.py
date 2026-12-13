"""Wilder RSI calculation (source = Close)."""
from __future__ import annotations

import pandas as pd


def wilder_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """Wilder's RSI on a Close series.

    Uses Wilder's smoothing (RMA / alpha = 1/length), matching TradingView's
    default RSI. Returns a float Series aligned with the input; the first
    `length` values are NaN (insufficient data).
    """
    if length < 1:
        raise ValueError("RSI length must be >= 1")
    close = close.astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder's smoothing == EMA with alpha = 1/length, min_periods = length
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    # avg_loss == 0 (no losses) -> RSI 100; both 0 -> RSI 50 (flat series)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return rsi
