"""Execution price helpers."""

from __future__ import annotations

import pandas as pd

from momentify_etf_strategy.config import StrategyConfig


def get_execution_price(
    symbol: str,
    decision_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    ohlcv: pd.DataFrame,
    mode: str,
    field: str = "open",
) -> float | None:
    """Return the execution price for ``symbol`` on ``execution_date``.

    Parameters
    ----------
    symbol:
        Ticker to execute.
    decision_date:
        Date the decision was made (for logging / context).
    execution_date:
        Date the order is actually filled.
    ohlcv:
        Long-format OHLCV DataFrame.
    mode:
        SAME_DAY_CLOSE, NEXT_TRADING_DAY_OPEN, or NEXT_TRADING_DAY_CLOSE.
    field:
        Default price field to use (open/close).
    """
    day_data = ohlcv[(ohlcv["date"] == execution_date) & (ohlcv["symbol"] == symbol)]
    if day_data.empty:
        return None
    row = day_data.iloc[0]
    if mode == "SAME_DAY_CLOSE":
        return float(row["close"])
    if mode == "NEXT_TRADING_DAY_OPEN":
        return float(row["open"])
    if mode == "NEXT_TRADING_DAY_CLOSE":
        return float(row["close"])
    # Fallback to requested field.
    return float(row.get(field, row["open"]))


def get_next_trading_day(
    date: pd.Timestamp,
    trading_dates: pd.DatetimeIndex,
) -> pd.Timestamp | None:
    """Return the first trading day strictly after ``date``."""
    future = trading_dates[trading_dates > date]
    return future[0] if len(future) > 0 else None
