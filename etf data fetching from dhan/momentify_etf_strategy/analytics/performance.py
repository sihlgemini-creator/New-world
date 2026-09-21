"""Equity curve and periodic return aggregations."""

from __future__ import annotations

import pandas as pd


def build_equity_curve(ledger: pd.DataFrame) -> pd.Series:
    """Return a date-indexed equity series from the ledger."""
    if ledger.empty:
        return pd.Series(dtype=float)
    return ledger.set_index("date")["equity"].sort_index()


def calculate_daily_returns(equity: pd.Series) -> pd.Series:
    """Daily returns from equity."""
    return equity.pct_change().dropna()


def calculate_monthly_returns(daily_returns: pd.Series) -> pd.Series:
    """Aggregate daily returns to calendar-month returns."""
    return (1 + daily_returns).resample("ME").prod() - 1


def calculate_annual_returns(daily_returns: pd.Series) -> pd.Series:
    """Aggregate daily returns to calendar-year returns."""
    return (1 + daily_returns).resample("YE").prod() - 1
