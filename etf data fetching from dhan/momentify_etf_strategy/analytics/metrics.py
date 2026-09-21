"""Performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _annual_factor(daily_returns: pd.Series) -> float:
    """Convention: 252 trading days per year."""
    return 252.0


def calculate_cagr(equity: pd.Series) -> float:
    """Compound annual growth rate from start to end equity."""
    if equity.empty or equity.iloc[0] <= 0:
        return np.nan
    start = equity.iloc[0]
    end = equity.iloc[-1]
    years = len(equity) / 252.0
    if years <= 0:
        return np.nan
    return (end / start) ** (1.0 / years) - 1.0


def calculate_total_return(equity: pd.Series) -> float:
    """Total return over the full backtest."""
    if equity.empty or equity.iloc[0] <= 0:
        return np.nan
    return equity.iloc[-1] / equity.iloc[0] - 1.0


def calculate_max_drawdown(equity: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (negative number)."""
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    return drawdown.min()


def calculate_drawdown_series(equity: pd.Series) -> pd.Series:
    """Daily drawdown series."""
    peak = equity.cummax()
    return (equity - peak) / peak


def calculate_win_rate(trades: pd.DataFrame) -> float:
    """Win rate using per-round-trip pnl_pct recorded on SELL trades."""
    if trades.empty or "pnl_pct" not in trades.columns:
        return np.nan
    sells = trades[trades["side"] == "SELL"]["pnl_pct"].dropna()
    if sells.empty:
        return np.nan
    wins = (sells > 0).sum()
    return wins / len(sells)


def calculate_sharpe(daily_returns: pd.Series, risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio."""
    if daily_returns.empty or daily_returns.std() == 0:
        return np.nan
    excess = daily_returns - risk_free / 252.0
    return (excess.mean() / excess.std()) * np.sqrt(252.0)


def calculate_sortino(daily_returns: pd.Series, risk_free: float = 0.0) -> float:
    """Annualised Sortino ratio."""
    if daily_returns.empty:
        return np.nan
    excess = daily_returns - risk_free / 252.0
    downside = daily_returns[daily_returns < 0]
    if downside.empty or downside.std() == 0:
        return np.nan
    return (excess.mean() * 252.0) / (downside.std() * np.sqrt(252.0))


def calculate_calmar(cagr: float, max_drawdown: float) -> float:
    """Calmar = CAGR / |max drawdown|."""
    if max_drawdown >= 0 or np.isnan(max_drawdown):
        return np.nan
    return cagr / abs(max_drawdown)


def calculate_mar(cagr: float, max_drawdown: float) -> float:
    """MAR = CAGR / |max drawdown|."""
    return calculate_calmar(cagr, max_drawdown)


def calculate_nifty_cagr(nifty_close: pd.Series) -> float:
    """CAGR of the NIFTY buy-and-hold benchmark."""
    return calculate_cagr(nifty_close)
