"""
Performance metrics, rejection rules and composite scoring for the Pine-parity
SENSEX optimizer.

No strategy logic lives here — only the math used to rank parameter sets.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


def _empty_metrics(initial_capital: float, total_trades: int = 0) -> dict[str, Any]:
    """Zero-filled metrics when no trades or insufficient history exist."""
    return {
        "total_trades": int(total_trades),
        "winning_trades": 0,
        "losing_trades": 0,
        "win_rate": 0.0,
        "avg_win": 0.0,
        "avg_loss": 0.0,
        "avg_trade": 0.0,
        "expectancy": 0.0,
        "expectancy_pct": 0.0,
        "profit_factor": 0.0,
        "gross_profit": 0.0,
        "gross_loss": 0.0,
        "largest_win": 0.0,
        "largest_loss": 0.0,
        "net_profit": 0.0,
        "net_return_pct": 0.0,
        "max_drawdown": 0.0,
        "cagr": 0.0,
        "sharpe": 0.0,
        "sortino": 0.0,
        "calmar": 0.0,
        "recovery_factor": 0.0,
        "ulcer_index": 0.0,
        "avg_holding_bars": 0.0,
        "stability": 0.0,
        "passed_filters": False,
        "filters": {},
        "score": -999.0,
    }


def compute_pine_metrics(
    trades: pd.DataFrame,
    equity_curve: np.ndarray,
    timestamps: pd.Series,
    initial_capital: float,
    min_trades: int = 200,
) -> dict[str, Any]:
    """
    Compute every metric requested by the user plus the composite score.

    Parameters
    ----------
    trades : pd.DataFrame
        Closed trades. Expected columns: P&L, Bars in Trade.
    equity_curve : np.ndarray
        Mark-to-market equity at every bar.
    timestamps : pd.Series
        Datetime index aligned with ``equity_curve``.
    initial_capital : float
        Starting equity.
    min_trades : int
        Minimum number of closed trades required to pass the rejection filter.

    Returns
    -------
    dict
        Raw metrics, filter pass/fail, and composite score.
    """
    final_equity = float(equity_curve[-1]) if len(equity_curve) else initial_capital
    net_profit = final_equity - initial_capital
    net_return_pct = (net_profit / initial_capital) * 100.0

    total_trades = len(trades)
    if total_trades == 0:
        return _empty_metrics(initial_capital, total_trades)

    pnls = trades["P&L"].values.astype(np.float64)
    wins = pnls[pnls > 0.0]
    losses = pnls[pnls <= 0.0]

    winning_trades = int(len(wins))
    losing_trades = int(len(losses))
    win_rate = winning_trades / total_trades

    gross_profit = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(abs(np.sum(losses))) if len(losses) else 0.0
    if gross_loss > 1e-12:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0.0 else 0.0

    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0
    avg_trade = float(np.mean(pnls))
    expectancy = avg_trade
    expectancy_pct = (expectancy / initial_capital) * 100.0

    largest_win = float(np.max(pnls)) if len(pnls) else 0.0
    largest_loss = float(np.min(pnls)) if len(pnls) else 0.0

    bars_in_trade = trades["Bars in Trade"].values.astype(np.int32)
    avg_holding_bars = float(np.mean(bars_in_trade)) if len(bars_in_trade) else 0.0

    # Equity-curve derived metrics
    equity_series = pd.Series(equity_curve, index=pd.to_datetime(timestamps))
    daily_equity = equity_series.groupby(equity_series.index.date).last()
    daily_equity.index = pd.to_datetime(daily_equity.index)
    daily_equity = daily_equity[daily_equity > 0.0]
    daily_returns = daily_equity.pct_change().dropna()

    peak = np.maximum.accumulate(equity_curve)
    drawdown = (peak - equity_curve) / peak
    max_drawdown = float(np.max(drawdown)) if len(equity_curve) else 0.0

    start_dt = pd.to_datetime(timestamps.iloc[0])
    end_dt = pd.to_datetime(timestamps.iloc[-1])
    years = max((end_dt - start_dt).total_seconds() / (365.25 * 24 * 3600), 1e-6)
    cagr = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    if len(daily_returns) > 1 and daily_returns.std() > 1e-12:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    downside = daily_returns[daily_returns < 0.0]
    if len(downside) > 1 and downside.std() > 1e-12:
        sortino = (daily_returns.mean() / downside.std()) * np.sqrt(252)
    else:
        sortino = 0.0

    calmar = cagr / (max_drawdown * 100.0) if max_drawdown > 1e-6 else 0.0
    recovery_factor = net_return_pct / (max_drawdown * 100.0) if max_drawdown > 1e-6 else 0.0
    ulcer_index = float(np.sqrt(np.mean(drawdown ** 2))) if len(drawdown) else 0.0

    # Stability: inverse of Ulcer Index relative to the 10% drawdown ceiling
    stability = max(0.0, 1.0 - ulcer_index / 0.10)

    # ── Rejection filters ──────────────────────────────────────────────────
    filters = {
        "win_rate_ok": win_rate >= 0.55,
        "profit_factor_ok": profit_factor >= 1.30,
        "sharpe_ok": sharpe >= 1.30,
        "trades_ok": total_trades >= min_trades,
        "drawdown_ok": max_drawdown <= 0.20,
        "recovery_factor_ok": recovery_factor >= 2.0,
    }
    passed_filters = all(filters.values())
    n_failed = sum(1 for v in filters.values() if not v)

    # ── Composite score ────────────────────────────────────────────────────
    # Weights requested by the user:
    #   35% CAGR, 20% Sharpe, 15% Profit Factor, 10% Win Rate, 10% Expectancy,
    #   5% Drawdown, 5% Stability.
    n_cagr = min(max(cagr / 100.0, 0.0), 1.0)
    n_sharpe = min(max(sharpe / 3.0, 0.0), 1.0)
    n_pf = min(max((profit_factor - 1.0) / 2.0, 0.0), 1.0) if np.isfinite(profit_factor) else 1.0
    n_wr = min(max((win_rate - 0.5) / 0.5, 0.0), 1.0)
    n_exp = min(max(expectancy_pct / 2.0, 0.0), 1.0)
    n_dd = max(0.0, 1.0 - max_drawdown / 0.20)
    n_stability = min(max(stability, 0.0), 1.0)

    weighted_score = (
        0.35 * n_cagr
        + 0.20 * n_sharpe
        + 0.15 * n_pf
        + 0.10 * n_wr
        + 0.10 * n_exp
        + 0.05 * n_dd
        + 0.05 * n_stability
    )

    # Passing strategies get the positive weighted score; failures get a steep
    # negative penalty so the optimizer clearly separates them.
    if passed_filters:
        score = weighted_score
    else:
        score = -1.0 - 0.5 * n_failed

    return {
        "total_trades": int(total_trades),
        "winning_trades": int(winning_trades),
        "losing_trades": int(losing_trades),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "avg_trade": avg_trade,
        "expectancy": expectancy,
        "expectancy_pct": expectancy_pct,
        "profit_factor": profit_factor,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "largest_win": largest_win,
        "largest_loss": largest_loss,
        "net_profit": net_profit,
        "net_return_pct": net_return_pct,
        "max_drawdown": max_drawdown,
        "cagr": cagr,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": calmar,
        "recovery_factor": recovery_factor,
        "ulcer_index": ulcer_index,
        "avg_holding_bars": avg_holding_bars,
        "stability": stability,
        "passed_filters": passed_filters,
        "filters": filters,
        "score": score,
    }
