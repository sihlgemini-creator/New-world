"""
Performance-metrics calculator for the Virat Bharat optimizer.

All metrics are computed from the closed-trade list and the mark-to-market
equity curve. No strategy logic lives here.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


def compute_metrics(
    trades: pd.DataFrame,
    equity_curve: np.ndarray,
    timestamps: pd.Series,
    initial_capital: float,
    min_trades: int = 150,
) -> dict[str, Any]:
    """
    Compute every requested performance metric.

    Parameters
    ----------
    trades : pd.DataFrame
        Closed trades produced by `vb_strategy.run_backtest`.
    equity_curve : np.ndarray
        Mark-to-market equity at every bar.
    timestamps : pd.Series
        Datetime index aligned with `equity_curve`.
    initial_capital : float
        Starting equity.

    Returns
    -------
    dict
        Raw metric values plus filter pass/fail and composite score.
    """
    final_equity = float(equity_curve[-1]) if len(equity_curve) else initial_capital
    net_profit = final_equity - initial_capital
    net_return_pct = (net_profit / initial_capital) * 100.0

    total_trades = len(trades)
    if total_trades == 0:
        return _empty_metrics(initial_capital)

    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] <= 0]

    winning_trades = len(wins)
    losing_trades = len(losses)
    win_rate = winning_trades / total_trades

    gross_profit = float(wins["pnl"].sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses["pnl"].sum())) if len(losses) else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 1e-12 else float("inf")

    avg_win = float(wins["pnl"].mean()) if len(wins) else 0.0
    avg_loss = float(losses["pnl"].mean()) if len(losses) else 0.0
    avg_trade = float(trades["pnl"].mean())
    expectancy = avg_trade
    expectancy_pct = (expectancy / initial_capital) * 100.0

    largest_winning_trade = float(wins["pnl"].max()) if len(wins) else 0.0
    largest_losing_trade = float(losses["pnl"].min()) if len(losses) else 0.0

    avg_holding_bars = float(trades["holding_bars"].mean())

    # ── Equity-curve derived metrics ──────────────────────────────────────
    equity_series = pd.Series(equity_curve, index=pd.to_datetime(timestamps))

    # Daily returns (last equity of each calendar day)
    daily_equity = equity_series.groupby(equity_series.index.date).last()
    daily_equity.index = pd.to_datetime(daily_equity.index)
    daily_equity = daily_equity[daily_equity > 0]
    daily_returns = daily_equity.pct_change().dropna()

    # Peak / drawdown
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (peak - equity_curve) / peak
    max_drawdown = float(np.max(drawdown))

    # CAGR
    start_dt = pd.to_datetime(timestamps.iloc[0])
    end_dt = pd.to_datetime(timestamps.iloc[-1])
    years = max((end_dt - start_dt).total_seconds() / (365.25 * 24 * 3600), 1e-6)
    cagr = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    # Sharpe (annualised, risk-free = 0)
    if len(daily_returns) > 1 and daily_returns.std() > 1e-12:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Sortino (downside deviation)
    downside = daily_returns[daily_returns < 0]
    if len(downside) > 1 and downside.std() > 1e-12:
        sortino = (daily_returns.mean() / downside.std()) * np.sqrt(252)
    else:
        sortino = 0.0

    # Calmar
    calmar = cagr / (max_drawdown * 100.0) if max_drawdown > 1e-6 else 0.0

    # Ulcer Index
    ulcer_index = float(np.sqrt(np.mean(drawdown ** 2)))

    # Recovery Factor
    recovery_factor = net_return_pct / (max_drawdown * 100.0) if max_drawdown > 1e-6 else 0.0

    # Monthly / Yearly returns
    monthly_returns = daily_equity.resample("ME").last().pct_change().dropna()
    yearly_returns = daily_equity.resample("YE").last().pct_change().dropna()
    avg_monthly_return = float(monthly_returns.mean() * 100.0) if len(monthly_returns) else 0.0
    avg_yearly_return = float(yearly_returns.mean() * 100.0) if len(yearly_returns) else 0.0

    # ── Filters ───────────────────────────────────────────────────────────
    filters = {
        "profit_factor_ok": profit_factor >= 1.40,
        "win_rate_ok": win_rate >= 0.55,
        "trades_ok": total_trades >= min_trades,
        "drawdown_ok": max_drawdown <= 0.20,
        "cagr_ok": cagr >= 0.0,
        "expectancy_ok": expectancy >= 0.0,
    }
    passed_filters = all(filters.values())

    # ── Composite score (user-specified weights, normalised to [0,1]) ────
    n_net = min(max(net_return_pct / 100.0, 0.0), 1.0)
    n_pf = min(max(profit_factor / 2.0, 0.0), 1.0)
    n_sharpe = min(max(sharpe / 2.0, 0.0), 1.0)
    n_sortino = min(max(sortino / 2.5, 0.0), 1.0)
    n_cagr = min(max(cagr / 30.0, 0.0), 1.0)
    n_drawdown = max(0.0, 1.0 - max_drawdown / 0.20)
    n_trades = min(max(total_trades / max(float(min_trades), 1.0), 0.0), 1.0)
    n_exp = min(max(expectancy_pct / 2.0, 0.0), 1.0)

    score = (
        0.25 * n_net
        + 0.20 * n_pf
        + 0.15 * n_sharpe
        + 0.10 * n_sortino
        + 0.10 * n_cagr
        + 0.10 * n_drawdown
        + 0.05 * n_trades
        + 0.05 * n_exp
    )

    # Soft penalty: keep a small gradient so the optimizer can move toward
    # passing filters even when the hard thresholds are not yet met.
    penalty = 1.0
    if not passed_filters:
        n_passed = sum(filters.values())
        n_total = len(filters)
        penalty = 0.001 * (n_passed / n_total)
        # Encourage trade count when that is the only missing filter
        if not filters["trades_ok"]:
            penalty *= min(1.0, total_trades / 150.0)
        score *= penalty

    return {
        "total_trades": int(total_trades),
        "winning_trades": int(winning_trades),
        "losing_trades": int(losing_trades),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "avg_trade": avg_trade,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "expectancy_pct": expectancy_pct,
        "net_profit": net_profit,
        "net_return_pct": net_return_pct,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "max_drawdown": max_drawdown,
        "recovery_factor": recovery_factor,
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "calmar_ratio": calmar,
        "cagr": cagr,
        "ulcer_index": ulcer_index,
        "avg_holding_bars": avg_holding_bars,
        "largest_winning_trade": largest_winning_trade,
        "largest_losing_trade": largest_losing_trade,
        "avg_monthly_return": avg_monthly_return,
        "avg_yearly_return": avg_yearly_return,
        "passed_filters": passed_filters,
        "filters": filters,
        "score": score,
    }


def _empty_metrics(initial_capital: float) -> dict[str, Any]:
    """Return zero-filled metrics when no trades occurred."""
    return {
        "total_trades": 0,
        "winning_trades": 0,
        "losing_trades": 0,
        "win_rate": 0.0,
        "avg_win": 0.0,
        "avg_loss": 0.0,
        "avg_trade": 0.0,
        "profit_factor": 0.0,
        "expectancy": 0.0,
        "expectancy_pct": 0.0,
        "net_profit": 0.0,
        "net_return_pct": 0.0,
        "gross_profit": 0.0,
        "gross_loss": 0.0,
        "max_drawdown": 0.0,
        "recovery_factor": 0.0,
        "sharpe_ratio": 0.0,
        "sortino_ratio": 0.0,
        "calmar_ratio": 0.0,
        "cagr": 0.0,
        "ulcer_index": 0.0,
        "avg_holding_bars": 0.0,
        "largest_winning_trade": 0.0,
        "largest_losing_trade": 0.0,
        "avg_monthly_return": 0.0,
        "avg_yearly_return": 0.0,
        "passed_filters": False,
        "filters": {},
        "score": 0.0,
    }
