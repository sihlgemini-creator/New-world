"""Strategy metrics (spec section 8).

All P&L is GROSS (costs default 0; see cost_model.py). Sharpe/Sortino/Calmar
are computed on DAILY pnl % series with sqrt(252) annualization (documented);
per-trade variants use sqrt(trades_per_year).
"""
import numpy as np
import pandas as pd


def max_drawdown(pnl_series):
    cum = pnl_series.cumsum()
    peak = cum.cummax()
    dd = cum - peak
    return float(-dd.min()) if len(dd) else 0.0


def _annualized_sharpe(daily, periods_per_year=252):
    daily = pd.Series(daily).dropna()
    if len(daily) < 2 or daily.std(ddof=1) == 0:
        return np.nan
    return float(daily.mean() / daily.std(ddof=1) * np.sqrt(periods_per_year))


def _annualized_sortino(daily, periods_per_year=252):
    daily = pd.Series(daily).dropna()
    downside = daily[daily < 0]
    if len(downside) < 2 or downside.std(ddof=1) == 0:
        return np.nan
    return float(daily.mean() / downside.std(ddof=1) * np.sqrt(periods_per_year))


def trade_metrics(trades, sl_pct=None, tp_pct=None):
    """Full metric dict from a trade ledger (pnl_pct column, signed)."""
    if trades is None or len(trades) == 0:
        return {"n_trades": 0}
    p = trades["pnl_pct"].astype(float)
    wins = p[p > 0]
    losses = p[p <= 0]
    n = len(p)
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())
    total = float(p.sum())
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    # longest losing streak (consecutive pnl <= 0)
    streak = max_streak = 0
    for v in (p <= 0).values:
        streak = streak + 1 if v else 0
        max_streak = max(max_streak, streak)
    eq = p.cumsum()
    peak = eq.cummax()
    max_dd = float((eq - peak).min())
    # daily returns for Sharpe/Sortino/Calmar (sqrt(252) annualization)
    daily = trades.assign(d=trades["exit_time"].dt.date).groupby("d")["pnl_pct"].sum()
    sharpe = _annualized_sharpe(daily)
    sortino = _annualized_sortino(daily)
    calmar = (float(daily.mean()) * 252 / abs(max_dd)) if max_dd != 0 else np.nan
    span_days = max((trades["exit_time"].max() - trades["entry_time"].min()).days, 1)
    out = {
        "n_trades": n,
        "n_wins": int(len(wins)),
        "n_losses": int(len(losses)),
        "win_rate_pct": float(len(wins) / n * 100),
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "realized_rr": (avg_win / abs(avg_loss)) if avg_loss != 0 else np.nan,
        "planned_rr": (tp_pct / sl_pct) if (sl_pct and tp_pct and sl_pct > 0) else np.nan,
        "expectancy_pct": float(p.mean()),
        "profit_factor": (gross_profit / gross_loss) if gross_loss > 0 else np.nan,
        "gross_pnl_pct": total,
        "max_drawdown_pct": max_dd,
        "longest_losing_streak": int(max_streak),
        "sharpe_daily": sharpe,
        "sortino_daily": sortino,
        "calmar_daily": calmar,
        "trades_per_month": n / (span_days / 30.44),
        "avg_mfe_pct": float(trades["mfe_pct"].mean()),
        "avg_mae_pct": float(trades["mae_pct"].mean()),
        "exit_reason_counts": trades["exit_reason"].value_counts().to_dict(),
    }
    return out


def per_direction_metrics(trades):
    res = {}
    for side in ("BUY", "SELL"):
        sub = trades[trades["side"] == side]
        res[side] = trade_metrics(sub) if len(sub) else {"n_trades": 0}
    return res
