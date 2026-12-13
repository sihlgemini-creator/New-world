"""Performance report, equity curve and drawdown charts."""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _max_consecutive(vals):
    best = cur = 0
    for v in vals:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def build_report(trades, signals, skipped, outdir):
    os.makedirs(outdir, exist_ok=True)
    t = trades[trades["status"] == "EXECUTED"].copy() if not trades.empty else trades
    rep = {}
    rep["total_bullish_signals"] = int((signals["direction"] == "BULLISH").sum())
    rep["total_bearish_signals"] = int((signals["direction"] == "BEARISH").sum())
    rep["ce_trades"] = int((t["side"] == "CE").sum()) if len(t) else 0
    rep["pe_trades"] = int((t["side"] == "PE").sum()) if len(t) else 0
    rep["skipped_signals"] = int(len(skipped))
    if len(skipped):
        rep["skip_reasons"] = skipped["reason"].value_counts().to_dict()
    rep["invalid_signals"] = int((skipped["status"] == "INVALID").sum()) if len(skipped) else 0

    if len(t):
        wins = t["net_pnl"] > 0
        rep["win_rate_pct"] = round(wins.mean() * 100, 2)
        for side in ("CE", "PE"):
            ts = t[t["side"] == side]
            rep[f"win_rate_{side}_pct"] = round((ts["net_pnl"] > 0).mean() * 100, 2) if len(ts) else None
        rep["gross_pnl"] = round(t["gross_pnl"].sum(), 2)
        rep["net_pnl"] = round(t["net_pnl"].sum(), 2)
        rep["total_costs"] = round(t["total_costs"].sum(), 2)
        rep["avg_win"] = round(t.loc[wins, "net_pnl"].mean(), 2) if wins.any() else 0
        rep["avg_loss"] = round(t.loc[~wins, "net_pnl"].mean(), 2) if (~wins).any() else 0
        gw = t.loc[wins, "net_pnl"].sum()
        gl = -t.loc[~wins, "net_pnl"].sum()
        rep["profit_factor"] = round(gw / gl, 3) if gl > 0 else None

        t = t.sort_values("exit_time")
        eq = t.set_index(pd.to_datetime(t["exit_time"]))["net_pnl"].cumsum()
        dd = eq - eq.cummax()
        rep["max_drawdown"] = round(dd.min(), 2)
        rep["avg_holding_minutes"] = round(t["holding_minutes"].mean(), 1)
        rep["trades"] = len(t)
        rep["by_exit_reason"] = t.groupby("exit_reason")["net_pnl"].agg(
            ["count", "sum", "mean"]).round(2).to_dict("index")
        rep["by_signal_hour"] = t.assign(
            hour=pd.to_datetime(t["signal_time"]).dt.hour).groupby("hour")[
            "net_pnl"].agg(["count", "sum"]).round(2).to_dict("index")
        rep["daily_pnl"] = t.groupby("date")["net_pnl"].sum().round(2).to_dict()
        monthly = t.assign(m=pd.to_datetime(t["date"]).dt.to_period("M").astype(str))
        rep["monthly_pnl"] = monthly.groupby("m")["net_pnl"].sum().round(2).to_dict()
        rep["by_expiry"] = t.groupby("expiry")["net_pnl"].agg(
            ["count", "sum"]).round(2).to_dict("index")
        rep["max_consec_wins"] = _max_consecutive((t["net_pnl"] > 0).tolist())
        rep["max_consec_losses"] = _max_consecutive((t["net_pnl"] <= 0).tolist())
        rep["avg_capital_utilized"] = round(t["capital_allocated"].mean(), 2)

        eq.to_csv(os.path.join(outdir, "equity_curve.csv"))
        fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        ax[0].plot(eq.index, eq.values)
        ax[0].set_title("Equity curve (cumulative net P&L)")
        ax[1].fill_between(dd.index, dd.values, 0, color="red", alpha=0.5)
        ax[1].set_title("Drawdown")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "equity_drawdown.png"), dpi=120)
        plt.close(fig)
    return rep
