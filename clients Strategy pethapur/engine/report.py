"""Performance report, charts and audit report."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def perf_report(trades, legs, cfg, trading_days=None):
    if trades is None or len(trades) == 0:
        return {"total_structures": 0, "note": "no trades", "daily_pnl": pd.Series(dtype=float),
                "equity": pd.Series(dtype=float)}
    t = trades.copy()
    closed = t[t.status.isin(["COMPLETED", "CLOSED"])]
    unresolved = t[~t.status.isin(["COMPLETED", "CLOSED"])]
    out = {}
    out["scenario"] = "Fixed 65 Units per Lot Scenario" if cfg.costs.lot_size_mode == "fixed65" else "Historical lot-size scenario"
    out["scenario_note"] = ("Fixed 65 units per lot applied to every option leg, entry, exit, and P&L calculation; "
                            "NOT historically accurate contract sizing.") if cfg.costs.lot_size_mode == "fixed65" else "NSE circular schedule historical lot sizing."
    out["cost_parameters"] = {
        "brokerage_per_order": cfg.costs.brokerage_per_order,
        "stt_sell_pct": cfg.costs.stt_sell_pct,
        "exchange_txn_pct": cfg.costs.exchange_txn_pct,
        "gst_pct": cfg.costs.gst_pct,
        "sebi_per_crore": cfg.costs.sebi_per_crore,
        "stamp_duty_buy_pct": cfg.costs.stamp_duty_buy_pct,
        "slippage_pct": cfg.costs.slippage_pct,
        "lot_size_mode": cfg.costs.lot_size_mode,
        "fixed_lot_size": cfg.costs.fixed_lot_size,
        "note": "Configurable assumed rates (Zerodha-style approximation); not claimed to reproduce exact broker historical charges."
    }
    out["total_structures"] = len(t)
    out["closed_structures"] = len(closed)
    out["completed_structures"] = len(closed)
    out["pe_structures"] = int((t.direction == "PE").sum())
    out["ce_structures"] = int((t.direction == "CE").sum())
    wins = closed[closed.realized_net_pnl > 0]
    losses = closed[closed.realized_net_pnl <= 0]
    out["winners"] = len(wins)
    out["winning_structures"] = len(wins)
    out["losers"] = len(losses)
    out["losing_structures"] = len(losses)
    out["win_rate"] = len(wins) / len(closed) if len(closed) else np.nan
    out["gross_profit"] = float(closed.realized_gross_pnl.sum())
    out["gross_realized_profit"] = out["gross_profit"]
    out["net_profit"] = float(closed.realized_net_pnl.sum())
    out["net_realized_profit"] = out["net_profit"]
    out["net_expectancy_per_structure"] = float(closed.realized_net_pnl.mean()) if len(closed) else np.nan
    gp = wins.realized_net_pnl.sum()
    gl = -losses.realized_net_pnl.sum()
    out["profit_factor"] = float(gp / gl) if gl > 0 else (np.inf if gp > 0 else np.nan)
    out["avg_winner"] = float(wins.realized_net_pnl.mean()) if len(wins) else 0.0
    out["avg_loser"] = float(losses.realized_net_pnl.mean()) if len(losses) else 0.0
    out["largest_win"] = float(wins.realized_net_pnl.max()) if len(wins) else 0.0
    out["largest_loss"] = float(losses.realized_net_pnl.min()) if len(losses) else 0.0
    out["total_transaction_costs"] = float(closed.charges.sum())
    out["unresolved_structures"] = len(unresolved)
    out["unrealized_pnl_open"] = float(unresolved.unrealized_pnl.sum()) if len(unresolved) else 0.0
    # consecutive wins/losses (completed structures only, in exit order)
    seq = (closed.sort_values("exit_time").realized_net_pnl > 0).tolist()
    cw = cl = best_w = best_l = 0
    for w in seq:
        if w:
            cw += 1; cl = 0
        else:
            cl += 1; cw = 0
        best_w = max(best_w, cw); best_l = max(best_l, cl)
    out["max_consecutive_wins"] = best_w
    out["max_consecutive_losses"] = best_l
    # by direction / leg / expiry
    out["by_direction"] = closed.groupby("direction").realized_net_pnl.agg(["count", "sum", "mean"]).to_dict()
    if legs is not None and len(legs):
        l = legs.copy()
        l["expiry"] = pd.to_datetime(l.expiry)
        l["entry_time"] = pd.to_datetime(l.entry_time)
        l["is_next_expiry"] = l.leg == "next_expiry"
        out["by_leg_type"] = l.groupby("leg").realized_leg_pnl.agg(["count", "sum"]).to_dict()
        out["by_expiry_bucket"] = l.groupby("is_next_expiry").realized_leg_pnl.agg(["count", "sum"]).to_dict()
    else:
        out["by_leg_type"] = {}
        out["by_expiry_bucket"] = {}
    # monthly / yearly
    closed2 = closed.copy()
    closed2["month"] = pd.to_datetime(closed2.exit_time).dt.to_period("M").astype(str)
    closed2["year"] = pd.to_datetime(closed2.exit_time).dt.year
    out["monthly"] = closed2.groupby("month").realized_net_pnl.sum().to_dict()
    out["yearly"] = closed2.groupby("year").realized_net_pnl.sum().to_dict()
    cols = [c for c in ("trade_id", "direction", "entry_time", "n_legs_open", "unrealized_pnl") if c in unresolved.columns]
    out["open_at_end"] = unresolved[cols].to_dict("records")
    # daily series over ALL trading days in the backtest window (zero-P&L days included)
    capital = cfg.report.capital
    closed2["date"] = pd.to_datetime(closed2.exit_time).dt.normalize()
    daily = closed2.groupby("date").realized_net_pnl.sum()
    if trading_days is not None and len(trading_days):
        daily = daily.reindex(pd.DatetimeIndex(pd.to_datetime(list(trading_days))), fill_value=0.0)
    # equity curve starts at the configured initial capital
    eq = capital + daily.cumsum()
    hwm = eq.cummax().clip(lower=capital)   # initial capital in the high-water mark
    dd = eq - hwm
    out["max_drawdown"] = float(dd.min()) if len(dd) else 0.0
    out["sharpe_note"] = ("Sharpe on complete daily net-P&L series (all trading days incl. zero-P&L days), "
                          "annualized with sqrt(252); returns measured against notional capital; "
                          "capital is a reporting assumption, not a verified margin model.")
    out["capital_assumption"] = capital
    rets = daily / capital
    out["sharpe_daily"] = float(rets.mean() / rets.std() * np.sqrt(252))         if len(rets) > 1 and rets.std() > 0 else np.nan
    if len(daily) >= 2 and eq.iloc[-1] > 0:
        elapsed_days = max((daily.index[-1] - daily.index[0]).days, 1)
        out["cagr"] = float((eq.iloc[-1] / capital) ** (365 / elapsed_days) - 1)
        out["elapsed_days"] = int(elapsed_days)
    elif len(daily) >= 2 and eq.iloc[-1] <= 0:
        elapsed_days = max((daily.index[-1] - daily.index[0]).days, 1)
        out["cagr"] = -1.0
        out["elapsed_days"] = int(elapsed_days)
    else:
        out["cagr"] = np.nan
        out["elapsed_days"] = 0
    out["daily_pnl"] = daily
    out["equity"] = eq
    return out


def make_charts(rep, results_dir, cfg=None):
    rd = Path(results_dir)
    rd.mkdir(exist_ok=True)
    eq = rep.get("equity", pd.Series(dtype=float))
    daily = rep.get("daily_pnl", pd.Series(dtype=float))
    capital = rep.get("capital_assumption", 1_000_000.0)
    if len(eq):
        fig, ax = plt.subplots(figsize=(12, 5))
        eq.plot(ax=ax, title=f"Account Net Equity (Rs, Initial Capital: Rs {capital:,.0f}) - {rep.get('scenario', '')}")
        ax.axhline(capital, color="gray", linestyle="--", alpha=0.7, label=f"Initial Capital (Rs {capital:,.0f})")
        ax.set_ylabel("Account Equity (Rs)")
        ax.legend()
        fig.savefig(rd / "equity_curve.png", bbox_inches="tight"); plt.close(fig)

        hwm = eq.cummax().clip(lower=capital)
        dd = eq - hwm
        fig, ax = plt.subplots(figsize=(12, 4))
        dd.plot(ax=ax, color="red", title="Drawdown from Peak Equity (Rs)")
        ax.set_ylabel("Drawdown (Rs)")
        fig.savefig(rd / "drawdown.png", bbox_inches="tight"); plt.close(fig)

        monthly = daily.groupby(daily.index.to_period("M")).sum()
        fig, ax = plt.subplots(figsize=(12, 4))
        monthly.plot.bar(ax=ax, title="Monthly Net P&L (Rs)")
        ax.set_ylabel("Rs")
        fig.savefig(rd / "monthly_pnl.png", bbox_inches="tight"); plt.close(fig)
    by_dir = rep.get("by_direction", {}).get("sum", {})
    if by_dir:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(list(by_dir.keys()), list(by_dir.values()))
        ax.set_title("Net P&L by direction"); ax.set_ylabel("Rs")
        fig.savefig(rd / "pe_vs_ce.png", bbox_inches="tight"); plt.close(fig)
    bl = rep.get("by_leg_type", {}).get("sum", {})
    if bl:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(list(bl.keys()), list(bl.values()))
        ax.set_title("Net P&L contribution by leg"); ax.set_ylabel("Rs")
        fig.savefig(rd / "leg_contribution.png", bbox_inches="tight"); plt.close(fig)

def reconcile_ledgers(trades, legs, tol=1e-3):
    """Reconciles trade-level and leg-level accounting.
    Returns a dictionary with status ('PASS', 'FAIL', 'NOT VERIFIED'), reason, and discrepancies.
    """
    if trades is None or legs is None or len(trades) == 0 or len(legs) == 0:
        return {
            "status": "NOT VERIFIED",
            "reason": "Empty trade or leg ledger (no trades generated)",
            "reconciled": False,
            "discrepancies": []
        }

    req_trade_cols = {"trade_id", "realized_gross_pnl", "realized_net_pnl", "charges", "status"}
    req_leg_cols = {"trade_id", "gross_realized_pnl", "net_realized_pnl", "entry_costs", "exit_costs", "state"}
    if not req_trade_cols.issubset(trades.columns):
        missing = req_trade_cols - set(trades.columns)
        raise ValueError(f"Trade ledger missing required columns: {missing}")
    if not req_leg_cols.issubset(legs.columns):
        missing = req_leg_cols - set(legs.columns)
        raise ValueError(f"Leg ledger missing required columns: {missing}")

    closed_trades = trades[trades.status.isin(["COMPLETED", "CLOSED"])]
    if len(closed_trades) == 0:
        return {
            "status": "NOT VERIFIED",
            "reason": "No completed trades to reconcile",
            "reconciled": False,
            "discrepancies": []
        }

    discrepancies = []
    for _, tr in closed_trades.iterrows():
        t_id = tr["trade_id"]
        tr_legs = legs[(legs["trade_id"] == t_id) & (legs["state"] == "CLOSED")]
        if len(tr_legs) == 0:
            discrepancies.append(f"Trade {t_id}: Completed trade has 0 closed legs in leg ledger")
            continue

        sum_leg_gross = tr_legs["gross_realized_pnl"].sum()
        sum_leg_net = tr_legs["net_realized_pnl"].sum()
        sum_leg_charges = (tr_legs["entry_costs"].fillna(0) + tr_legs["exit_costs"].fillna(0)).sum()

        diff_gross = abs(tr["realized_gross_pnl"] - sum_leg_gross)
        diff_net = abs(tr["realized_net_pnl"] - sum_leg_net)
        diff_charges = abs(tr["charges"] - sum_leg_charges)

        if diff_gross > tol:
            discrepancies.append(f"Trade {t_id} gross mismatch: trade={tr['realized_gross_pnl']}, legs={sum_leg_gross}")
        if diff_net > tol:
            discrepancies.append(f"Trade {t_id} net mismatch: trade={tr['realized_net_pnl']}, legs={sum_leg_net}")
        if diff_charges > tol:
            discrepancies.append(f"Trade {t_id} charges mismatch: trade={tr['charges']}, legs={sum_leg_charges}")

    closed_trade_ids = set(closed_trades["trade_id"])
    all_closed_legs = legs[legs["trade_id"].isin(closed_trade_ids) & (legs["state"] == "CLOSED")]
    trade_gross = float(closed_trades["realized_gross_pnl"].sum())
    leg_gross = float(all_closed_legs["gross_realized_pnl"].sum())
    trade_net = float(closed_trades["realized_net_pnl"].sum())
    leg_net = float(all_closed_legs["net_realized_pnl"].sum())
    port_diff = abs(trade_net - leg_net)

    is_pass = (len(discrepancies) == 0 and port_diff <= tol)
    return {
        "status": "PASS" if is_pass else "FAIL",
        "reason": f"Exact 1-to-1 match across all {len(closed_trades)} completed trades" if is_pass else "Discrepancies detected",
        "trade_gross_pnl": trade_gross,
        "leg_gross_pnl": leg_gross,
        "gross_difference": abs(trade_gross - leg_gross),
        "trade_net_pnl": trade_net,
        "leg_net_pnl": leg_net,
        "net_difference": port_diff,
        "total_completed_trades": len(closed_trades),
        "reconciled": is_pass,
        "discrepancies": discrepancies
    }


def _safe_to_csv(df, path):
    if not isinstance(path, Path):
        path = Path(path)
    try:
        df.to_csv(path, index=False)
    except PermissionError:
        alt_path = path.with_name(path.stem + "_latest" + path.suffix)
        df.to_csv(alt_path, index=False)
        print(f"Notice: {path.name} is currently open/locked in another program. Saved to {alt_path.name}.", flush=True)


def write_outputs(trades, legs, audit, rep, cfg, signal_audit=None):
    rd = Path(cfg.paths.results_dir)
    rd.mkdir(exist_ok=True)
    _safe_to_csv(trades, rd / "trade_ledger.csv")
    _safe_to_csv(legs, rd / "leg_ledger.csv")
    if signal_audit is not None:
        _safe_to_csv(signal_audit, rd / "signal_audit.csv")

    # Position valuation audit
    mtm_list = audit.get("mtm_valuations", [])
    _safe_to_csv(pd.DataFrame(mtm_list), rd / "position_valuation_audit.csv")

    # Rejected & skipped orders
    rejected = []
    for r in audit.get("skipped_structures", []):
        rejected.append({**r, "category": "SKIPPED_STRUCTURE"})
    for r in audit.get("skipped_reverse_entries", []):
        rejected.append({**r, "category": "SKIPPED_REVERSE"})
    _safe_to_csv(pd.DataFrame(rejected), rd / "rejected_orders.csv")

    # Failed exit attempts
    failed_exits = audit.get("failed_exit_attempts", [])
    _safe_to_csv(pd.DataFrame(failed_exits), rd / "failed_exits_audit.csv")

    # Cost breakdown
    cost_rows = []
    if len(legs):
        for _, lg in legs.iterrows():
            cost_rows.append({
                "trade_id": lg.get("trade_id"),
                "leg": lg.get("leg"),
                "symbol": lg.get("symbol"),
                "entry_costs": lg.get("entry_costs", 0.0),
                "exit_costs": lg.get("exit_costs", 0.0),
                "total_costs": (lg.get("entry_costs", 0.0) or 0.0) + (lg.get("exit_costs", 0.0) or 0.0)
            })
    pd.DataFrame(cost_rows).to_csv(rd / "cost_breakdown.csv", index=False)

    # Reconciliation report
    recon = reconcile_ledgers(trades, legs)
    (rd / "reconciliation_report.json").write_text(json.dumps(recon, indent=2))

    # Effective configuration
    cfg.save(rd / "effective_config.json")

    serializable = {k: v for k, v in rep.items() if k not in ("daily_pnl", "equity")}
    (rd / "performance_report.json").write_text(json.dumps(serializable, indent=2, default=str))
    if len(rep.get("daily_pnl", [])):
        rep["daily_pnl"].rename("net_pnl").to_csv(rd / "daily_pnl.csv")
    make_charts(rep, rd, cfg)
    (rd / "audit_report.json").write_text(json.dumps(audit, indent=2, default=str))
