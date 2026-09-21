#!/usr/bin/env python3
"""
Rolling-window quantity optimization for the passive + bullbear trade history.

Reads the trade list from:
  "passive and bullbear almost final file for tardesa p&L and model.xlsx"
  sheet "Complete_History"

Replays every trade in chronological order. For each trade, computes a rolling
win rate from previously completed trades only, selects a fixed quantity based
on the thresholds, and scales the original per-lot PnL by that quantity.

Outputs an Excel workbook with all optimization results plus sorted views and
a full trade replay for the best Net Profit parameter set.
"""

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
WORK_DIR = Path("e:/imp files")
INPUT_FILE = WORK_DIR / "passive and bullbear almost final file for tardesa p&L and model.xlsx"
OUTPUT_FILE = WORK_DIR / "rolling_quantity_optimization_results.xlsx"

# ---------------------------------------------------------------------------
# Fixed parameters
# ---------------------------------------------------------------------------
ROLLING_WINDOWS = [5, 10, 15, 20, 25, 30, 40, 50]
HIGH_THRESHOLDS = np.round(np.arange(0.50, 0.80 + 1e-9, 0.02), 6).tolist()
MEDIUM_THRESHOLDS = np.round(np.arange(0.20, 0.60 + 1e-9, 0.02), 6).tolist()

HIGH_QTY = 565
MEDIUM_QTY = 265
LOW_QTY = 125

INITIAL_EQUITY = 100_000.0  # base capital for return / drawdown calculations

# ---------------------------------------------------------------------------
# Load and clean data
# ---------------------------------------------------------------------------
print("Loading trade history...")
df = pd.read_excel(INPUT_FILE, sheet_name="Complete_History")

# Keep only rows with valid PnL and Date
df = df.dropna(subset=["PnL", "Date"]).copy()

# Build a single datetime column for strict chronological ordering
df["Entry_Datetime"] = pd.to_datetime(df["Date"].astype(str).str[:10] + " " + df["EntryTime"].astype(str), errors="coerce")
df = df.dropna(subset=["Entry_Datetime"])

df = df.sort_values(["Entry_Datetime", "Trade_No"], kind="mergesort").reset_index(drop=True)

original_pnl = df["PnL"].to_numpy()
dates = df["Date"].to_numpy()

n_total = len(df)
print(f"Loaded {n_total} trades from {df['Date'].min().date()} to {df['Date'].max().date()}")

# Years for annualization
years = (df["Entry_Datetime"].max() - df["Entry_Datetime"].min()).total_seconds() / (365.25 * 24 * 3600)
if years <= 0 or math.isnan(years):
    years = 1.0
print(f"Backtest span: {years:.3f} years")


# ---------------------------------------------------------------------------
# Core replay function
# ---------------------------------------------------------------------------
def replay(window: int, high_thr: float, medium_thr: float):
    """Replay all trades for one parameter set. Returns metrics + trade log."""
    equity = INITIAL_EQUITY
    peak = INITIAL_EQUITY
    net_profit = 0.0

    quantities = np.empty(n_total, dtype=np.int64)
    adjusted_pnl = np.empty(n_total)
    running_equity = np.empty(n_total)
    running_dd = np.empty(n_total)
    rolling_wr = np.empty(n_total)

    for i in range(n_total):
        # Use only previously completed trades (no look-ahead).
        # During warm-up use an expanding window of all prior completed trades.
        prior_count = min(i, window)
        if prior_count == 0:
            win_rate = 0.0
        else:
            start = i - prior_count
            wins = np.sum(original_pnl[start:i] > 0)
            win_rate = wins / prior_count

        rolling_wr[i] = win_rate

        if win_rate > high_thr:
            qty = HIGH_QTY
        elif medium_thr <= win_rate <= high_thr:
            qty = MEDIUM_QTY
        else:
            qty = LOW_QTY

        quantities[i] = qty
        adj = original_pnl[i] * qty
        adjusted_pnl[i] = adj

        equity += adj
        if equity > peak:
            peak = equity

        running_equity[i] = equity
        running_dd[i] = (equity - peak) / peak
        net_profit += adj

    # ---------------- Performance metrics ----------------
    pos_mask = adjusted_pnl > 0
    neg_mask = adjusted_pnl < 0
    n_trades = n_total
    n_wins = int(pos_mask.sum())
    n_losses = int(neg_mask.sum())

    win_rate = n_wins / n_trades if n_trades else 0.0

    gross_profit = float(adjusted_pnl[pos_mask].sum()) if n_wins else 0.0
    gross_loss = float(-adjusted_pnl[neg_mask].sum()) if n_losses else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.nan

    avg_win = float(adjusted_pnl[pos_mask].mean()) if n_wins else 0.0
    avg_loss = float(adjusted_pnl[neg_mask].mean()) if n_losses else 0.0
    avg_trade = float(adjusted_pnl.mean())

    largest_win = float(adjusted_pnl.max())
    largest_loss = float(adjusted_pnl.min())

    total_return = net_profit / INITIAL_EQUITY
    max_dd = float(-running_dd.min())  # reported as positive percentage

    # Per-trade returns for Sharpe / Sortino
    per_trade_ret = adjusted_pnl / INITIAL_EQUITY
    mean_ret = float(per_trade_ret.mean())
    std_ret = float(per_trade_ret.std(ddof=1))

    ann_factor = math.sqrt(n_trades / years) if years > 0 else 1.0
    sharpe = (mean_ret / std_ret * ann_factor) if std_ret > 0 else np.nan

    downside_rets = per_trade_ret[per_trade_ret < 0]
    downside_std = float(downside_rets.std(ddof=1)) if len(downside_rets) > 1 else np.nan
    sortino = (mean_ret / downside_std * ann_factor) if downside_std and downside_std > 0 else np.nan

    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 and total_return > -1 else np.nan
    calmar = cagr / max_dd if max_dd > 0 else np.nan
    recovery = net_profit / max_dd if max_dd > 0 else np.nan

    metrics = {
        "Rolling Window": window,
        "High Threshold": high_thr,
        "Medium Threshold": medium_thr,
        "High Qty": HIGH_QTY,
        "Medium Qty": MEDIUM_QTY,
        "Low Qty": LOW_QTY,
        "Net Profit": net_profit,
        "Total Return": total_return,
        "Max Drawdown": max_dd,
        "Profit Factor": profit_factor,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Calmar Ratio": calmar,
        "Recovery Factor": recovery,
        "Win Rate": win_rate,
        "Average Win": avg_win,
        "Average Loss": avg_loss,
        "Average Trade": avg_trade,
        "Largest Winning Trade": largest_win,
        "Largest Losing Trade": largest_loss,
        "Total Trades": n_trades,
        "Final Equity": equity,
    }

    log = pd.DataFrame({
        "Trade Number": np.arange(1, n_total + 1),
        "Date": dates,
        "Rolling Win Rate": rolling_wr,
        "Selected Quantity": quantities,
        "Original P&L": original_pnl,
        "Adjusted P&L": adjusted_pnl,
        "Running Equity": running_equity,
        "Running Drawdown": running_dd,
    })

    return metrics, log


# ---------------------------------------------------------------------------
# Run optimization grid
# ---------------------------------------------------------------------------
print("Running parameter grid...")
results = []
count = 0
for window in ROLLING_WINDOWS:
    for high_thr in HIGH_THRESHOLDS:
        for medium_thr in MEDIUM_THRESHOLDS:
            if medium_thr >= high_thr:
                continue
            metrics, _ = replay(window, high_thr, medium_thr)
            results.append(metrics)
            count += 1
            if count % 500 == 0:
                print(f"  Completed {count} parameter sets...")

results_df = pd.DataFrame(results)
print(f"Total parameter combinations evaluated: {len(results_df)}")

# ---------------------------------------------------------------------------
# Build sorted views
# ---------------------------------------------------------------------------
sheet_all = results_df.copy()
sheet_best_net = results_df.sort_values("Net Profit", ascending=False).reset_index(drop=True)
sheet_low_dd = results_df.sort_values("Max Drawdown", ascending=True).reset_index(drop=True)
sheet_best_sharpe = results_df.sort_values("Sharpe Ratio", ascending=False).reset_index(drop=True)
sheet_best_pf = results_df.sort_values("Profit Factor", ascending=False).reset_index(drop=True)

# ---------------------------------------------------------------------------
# Trade replay for best Net Profit parameter set
# ---------------------------------------------------------------------------
best_idx = sheet_best_net.index[0]
best_params = sheet_best_net.iloc[0]
window_best = int(best_params["Rolling Window"])
high_best = float(best_params["High Threshold"])
medium_best = float(best_params["Medium Threshold"])
print(f"Best Net Profit params: window={window_best}, high={high_best:.2f}, medium={medium_best:.2f}")

_, best_log = replay(window_best, high_best, medium_best)

# ---------------------------------------------------------------------------
# Write Excel workbook
# ---------------------------------------------------------------------------
print(f"Writing output workbook to: {OUTPUT_FILE}")
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    sheet_all.to_excel(writer, sheet_name="All Optimization Results", index=False)
    sheet_best_net.to_excel(writer, sheet_name="Best Net Profit", index=False)
    sheet_low_dd.to_excel(writer, sheet_name="Lowest Drawdown", index=False)
    sheet_best_sharpe.to_excel(writer, sheet_name="Best Sharpe Ratio", index=False)
    sheet_best_pf.to_excel(writer, sheet_name="Best Profit Factor", index=False)
    best_log.to_excel(writer, sheet_name="Trade Replay", index=False)

print("Done.")
