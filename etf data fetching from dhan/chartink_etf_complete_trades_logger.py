#!/usr/bin/env python3
"""
===============================================================================
CHARTINK COMPLETE ETF TRADE LOG & POSITION ALLOCATION GENERATOR
===============================================================================
Production-grade Trade Log Generator for the 3-Regime Dynamic ETF Strategy.
Generates an itemized trade log detailing every position entry, capital allocation,
unit quantity, exit timestamp, explicit entry reason, explicit exit reason, PnL %,
MFE %, MAE %, and holding period.

Outputs:
- Excel Workbook: chartink_backtest_results/etf_complete_trade_log_detailed.xlsx
- CSV File      : chartink_backtest_results/etf_complete_trade_log_detailed.csv
===============================================================================
"""

import os
import sys
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")


# =============================================================================
# CONFIGURATION & UNIVERSE
# =============================================================================
CORE_6_UNIVERSE = [
    "NIFTYBEES",
    "GOLDBEES",
    "SILVERBEES",
    "PSUBNKBEES",
    "MID150BEES",
    "AUTOBEES",
]

SYMBOL_MAP = {
    "NIFTYBEES": "NIFTYBEES",
    "GOLDBEES": "GOLDBEES",
    "SILVERBEES": "SILVERBEES",
    "PSUBNKBEES": "PSUBNKBEES",
    "MID150BEES": "MID150BEES",
    "BANKBEES": "BANKNIFTY1",
    "BANKNIFTY1": "BANKNIFTY1",
    "AUTOBEES": "AUTOBEES",
}


# =============================================================================
# DATA LOADING & INDICATORS
# =============================================================================

def load_daily_data(symbol: str, data_dir: str = "./dhan_etf_daily_data") -> pd.DataFrame:
    actual_symbol = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    parquet_path = os.path.join(data_dir, f"{actual_symbol}_daily.parquet")
    csv_path = os.path.join(data_dir, f"{actual_symbol}_daily.csv")

    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
    elif os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(f"Data file not found for '{symbol}' ({actual_symbol}) in '{data_dir}'")

    col_map = {c: c.capitalize() for c in df.columns}
    df = df.rename(columns=col_map)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).reset_index(drop=True)


def calculate_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)

    if n < period:
        df["Supertrend"] = np.nan
        df["Supertrend_Direction"] = np.nan
        return df

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    atr = np.zeros(n)
    atr[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    hl2 = (high + low) / 2.0
    basic_ub = hl2 + (multiplier * atr)
    basic_lb = hl2 - (multiplier * atr)

    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    supertrend = np.zeros(n)
    direction = np.zeros(n)

    for i in range(n):
        if i < period - 1:
            final_ub[i] = np.nan
            final_lb[i] = np.nan
            supertrend[i] = np.nan
            direction[i] = np.nan
            continue

        if i == period - 1:
            final_ub[i] = basic_ub[i]
            final_lb[i] = basic_lb[i]
            if close[i] > final_ub[i]:
                direction[i] = 1
                supertrend[i] = final_lb[i]
            else:
                direction[i] = -1
                supertrend[i] = final_ub[i]
            continue

        if basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i - 1]

        if basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i - 1]

        if direction[i - 1] == 1:
            if close[i] < final_lb[i]:
                direction[i] = -1
                supertrend[i] = final_ub[i]
            else:
                direction[i] = 1
                supertrend[i] = final_lb[i]
        else:
            if close[i] > final_ub[i]:
                direction[i] = 1
                supertrend[i] = final_lb[i]
            else:
                direction[i] = -1
                supertrend[i] = final_ub[i]

    df["Supertrend"] = supertrend
    df["Supertrend_Direction"] = direction
    return df


# =============================================================================
# DETAILED POSITION TRADE LOGGER ENGINE
# =============================================================================

def generate_complete_trade_log(
    data_dir: str = "./dhan_etf_daily_data",
    output_dir: str = "./chartink_backtest_results",
    initial_capital: float = 100000.0,
) -> pd.DataFrame:

    print("\n" + "=" * 90)
    print("GENERATING COMPLETE DETAILED ETF POSITION TRADE LOG (3-REGIME STRATEGY)")
    print(f"Universe: {', '.join(CORE_6_UNIVERSE)} | Initial Capital: INR {initial_capital:,.2f}")
    print("=" * 90)

    # Load Data
    etf_data = {}
    for s in CORE_6_UNIVERSE:
        df = load_daily_data(s, data_dir=data_dir)
        df = calculate_supertrend(df)
        etf_data[s] = df.set_index("Date")

    dates = etf_data["NIFTYBEES"].index
    n_dates = len(dates)

    opens = pd.DataFrame({s: etf_data[s]["Open"] for s in CORE_6_UNIVERSE}).sort_index().ffill()
    highs = pd.DataFrame({s: etf_data[s]["High"] for s in CORE_6_UNIVERSE}).sort_index().ffill()
    lows = pd.DataFrame({s: etf_data[s]["Low"] for s in CORE_6_UNIVERSE}).sort_index().ffill()
    closes = pd.DataFrame({s: etf_data[s]["Close"] for s in CORE_6_UNIVERSE}).sort_index().ffill()
    st_dirs = pd.DataFrame({s: etf_data[s]["Supertrend_Direction"] for s in CORE_6_UNIVERSE}).sort_index().ffill()

    capital = initial_capital
    active_trades = {}  # symbol -> dict
    completed_trades = []

    for i in range(50, n_dates - 1):
        curr_date = dates[i]
        next_date = dates[i + 1]

        st_t = st_dirs.loc[curr_date]

        is_nifty_green = (st_t["NIFTYBEES"] == 1)
        is_gold_green = (st_t["GOLDBEES"] == 1)
        is_silver_green = (st_t["SILVERBEES"] == 1)
        is_psu_green = (st_t["PSUBNKBEES"] == 1)
        is_mid_green = (st_t["MID150BEES"] == 1)
        is_auto_green = (st_t["AUTOBEES"] == 1)

        # Determine Target Allocation & Entry Reason
        if is_nifty_green and is_mid_green:
            regime_name = "REGIME A: Equity Growth Expansion"
            eligible = []
            if is_psu_green: eligible.append("PSUBNKBEES")
            if is_mid_green: eligible.append("MID150BEES")
            if is_auto_green: eligible.append("AUTOBEES")
            if is_silver_green: eligible.append("SILVERBEES")
            if not eligible: eligible = ["NIFTYBEES"]
            entry_reason_base = "Regime A Entry (Nifty GREEN + Midcap GREEN)"

        elif is_psu_green or is_auto_green:
            regime_name = "REGIME B: Sectoral Rotation"
            eligible = []
            if is_psu_green: eligible.append("PSUBNKBEES")
            if is_auto_green: eligible.append("AUTOBEES")
            if is_silver_green: eligible.append("SILVERBEES")
            if not eligible: eligible = ["GOLDBEES"]
            entry_reason_base = "Regime B Entry (Credit/Auto Momentum)"

        else:
            regime_name = "REGIME C: Pure Commodity Protection"
            eligible = ["GOLDBEES", "SILVERBEES"]
            entry_reason_base = "Regime C Entry (Pure Commodity Protection)"

        next_opens = opens.loc[next_date]
        valid_eligible = [s for s in eligible if s in next_opens and not pd.isna(next_opens[s]) and next_opens[s] > 0]
        if not valid_eligible:
            valid_eligible = ["GOLDBEES"]

        target_weights = {s: (1.0 / len(valid_eligible) if s in valid_eligible else 0.0) for s in CORE_6_UNIVERSE}

        # Check if active trades need to be closed or adjusted
        current_symbols = set(active_trades.keys())
        target_symbols = set([s for s, w in target_weights.items() if w > 0])

        # Liquidate positions not in target_symbols
        for sym in current_symbols - target_symbols:
            pos = active_trades[sym]
            exit_price = next_opens[sym]
            exit_val = pos["shares"] * exit_price

            pnl_inr = exit_val - pos["cost_basis"]
            pnl_pct = ((exit_price - pos["entry_price"]) / pos["entry_price"]) * 100.0

            # Calculate MFE / MAE
            slice_dates = dates[pos["start_idx"] : i + 2]
            high_prices = [highs.loc[sd, sym] for sd in slice_dates if sd in highs.index]
            low_prices = [lows.loc[sd, sym] for sd in slice_dates if sd in lows.index]

            max_h = max(high_prices) if high_prices else exit_price
            min_l = min(low_prices) if low_prices else exit_price

            mfe_pct = ((max_h - pos["entry_price"]) / pos["entry_price"]) * 100.0
            mae_pct = ((min_l - pos["entry_price"]) / pos["entry_price"]) * 100.0

            completed_trades.append({
                "trade_id": len(completed_trades) + 1,
                "symbol": sym,
                "regime_name": pos["regime_name"],
                "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
                "entry_price": round(pos["entry_price"], 2),
                "allocated_cash_inr": round(pos["cost_basis"], 2),
                "allocation_weight_pct": round(pos["weight"] * 100.0, 1),
                "shares_qty": round(pos["shares"], 2),
                "exit_date": next_date.strftime("%Y-%m-%d"),
                "exit_price": round(exit_price, 2),
                "realized_pnl_inr": round(pnl_inr, 2),
                "pnl_pct": round(pnl_pct, 2),
                "peak_mfe_pct": round(mfe_pct, 2),
                "max_drawdown_mae_pct": round(mae_pct, 2),
                "holding_days": (next_date - pos["entry_date"]).days,
                "entry_reason": pos["entry_reason"],
                "exit_reason": f"Regime Shift / Rotation to {regime_name}",
                "is_win": bool(pnl_inr > 0)
            })

            capital += exit_val
            del active_trades[sym]

        # Enter new positions
        for sym in target_symbols - current_symbols:
            entry_price = next_opens[sym]
            w = target_weights[sym]
            cost_basis = capital * w
            shares = cost_basis / entry_price if entry_price > 0 else 0.0

            active_trades[sym] = {
                "start_idx": i + 1,
                "regime_name": regime_name,
                "entry_date": next_date,
                "entry_price": entry_price,
                "weight": w,
                "cost_basis": cost_basis,
                "shares": shares,
                "entry_reason": f"{entry_reason_base} ({w*100:.0f}% Weight)"
            }

    # Final Liquidation at end of backtest
    last_date = dates[-1]
    for sym, pos in list(active_trades.items()):
        exit_price = closes.loc[last_date, sym]
        exit_val = pos["shares"] * exit_price
        pnl_inr = exit_val - pos["cost_basis"]
        pnl_pct = ((exit_price - pos["entry_price"]) / pos["entry_price"]) * 100.0

        completed_trades.append({
            "trade_id": len(completed_trades) + 1,
            "symbol": sym,
            "regime_name": pos["regime_name"],
            "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
            "entry_price": round(pos["entry_price"], 2),
            "allocated_cash_inr": round(pos["cost_basis"], 2),
            "allocation_weight_pct": round(pos["weight"] * 100.0, 1),
            "shares_qty": round(pos["shares"], 2),
            "exit_date": last_date.strftime("%Y-%m-%d"),
            "exit_price": round(exit_price, 2),
            "realized_pnl_inr": round(pnl_inr, 2),
            "pnl_pct": round(pnl_pct, 2),
            "peak_mfe_pct": round(pnl_pct, 2),
            "max_drawdown_mae_pct": 0.0,
            "holding_days": (last_date - pos["entry_date"]).days,
            "entry_reason": pos["entry_reason"],
            "exit_reason": "End of Backtest Final Liquidation",
            "is_win": bool(pnl_inr > 0)
        })

    trades_df = pd.DataFrame(completed_trades)

    # Output Files
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    excel_file = out_path / "etf_complete_trade_log_detailed.xlsx"
    csv_file = out_path / "etf_complete_trade_log_detailed.csv"

    try:
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            trades_df.to_excel(writer, sheet_name="Detailed ETF Trade Log", index=False)
        print(f"\n[+] DETAILED EXCEL TRADE LOG SAVED : {excel_file.resolve()}")
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_alt = out_path / f"etf_complete_trade_log_detailed_{ts}.xlsx"
        with pd.ExcelWriter(excel_alt, engine="openpyxl") as writer:
            trades_df.to_excel(writer, sheet_name="Detailed ETF Trade Log", index=False)
        print(f"\n[+] DETAILED EXCEL TRADE LOG SAVED TO ALT PATH : {excel_alt.resolve()}")

    trades_df.to_csv(csv_file, index=False)
    print(f"[+] CSV Detailed Trade Log saved : {csv_file.resolve()}")

    print("\n" + "=" * 90)
    print("SAMPLE DETAILED POSITION TRADE LOG (WITH ALLOCATIONS & REASONS)")
    print("=" * 90)
    cols = ["trade_id", "symbol", "entry_date", "entry_price", "allocation_weight_pct", "exit_date", "exit_price", "pnl_pct", "entry_reason", "exit_reason"]
    print(trades_df[cols].head(15).to_string(index=False))
    print("=" * 90)

    return trades_df


if __name__ == "__main__":
    generate_complete_trade_log()
