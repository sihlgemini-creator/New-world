#!/usr/bin/env python3
"""
===============================================================================
5-MINUTE INTRADAY EXECUTION ENGINE (09:20 OPEN ENTRY & 15:20 CLOSE EXIT)
===============================================================================
Updates trade logs and portfolio backtest engines using 5-Minute Intraday Data
from `ETF_5M_EXCEL`:
- ENTRY PRICE : 09:20 AM Candle OPEN on entry_date
- EXIT PRICE  : 15:20 PM Candle CLOSE on exit_date

Updates files:
1. 1 d etf 10 position basket.csv & 1d_tf_etf_10slot_portfolio_trades.csv / .xlsx
2. 1d etf index basket.csv & 1d_tf_etf_index_basket_trades.csv / .xlsx
3. 1d_tf_etf_sectoral_basket_trades.csv / .xlsx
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")

DATA_5M_DIR = Path("./ETF_5M_EXCEL")
OUT_DIR = Path("./chartink_backtest_results")

SYMBOL_MAP = {
    "AUTOBEES": "AUTOBEES",
    "CONSUMBEES": "CONSUMBEES",
    "ITBEES": "ITBEES",
    "PHARMABEES": "PHARMABEES",
    "BANKBEES": "BANKNIFTY1",
    "BANKNIFTY1": "BANKNIFTY1",
    "PSUBNKBEES": "PSUBNKBEES",
    "DEFENCEBEES": "MODEFENCE",
    "MODEFENCE": "MODEFENCE",
    "INFRABEES": "INFRABEES",
    "GROWWMETAL": "GROWWMETAL",
    "MOREALTY": "MOREALTY",
    "NIFTYBEES": "NIFTYBEES",
    "JUNIORBEES": "JUNIORBEES",
    "MID150BEES": "MID150BEES",
    "SMALLCAP": "SMALLCAP",
    "GOLDBEES": "GOLDBEES",
    "SILVERBEES": "SILVERBEES",
}

_5m_cache = {}


def load_5m_data(symbol: str) -> Optional[pd.DataFrame]:
    actual = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    if actual in _5m_cache:
        return _5m_cache[actual]

    csv_path = DATA_5M_DIR / f"{actual}.csv"
    xlsx_path = DATA_5M_DIR / f"{actual}.xlsx"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
    elif xlsx_path.exists():
        df = pd.read_excel(xlsx_path)
    else:
        return None

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    df["time"] = df["timestamp"].dt.time
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    _5m_cache[actual] = df
    return df


def get_0920_entry_open(symbol: str, date_str: str, fallback_price: float) -> float:
    df = load_5m_data(symbol)
    if df is None or df.empty:
        return fallback_price

    try:
        f_date = pd.to_datetime(date_str, format="mixed", dayfirst=True).strftime("%Y-%m-%d")
    except Exception:
        f_date = str(date_str)

    day_df = df[df["date"] == f_date]
    if day_df.empty:
        return fallback_price

    t_target = pd.to_datetime("09:20:00").time()
    match = day_df[day_df["time"] >= t_target]
    if not match.empty:
        p = match.iloc[0]["open"]
        return float(p) if pd.notna(p) and p > 0 else fallback_price

    p = day_df.iloc[0]["open"]
    return float(p) if pd.notna(p) and p > 0 else fallback_price


def get_1520_exit_close(symbol: str, date_str: str, fallback_price: float) -> float:
    df = load_5m_data(symbol)
    if df is None or df.empty:
        return fallback_price

    try:
        f_date = pd.to_datetime(date_str, format="mixed", dayfirst=True).strftime("%Y-%m-%d")
    except Exception:
        f_date = str(date_str)

    day_df = df[df["date"] == f_date]
    if day_df.empty:
        return fallback_price

    t_target = pd.to_datetime("15:20:00").time()
    match = day_df[day_df["time"] <= t_target]
    if not match.empty:
        p = match.iloc[-1]["close"]
        return float(p) if pd.notna(p) and p > 0 else fallback_price

    p = day_df.iloc[-1]["close"]
    return float(p) if pd.notna(p) and p > 0 else fallback_price


def process_trade_log(file_path: Path, initial_capital: float, max_slots: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(f"\nProcessing 5-min execution for: {file_path.name}")
    tdf = pd.read_csv(file_path)

    # Sort trades chronologically by entry_date
    tdf["parsed_entry_date"] = pd.to_datetime(tdf["entry_date"], format="mixed", dayfirst=True)
    tdf["parsed_exit_date"] = pd.to_datetime(tdf["exit_date"], format="mixed", dayfirst=True)
    tdf = tdf.sort_values("parsed_entry_date").reset_index(drop=True)

    cash_balance = initial_capital
    updated_rows = []

    for i in range(len(tdf)):
        row = tdf.iloc[i].to_dict()
        sym = row["symbol"]
        e_date = row["entry_date"]
        x_date = row["exit_date"]

        orig_e = float(row["entry_price_inr"])
        orig_x = float(row["exit_price_inr"])

        # Fetch 5M intraday prices
        new_e = get_0920_entry_open(sym, e_date, orig_e)
        new_x = get_1520_exit_close(sym, x_date, orig_x)

        # Dynamic Sizing based on available capital / max_slots
        alloc_cash = min(cash_balance, (cash_balance / max_slots)) if cash_balance > 0 else 0.0
        if alloc_cash <= 0:
            shares = int(row.get("shares_qty", 1))
            alloc_cash = shares * new_e
        else:
            shares = max(1, int(np.floor(alloc_cash / new_e)))
            alloc_cash = shares * new_e

        exit_val = shares * new_x
        pnl_inr = exit_val - alloc_cash
        ret_pct = ((new_x - new_e) / new_e) * 100.0
        cash_balance += pnl_inr

        row["entry_time"] = "09:20 AM"
        row["entry_price_inr"] = round(new_e, 2)
        row["exit_time"] = "15:20 PM"
        row["exit_price_inr"] = round(new_x, 2)
        row["shares_qty"] = shares
        row["allocated_cash_inr"] = round(alloc_cash, 2)
        row["realized_pnl_inr"] = round(pnl_inr, 2)
        row["return_pct"] = round(ret_pct, 2)
        row["account_cash_after_exit_inr"] = round(cash_balance, 2)
        row["is_win"] = bool(pnl_inr > 0)
        row["execution_mode"] = "09:20 AM Open Entry & 15:20 PM Close Exit (5-Min Intraday)"
        updated_rows.append(row)

    res_df = pd.DataFrame(updated_rows)
    res_df = res_df.drop(columns=["parsed_entry_date", "parsed_exit_date"], errors="ignore")

    # Order columns logically with entry_time and exit_time prominent
    preferred_cols = [
        "trade_id", "slot_id", "symbol", "action", "entry_date", "entry_time", "entry_price_inr",
        "allocated_cash_inr", "shares_qty", "exit_date", "exit_time", "exit_price_inr",
        "realized_pnl_inr", "return_pct", "peak_mfe_pct", "max_drawdown_mae_pct", "holding_days",
        "entry_reason", "exit_reason", "account_cash_after_exit_inr", "is_win", "execution_mode"
    ]
    actual_cols = [c for c in preferred_cols if c in res_df.columns] + [c for c in res_df.columns if c not in preferred_cols]
    res_df = res_df[actual_cols]

    # Re-calculate Summary Metrics
    final_equity = cash_balance
    tot_ret_pct = ((final_equity - initial_capital) / initial_capital) * 100.0
    wins = res_df[res_df["realized_pnl_inr"] > 0]
    win_rate = (len(wins) / len(res_df) * 100.0) if len(res_df) > 0 else 0.0
    gross_p = wins["realized_pnl_inr"].sum() if not wins.empty else 0.0
    gross_l = abs(res_df[res_df["realized_pnl_inr"] <= 0]["realized_pnl_inr"].sum())
    profit_factor = (gross_p / gross_l) if gross_l > 0 else 999.0

    summary_df = pd.DataFrame([
        {"Metric": "Execution Engine", "Value": "09:20 AM Open Entry & 15:20 PM Close Exit (5-Min Intraday)"},
        {"Metric": "Strategy Account Capital", "Value": f"INR {initial_capital:,.2f}"},
        {"Metric": "Maximum Concurrent Slots", "Value": f"{max_slots} Slots Maximum"},
        {"Metric": "Final Account Equity", "Value": f"INR {final_equity:,.2f}"},
        {"Metric": "Total Portfolio Cumulative Return", "Value": f"{tot_ret_pct:+.2f}%"},
        {"Metric": "Total Completed Slot Trades", "Value": len(res_df)},
        {"Metric": "Slot Trade Win Rate (%)", "Value": f"{win_rate:.1f}%"},
        {"Metric": "Portfolio Profit Factor", "Value": f"{profit_factor:.2f}"},
        {"Metric": "Average Slot Holding Period", "Value": f"{res_df['holding_days'].mean():.1f} Days"},
    ])

    print(summary_df.to_string(index=False))
    return res_df, summary_df


def main():
    files_to_update = [
        ("1 d etf 10 position basket.csv", 250000.0, 10, "1d_tf_etf_10slot_portfolio_trades"),
        ("1d_tf_etf_10slot_portfolio_trades.csv", 250000.0, 10, "1d_tf_etf_10slot_portfolio_trades"),
        ("1d etf index basket.csv", 125000.0, 5, "1d_tf_etf_index_basket_trades"),
        ("1d_tf_etf_index_basket_trades.csv", 125000.0, 5, "1d_tf_etf_index_basket_trades"),
        ("1d_tf_etf_sectoral_basket_trades.csv", 125000.0, 5, "1d_tf_etf_sectoral_basket_trades"),
    ]

    for filename, capital, slots, base_out_name in files_to_update:
        in_path = OUT_DIR / filename
        if not in_path.exists():
            continue

        res_df, summary_df = process_trade_log(in_path, capital, slots)

        # Overwrite CSV file
        try:
            res_df.to_csv(in_path, index=False)
            print(f"[+] Updated CSV saved directly: {in_path.resolve()}")
        except PermissionError:
            alt_csv = OUT_DIR / f"5m_intraday_{filename}"
            res_df.to_csv(alt_csv, index=False)
            print(f"[!] Target CSV locked. Saved to ALT: {alt_csv.resolve()}")

        # Save to corresponding Excel file
        excel_path = OUT_DIR / f"{base_out_name}_5m_intraday.xlsx"
        try:
            with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
                summary_df.to_excel(writer, sheet_name="5M_Performance_Summary", index=False)
                res_df.to_excel(writer, sheet_name="All_5M_Trades_Log", index=False)
            print(f"[+] Updated Excel saved: {excel_path.resolve()}")
        except Exception as e:
            print(f"[!] Excel write notice: {e}")


if __name__ == "__main__":
    main()
