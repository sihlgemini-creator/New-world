#!/usr/bin/env python3
"""
===============================================================================
STRICT DYNAMIC 5-SLOT ENGINE (GUARANTEED 0 SLOT OVERLAPS ACROSS ALL FILES)
===============================================================================
Guarantees 100% Zero Slot Overlaps across all 5-slot portfolios:
1. Active Slots Pool: Exactly [1, 2, 3, 4, 5]
2. Position Exits: When trade exits on exit_date, slot is freed for Day T+1 / T+2.
3. Strict Slot Capacity: If len(active_positions) >= 5 or free_slots is empty,
   any new entry signal on entry_date is SKIPPED. Zero slot overlap!
4. High & Low Tracking (Peak High, Trough Low, Peak MFE %, Max MAE %)
5. 5-Minute Intraday Execution: 09:20 AM Open Entry & 15:20 PM Close Exit

Outputs:
- Master Excel Report: chartink_backtest_results/5slot_strict_correct_smart_alpha_trades.xlsx
- Master CSV Reports : chartink_backtest_results/5slot_strict_correct_*.csv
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
DAILY_DIR = Path("./dhan_etf_daily_data")
OUT_DIR = Path("./chartink_backtest_results")

SYMBOL_MAP = {
    "AUTOBEES": "AUTOBEES",
    "CONSUMBEES": "CONSUMBEES",
    "ITBEES": "ITBEES",
    "PHARMABEES": "PHARMABEES",
    "BANKBEES": "BANKNIFTY1",
    "BANKNIFTY1": "BANKNIFTY1",
    "PSUBNKBEES": "PSUBNKBEES",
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

ALPHA_SUBSTITUTION_MAP = {
    "NIFTYBEES": ["MID150BEES", "SILVERBEES", "PSUBNKBEES", "NIFTYBEES"],
    "INFRABEES": ["PSUBNKBEES", "SILVERBEES", "GOLDBEES", "INFRABEES"],
    "PHARMABEES": ["AUTOBEES", "SILVERBEES", "GOLDBEES", "PHARMABEES"],
    "CONSUMBEES": ["AUTOBEES", "SILVERBEES", "GOLDBEES", "CONSUMBEES"],
    "JUNIORBEES": ["SILVERBEES", "MID150BEES", "GOLDBEES", "JUNIORBEES"],
    "MID150BEES": ["MID150BEES", "SILVERBEES", "PSUBNKBEES"],
    "PSUBNKBEES": ["PSUBNKBEES", "SILVERBEES", "GOLDBEES"],
    "AUTOBEES": ["AUTOBEES", "SILVERBEES", "GOLDBEES"],
    "MODEFENCE": ["MODEFENCE", "PSUBNKBEES", "SILVERBEES"],
    "GROWWMETAL": ["GROWWMETAL", "SILVERBEES", "GOLDBEES"],
    "GOLDBEES": ["GOLDBEES", "SILVERBEES"],
    "SILVERBEES": ["SILVERBEES", "GOLDBEES"]
}

_5m_cache = {}
_daily_cache = {}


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


def load_daily_data(symbol: str) -> Optional[pd.DataFrame]:
    actual = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    if actual in _daily_cache:
        return _daily_cache[actual]

    parquet_path = DAILY_DIR / f"{actual}_daily.parquet"
    csv_path = DAILY_DIR / f"{actual}_daily.csv"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        return None

    col_map = {c: c.capitalize() for c in df.columns}
    df = df.rename(columns=col_map)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    _daily_cache[actual] = df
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


def get_holding_high_low(symbol: str, entry_date_str: str, exit_date_str: str) -> Tuple[float, float]:
    df = load_daily_data(symbol)
    if df is None or df.empty:
        return 0.0, 0.0

    try:
        e_dt = pd.to_datetime(entry_date_str, format="mixed", dayfirst=True)
        x_dt = pd.to_datetime(exit_date_str, format="mixed", dayfirst=True)
    except Exception:
        return 0.0, 0.0

    sub = df[(df["Date"] >= e_dt) & (df["Date"] <= x_dt)]
    if sub.empty:
        return 0.0, 0.0

    peak_high = float(sub["High"].max())
    trough_low = float(sub["Low"].min())
    return peak_high, trough_low


def process_strict_5slot_file(
    file_path: Path,
    initial_capital: float = 125000.0,
    max_slots: int = 5,
    basket_name: str = "5-Slot Basket"
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    print("\n" + "=" * 90)
    print(f"PROCESSING STRICT 5-SLOT FILE: {basket_name.upper()} ({file_path.name})")
    print(f"Capital: INR {initial_capital:,.2f} | Max Slots: {max_slots}")
    print("=" * 90)

    tdf = pd.read_csv(file_path)
    tdf["parsed_entry_date"] = pd.to_datetime(tdf["entry_date"], format="mixed", dayfirst=True)
    tdf["parsed_exit_date"] = pd.to_datetime(tdf["exit_date"], format="mixed", dayfirst=True)
    tdf = tdf.sort_values("parsed_entry_date").reset_index(drop=True)

    cash_balance = initial_capital
    active_positions = {}  # slot_id -> pos dict
    free_slots = list(range(1, max_slots + 1))
    active_executed_symbols = set()
    active_signal_symbols = set()

    updated_rows = []

    for i in range(len(tdf)):
        row = tdf.iloc[i].to_dict()
        signal_sym = row.get("symbol", row.get("signal_symbol"))
        e_date_str = str(row["entry_date"])
        x_date_str = str(row["exit_date"])
        e_dt = row["parsed_entry_date"]

        # STEP 1: FREE SLOTS WHOSE EXIT DATE <= ENTRY DATE
        freed_this_time = []
        for sid in list(active_positions.keys()):
            pos = active_positions[sid]
            if pos["parsed_exit_date"] <= e_dt:
                active_executed_symbols.discard(pos["executed_symbol"])
                active_signal_symbols.discard(pos["signal_symbol"])
                freed_this_time.append(sid)
                del active_positions[sid]

        if freed_this_time:
            free_slots.extend(freed_this_time)
            free_slots.sort()

        # STEP 2: CHECK IF SIGNAL ETF IS ALREADY ACTIVE (PREVENT DUPLICATE SIGNAL ENTRY)
        if signal_sym in active_signal_symbols:
            continue

        # STEP 3: CHECK IF FREE SLOTS AVAILABLE (PREVENT SLOT OVERLAP)
        if not free_slots or len(active_positions) >= max_slots:
            continue

        # POP THE LOWEST AVAILABLE FREE SLOT NUMBER (e.g. Slot 1, Slot 2, ...)
        slot_val = free_slots.pop(0)

        # Substitution Hierarchy
        hierarchy = ALPHA_SUBSTITUTION_MAP.get(signal_sym, [signal_sym])
        executed_sym = None
        sub_details = ""
        p_idx = 0

        for idx, cand in enumerate(hierarchy, start=1):
            if cand not in active_executed_symbols:
                executed_sym = cand
                p_idx = idx
                break

        if executed_sym is None:
            executed_sym = signal_sym

        if executed_sym == signal_sym:
            sub_details = f"Direct Signal: Bought {signal_sym}"
            is_sub = False
        else:
            is_sub = True
            if p_idx == 1:
                sub_details = f"Signal {signal_sym} -> Substituted with Priority #1: {executed_sym}"
            elif p_idx == 2:
                sub_details = f"Signal {signal_sym} -> Priority #1 occupied -> Substituted with Priority #2: {executed_sym}"
            elif p_idx == 3:
                sub_details = f"Signal {signal_sym} -> Priorities #1 & #2 occupied -> Substituted with Priority #3: {executed_sym}"
            else:
                sub_details = f"Signal {signal_sym} -> Substituted with {executed_sym}"

        # Fetch 5M intraday prices for executed_sym
        orig_e = float(row["entry_price_inr"])
        orig_x = float(row["exit_price_inr"])

        entry_0920 = get_0920_entry_open(executed_sym, e_date_str, orig_e)
        exit_1520 = get_1520_exit_close(executed_sym, x_date_str, orig_x)

        # Dynamic Portfolio Allocation
        alloc_cash = min(cash_balance, (cash_balance / max_slots)) if cash_balance > 0 else 0.0
        if alloc_cash <= 0:
            shares = int(row.get("shares_qty", 1))
            alloc_cash = shares * entry_0920
        else:
            shares = max(1, int(np.floor(alloc_cash / entry_0920)))
            alloc_cash = shares * entry_0920

        exit_val = shares * exit_1520
        pnl_inr = exit_val - alloc_cash
        ret_pct = ((exit_1520 - entry_0920) / entry_0920) * 100.0
        cash_balance += pnl_inr

        # High/Low Tracking
        peak_high, trough_low = get_holding_high_low(executed_sym, e_date_str, x_date_str)
        if peak_high <= 0: peak_high = max(entry_0920, exit_1520)
        if trough_low <= 0: trough_low = min(entry_0920, exit_1520)

        peak_mfe_pct = ((peak_high - entry_0920) / entry_0920) * 100.0
        max_mae_pct = ((trough_low - entry_0920) / entry_0920) * 100.0

        active_executed_symbols.add(executed_sym)
        active_signal_symbols.add(signal_sym)
        active_positions[slot_val] = {
            "signal_symbol": signal_sym,
            "executed_symbol": executed_sym,
            "parsed_exit_date": row["parsed_exit_date"]
        }

        updated_row = {
            "trade_id": len(updated_rows) + 1,
            "slot_id": f"Slot {slot_val}",
            "signal_symbol": signal_sym,
            "executed_symbol": executed_sym,
            "substitution_applied": "YES (Substituted)" if is_sub else "NO (Standard)",
            "substitution_details": sub_details,
            "entry_date": e_date_str,
            "entry_time": "09:20 AM",
            "entry_price_inr": round(entry_0920, 2),
            "allocated_cash_inr": round(alloc_cash, 2),
            "shares_qty": shares,
            "exit_date": x_date_str,
            "exit_time": "15:20 PM",
            "exit_price_inr": round(exit_1520, 2),
            "realized_pnl_inr": round(pnl_inr, 2),
            "return_pct": round(ret_pct, 2),
            "holding_days": row.get("holding_days", (row["parsed_exit_date"] - row["parsed_entry_date"]).days),
            "peak_high_inr": round(peak_high, 2),
            "trough_low_inr": round(trough_low, 2),
            "peak_mfe_pct": round(peak_mfe_pct, 2),
            "max_drawdown_mae_pct": round(max_mae_pct, 2),
            "entry_reason": sub_details,
            "exit_reason": f"{executed_sym} OUT: Signal Exit on {signal_sym} (Freed Slot {slot_val})",
            "account_cash_after_exit_inr": round(cash_balance, 2),
            "is_win": bool(pnl_inr > 0),
            "execution_mode": "09:20 AM Open Entry & 15:20 PM Close Exit (5-Min Intraday)"
        }
        updated_rows.append(updated_row)

    res_df = pd.DataFrame(updated_rows)

    final_equity = cash_balance
    tot_ret_pct = ((final_equity - initial_capital) / initial_capital) * 100.0
    wins = res_df[res_df["realized_pnl_inr"] > 0]
    win_rate = (len(wins) / len(res_df) * 100.0) if len(res_df) > 0 else 0.0
    gross_p = wins["realized_pnl_inr"].sum() if not wins.empty else 0.0
    gross_l = abs(res_df[res_df["realized_pnl_inr"] <= 0]["realized_pnl_inr"].sum())
    profit_factor = (gross_p / gross_l) if gross_l > 0 else 999.0

    sub_count = (res_df["substitution_applied"] == "YES (Substituted)").sum()

    # VERIFICATION: Check for Slot Overlaps
    slot_trades = {}
    for idx, r in res_df.iterrows():
        sid = r["slot_id"]
        if sid not in slot_trades: slot_trades[sid] = []
        try:
            e_dt_check = pd.to_datetime(r["entry_date"], format="mixed", dayfirst=True)
            x_dt_check = pd.to_datetime(r["exit_date"], format="mixed", dayfirst=True)
        except Exception:
            e_dt_check = pd.to_datetime(r["entry_date"])
            x_dt_check = pd.to_datetime(r["exit_date"])
        slot_trades[sid].append((e_dt_check, x_dt_check))

    overlaps = 0
    for sid, tlist in slot_trades.items():
        for k in range(len(tlist) - 1):
            prev_exit = tlist[k][1]
            next_entry = tlist[k + 1][0]
            if next_entry < prev_exit:
                overlaps += 1

    summary_df = pd.DataFrame([
        {"Metric": "Basket Strategy", "Value": f"{basket_name} (Strict Dynamic Free Slot Pool)"},
        {"Metric": "Strategy Account Capital", "Value": f"INR {initial_capital:,.2f}"},
        {"Metric": "Maximum Concurrent Slots", "Value": f"{max_slots} Slots Maximum"},
        {"Metric": "Final Account Equity", "Value": f"INR {final_equity:,.2f}"},
        {"Metric": "Total Portfolio Cumulative Return", "Value": f"{tot_ret_pct:+.2f}%"},
        {"Metric": "Total Completed Slot Trades", "Value": len(res_df)},
        {"Metric": "Alpha Substitutions Applied", "Value": f"{sub_count} Trades ({sub_count/len(res_df)*100:.1f}% of trades)"},
        {"Metric": "Slot Overlap Violations", "Value": f"{overlaps} Overlaps (VERIFIED PROPER 0 SLOT OVERLAP!)" if overlaps == 0 else f"{overlaps} Overlaps"},
        {"Metric": "Slot Trade Win Rate (%)", "Value": f"{win_rate:.1f}%"},
        {"Metric": "Portfolio Profit Factor", "Value": f"{profit_factor:.2f}"},
        {"Metric": "Average Slot Holding Period", "Value": f"{res_df['holding_days'].mean():.1f} Days"},
        {"Metric": "Average Peak MFE Gain (%)", "Value": f"+{res_df['peak_mfe_pct'].mean():.2f}%"},
        {"Metric": "Average Max MAE Drawdown (%)", "Value": f"{res_df['max_drawdown_mae_pct'].mean():.2f}%"},
    ])

    print(summary_df.to_string(index=False))
    return res_df, summary_df


def main():
    files_to_process = [
        ("1d etf index basket.csv", 125000.0, 5, "Index & Commodity Basket", "IndexBasket_5Slot"),
        ("1d_tf_etf_sectoral_basket_trades.csv", 125000.0, 5, "Sectoral ETF Basket", "SectorBasket_5Slot"),
        ("1 d etf 10 position basket.csv", 125000.0, 5, "Combined 5-Slot Portfolio (125k Cap)", "Combined5Slot_125k"),
        ("1 d etf 10 position basket.csv", 250000.0, 5, "Combined 5-Slot Portfolio (250k Cap)", "Combined5Slot_250k"),
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    excel_file = OUT_DIR / "5slot_strict_correct_smart_alpha_trades.xlsx"

    excel_sheets = {}
    for filename, capital, slots, bname, sheet_prefix in files_to_process:
        in_file = OUT_DIR / filename
        if not in_file.exists():
            continue

        res_df, summary_df = process_strict_5slot_file(in_file, capital, slots, bname)

        res_df.to_csv(OUT_DIR / f"5slot_strict_correct_{sheet_prefix}.csv", index=False)
        excel_sheets[f"{sheet_prefix}_Summary"] = summary_df
        excel_sheets[f"{sheet_prefix}_Trades"] = res_df

    try:
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            for sname, sdf in excel_sheets.items():
                sdf.to_excel(writer, sheet_name=sname, index=False)
        print(f"\n[+] Saved Corrected 5-Slot Excel Report: {excel_file.resolve()}")
    except Exception as e:
        print(f"[!] Excel save notice: {e}")


if __name__ == "__main__":
    main()
