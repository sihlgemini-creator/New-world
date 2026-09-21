#!/usr/bin/env python3
"""
===============================================================================
2X / DOUBLE VOLUME SURGE TEST ENGINE (+0%, +50%, +75%, +100% [2x], +150%, +200%)
===============================================================================
Tests Volume Surge Multipliers:
- +0% Surge (1.0x)  : Volume > SMA15 * 1.00 (Standard)
- +50% Surge (1.5x) : Volume > SMA15 * 1.50 (e.g. 70,213 -> 105,319)
- +75% Surge (1.75x): Volume > SMA15 * 1.75 (e.g. 70,213 -> 122,872)
- +100% Surge (2.0x): Volume > SMA15 * 2.00 (DOUBLE VOLUME: e.g. 70,213 -> 140,426)
- +150% Surge (2.5x): Volume > SMA15 * 2.50 (e.g. 70,213 -> 175,532)
- +200% Surge (3.0x): Volume > SMA15 * 3.00 (TRIPLE VOLUME: e.g. 70,213 -> 210,639)

Execution Model:
- Signal Date (t)  : Evaluated on completed daily candles.
- Entry Date (t+1) : Executed on Next Trading Day at 10:00 AM Open Price (5M intraday data).
- Exit Date (t_exit+1): Close[t] < SMA(Close, 30)[t], executed on Next Trading Day at 10:00 AM Open.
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

ETF_UNIVERSE = [
    "AUTOBEES", "PHARMABEES", "NIFTYBEES", "MID150BEES", "INFRABEES",
    "PSUBNKBEES", "GOLDBEES", "SILVERBEES", "MODEFENCE", "GROWWMETAL", "JUNIORBEES"
]

DAILY_DATA_DIR = Path("e:/etf data fetching from dhan/dhan_etf_daily_data")
INTRADAY_5M_DIR = Path("e:/etf data fetching from dhan/ETF_5M_EXCEL")
OUTPUT_DIR = Path("e:/etf data fetching from dhan/sma_etf_scan_results")

CLOSE_SMA_PERIOD = 30
VOLUME_SMA_PERIOD = 15
INITIAL_CAPITAL = 250000.0
MAX_CONCURRENT_SLOTS = 5

SYMBOL_MAP = {s: s for s in ETF_UNIVERSE}

_5m_cache = {}
_daily_cache = {}


def fetch_daily_ohlcv_data(symbol: str) -> Optional[pd.DataFrame]:
    actual_sym = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    if actual_sym in _daily_cache:
        return _daily_cache[actual_sym]

    parquet_path = DAILY_DATA_DIR / f"{actual_sym}_daily.parquet"
    csv_path = DAILY_DATA_DIR / f"{actual_sym}_daily.csv"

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

    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    _daily_cache[actual_sym] = df
    return df


def fetch_5m_intraday_data(symbol: str) -> Optional[pd.DataFrame]:
    actual_sym = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    if actual_sym in _5m_cache:
        return _5m_cache[actual_sym]

    csv_path = INTRADAY_5M_DIR / f"{actual_sym}.csv"
    xlsx_path = INTRADAY_5M_DIR / f"{actual_sym}.xlsx"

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

    _5m_cache[actual_sym] = df
    return df


def get_1000_open_price(symbol: str, date_obj: Any, fallback_price: float) -> float:
    df = fetch_5m_intraday_data(symbol)
    if df is None or df.empty:
        return fallback_price

    try:
        f_date = pd.to_datetime(date_obj, format="mixed").strftime("%Y-%m-%d")
    except Exception:
        f_date = str(date_obj)

    day_df = df[df["date"] == f_date]
    if day_df.empty:
        return fallback_price

    t_target = pd.to_datetime("10:00:00").time()
    match = day_df[day_df["time"] >= t_target]
    if not match.empty:
        p = match.iloc[0]["open"]
        return float(p) if pd.notna(p) and p > 0 else fallback_price

    p = day_df.iloc[0]["open"]
    return float(p) if pd.notna(p) and p > 0 else fallback_price


def run_volume_surge_backtest(surge_pct: float) -> Tuple[Dict[str, Any], pd.DataFrame]:
    multiplier = 1.0 + (surge_pct / 100.0)

    etf_daily_data_map = {}
    all_signals = []

    for sym in ETF_UNIVERSE:
        daily_df = fetch_daily_ohlcv_data(sym)
        if daily_df is None or len(daily_df) < CLOSE_SMA_PERIOD + 2:
            continue

        df = daily_df.copy()
        df["Symbol"] = sym
        df["Close_SMA_30"] = df["Close"].rolling(window=CLOSE_SMA_PERIOD).mean()
        df["Volume_SMA_15"] = df["Volume"].rolling(window=VOLUME_SMA_PERIOD).mean()
        df["Prev_Close"] = df["Close"].shift(1)

        df["Condition_1"] = df["Close"] > df["Close_SMA_30"]
        df["Condition_2"] = df["Volume"] >= (df["Volume_SMA_15"] * multiplier)
        df["Condition_3"] = df["Open"] > df["Prev_Close"]

        df["Entry_Signal"] = df["Condition_1"] & df["Condition_2"] & df["Condition_3"]
        df["Exit_Signal"] = df["Close"] < df["Close_SMA_30"]

        etf_daily_data_map[sym] = df.set_index("Date")
        sig_rows = df[df["Entry_Signal"] == True]
        if not sig_rows.empty:
            all_signals.append(sig_rows)

    signals_df = pd.concat(all_signals, ignore_index=True) if all_signals else pd.DataFrame()
    total_signals_count = len(signals_df)

    nifty_df = fetch_daily_ohlcv_data("NIFTYBEES").set_index("Date")
    dates = nifty_df.index
    n_dates = len(dates)

    cash_balance = INITIAL_CAPITAL
    active_positions = {}
    completed_trades = []
    free_slots = list(range(1, MAX_CONCURRENT_SLOTS + 1))

    for i in range(CLOSE_SMA_PERIOD + 2, n_dates - 1):
        curr_date = dates[i]
        next_date = dates[i + 1]

        for slot_id, pos in list(active_positions.items()):
            sym = pos["symbol"]
            if curr_date in etf_daily_data_map[sym].index:
                c_close = etf_daily_data_map[sym].loc[curr_date, "Close"]
                c_high = etf_daily_data_map[sym].loc[curr_date, "High"]
                c_low = etf_daily_data_map[sym].loc[curr_date, "Low"]

                pos["max_close_so_far"] = max(pos["max_close_so_far"], c_close)
                pos["peak_high"] = max(pos["peak_high"], c_high)
                pos["trough_low"] = min(pos["trough_low"], c_low)

        # EXITS
        slots_freed_today = []
        for slot_id in list(active_positions.keys()):
            pos = active_positions[slot_id]
            sym = pos["symbol"]

            if curr_date not in etf_daily_data_map[sym].index or next_date not in etf_daily_data_map[sym].index:
                continue

            c_close = etf_daily_data_map[sym].loc[curr_date, "Close"]
            sma30_val = etf_daily_data_map[sym].loc[curr_date, "Close_SMA_30"]
            entry_price = pos["entry_price"]

            if c_close < sma30_val:
                daily_open = etf_daily_data_map[sym].loc[next_date, "Open"]
                exit_price = get_1000_open_price(sym, next_date, daily_open)
                exit_val = pos["shares"] * exit_price
                cash_balance += exit_val

                pnl_inr = exit_val - pos["cost_basis"]
                pnl_pct = ((exit_price - entry_price) / entry_price) * 100.0

                completed_trades.append({
                    "trade_id": len(completed_trades) + 1,
                    "slot_id": f"Slot {slot_id}",
                    "symbol": sym,
                    "signal_date": pos["signal_date"].strftime("%Y-%m-%d"),
                    "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
                    "entry_time": "10:00 AM",
                    "entry_price_inr": round(entry_price, 2),
                    "allocated_cash_inr": round(pos["cost_basis"], 2),
                    "shares_qty": pos["shares"],
                    "signal_day_volume": int(pos["signal_vol"]),
                    "signal_day_volume_sma15": int(pos["signal_vol_sma15"]),
                    "volume_surge_ratio": round(pos["signal_vol"] / pos["signal_vol_sma15"], 2) if pos["signal_vol_sma15"] > 0 else 0,
                    "exit_date": next_date.strftime("%Y-%m-%d"),
                    "exit_time": "10:00 AM",
                    "exit_price_inr": round(exit_price, 2),
                    "realized_pnl_inr": round(pnl_inr, 2),
                    "return_pct": round(pnl_pct, 2),
                    "holding_days": (next_date - pos["entry_date"]).days,
                    "is_win": bool(pnl_inr > 0),
                    "volume_multiplier": f"{multiplier:.2f}x (+{surge_pct:.0f}%)"
                })

                del active_positions[slot_id]
                slots_freed_today.append(slot_id)

        # ENTRIES
        if free_slots:
            active_symbols = set([pos["symbol"] for pos in active_positions.values()])
            candidates = []

            for sym in ETF_UNIVERSE:
                if sym in active_symbols or sym not in etf_daily_data_map:
                    continue
                if curr_date not in etf_daily_data_map[sym].index or next_date not in etf_daily_data_map[sym].index:
                    continue

                if etf_daily_data_map[sym].loc[curr_date, "Entry_Signal"]:
                    candidates.append(sym)

            for sym in candidates:
                if not free_slots or len(active_positions) >= MAX_CONCURRENT_SLOTS:
                    break

                daily_open = etf_daily_data_map[sym].loc[next_date, "Open"]
                entry_price = get_1000_open_price(sym, next_date, daily_open)
                if entry_price <= 0:
                    continue

                total_equity = cash_balance + sum([
                    p["shares"] * etf_daily_data_map[p["symbol"]].loc[curr_date, "Close"]
                    for p in active_positions.values()
                    if curr_date in etf_daily_data_map[p["symbol"]].index
                ])

                alloc_cash = total_equity / MAX_CONCURRENT_SLOTS
                if alloc_cash > cash_balance:
                    alloc_cash = cash_balance
                if alloc_cash <= 0:
                    continue

                shares = int(np.floor(alloc_cash / entry_price))
                if shares <= 0:
                    continue

                actual_cost = shares * entry_price
                cash_balance -= actual_cost

                slot_id = free_slots.pop(0)

                active_positions[slot_id] = {
                    "symbol": sym,
                    "signal_date": curr_date,
                    "entry_date": next_date,
                    "entry_price": entry_price,
                    "shares": shares,
                    "cost_basis": actual_cost,
                    "max_close_so_far": etf_daily_data_map[sym].loc[curr_date, "Close"],
                    "peak_high": etf_daily_data_map[sym].loc[curr_date, "High"],
                    "trough_low": etf_daily_data_map[sym].loc[curr_date, "Low"],
                    "signal_vol": etf_daily_data_map[sym].loc[curr_date, "Volume"],
                    "signal_vol_sma15": etf_daily_data_map[sym].loc[curr_date, f"Volume_SMA_{VOLUME_SMA_PERIOD}"],
                }

        if slots_freed_today:
            free_slots.extend(slots_freed_today)
            free_slots.sort()

    # Final Liquidation
    last_date = dates[-1]
    for slot_id, pos in list(active_positions.items()):
        sym = pos["symbol"]
        daily_open = etf_daily_data_map[sym].loc[last_date, "Open"] if last_date in etf_daily_data_map[sym].index else pos["entry_price"]
        exit_price = get_1000_open_price(sym, last_date, daily_open)
        exit_val = pos["shares"] * exit_price
        cash_balance += exit_val

        pnl_inr = exit_val - pos["cost_basis"]
        pnl_pct = ((exit_price - pos["entry_price"]) / pos["entry_price"]) * 100.0

        completed_trades.append({
            "trade_id": len(completed_trades) + 1,
            "slot_id": f"Slot {slot_id}",
            "symbol": sym,
            "signal_date": pos["signal_date"].strftime("%Y-%m-%d"),
            "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
            "entry_time": "10:00 AM",
            "entry_price_inr": round(pos["entry_price"], 2),
            "allocated_cash_inr": round(pos["cost_basis"], 2),
            "shares_qty": pos["shares"],
            "signal_day_volume": int(pos["signal_vol"]),
            "signal_day_volume_sma15": int(pos["signal_vol_sma15"]),
            "volume_surge_ratio": round(pos["signal_vol"] / pos["signal_vol_sma15"], 2) if pos["signal_vol_sma15"] > 0 else 0,
            "exit_date": last_date.strftime("%Y-%m-%d"),
            "exit_time": "10:00 AM",
            "exit_price_inr": round(exit_price, 2),
            "realized_pnl_inr": round(pnl_inr, 2),
            "return_pct": round(pnl_pct, 2),
            "holding_days": (last_date - pos["entry_date"]).days,
            "is_win": bool(pnl_inr > 0),
            "volume_multiplier": f"{multiplier:.2f}x (+{surge_pct:.0f}%)"
        })

    trades_df = pd.DataFrame(completed_trades)
    final_equity = cash_balance
    tot_ret_pct = ((final_equity - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0

    wins = trades_df[trades_df["is_win"] == True]
    win_rate = (len(wins) / len(trades_df) * 100.0) if len(trades_df) > 0 else 0.0

    gross_p = wins["realized_pnl_inr"].sum() if not wins.empty else 0.0
    gross_l = abs(trades_df[trades_df["is_win"] == False]["realized_pnl_inr"].sum())
    profit_factor = (gross_p / gross_l) if gross_l > 0 else 999.0

    metrics = {
        "Surge Threshold": f"+{surge_pct:.0f}% ({multiplier:.2f}x)",
        "Volume Requirement": f"Volume >= {multiplier:.2f} * SMA15",
        "Example (If Avg Vol=70,213)": f"{int(70213 * multiplier):,}",
        "Total Valid Signals": total_signals_count,
        "Total Backtest Trades": len(trades_df),
        "Final Account Equity (INR)": round(final_equity, 2),
        "Total Return (%)": round(tot_ret_pct, 2),
        "Win Rate (%)": round(win_rate, 1),
        "Profit Factor": round(profit_factor, 2),
        "Avg Holding Period (Days)": round(trades_df["holding_days"].mean(), 1) if not trades_df.empty else 0.0
    }

    return metrics, trades_df


def main():
    thresholds = [0.0, 50.0, 75.0, 100.0, 150.0, 200.0]
    results = []
    all_trade_logs = {}

    print("\n" + "=" * 110)
    print("VOLUME MULTIPLIER COMPARISON: +0% (1x), +50% (1.5x), +75% (1.75x), +100% (2x DOUBLE), +150% (2.5x), +200% (3x)")
    print("=" * 110)

    for thresh in thresholds:
        metrics, trades_df = run_volume_surge_backtest(thresh)
        results.append(metrics)
        all_trade_logs[thresh] = trades_df

    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))
    print("=" * 110 + "\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    excel_file = OUTPUT_DIR / "volume_multiplier_2x_comparison.xlsx"
    csv_100pct_file = OUTPUT_DIR / "sma_etf_trades_100pct_2x_volume_surge.csv"
    excel_100pct_file = OUTPUT_DIR / "sma_etf_trades_100pct_2x_volume_surge.xlsx"

    # Save 100% (2x Double Volume) Trades Log
    trades_100pct = all_trade_logs[100.0]
    trades_100pct.to_csv(csv_100pct_file, index=False)
    with pd.ExcelWriter(excel_100pct_file, engine="openpyxl") as writer:
        trades_100pct.to_excel(writer, sheet_name="Double_Volume_2x_Trades", index=False)

    try:
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Surge_Multipliers_Summary", index=False)
            for thresh in thresholds:
                sheet_lbl = f"Trades_{int(thresh)}pct_Surge"
                all_trade_logs[thresh].to_excel(writer, sheet_name=sheet_lbl[:31], index=False)
        print(f"[+] Saved Volume Multipliers Comparison Excel Report: {excel_file.resolve()}")
        print(f"[+] Saved 100% (2x Double Volume) Trades CSV: {csv_100pct_file.resolve()}")
    except Exception as e:
        print(f"[!] Excel save notice: {e}")


if __name__ == "__main__":
    main()
