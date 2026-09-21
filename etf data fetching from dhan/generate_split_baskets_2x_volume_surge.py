#!/usr/bin/env python3
"""
===============================================================================
SPLIT ETF BASKETS ENGINE: +100% VOLUME SURGE (2.0x DOUBLE VOLUME)
===============================================================================
Splits the +100% Volume Surge (2.0x Double Volume) Strategy into TWO 5-Slot Baskets:

1. INDEX & COMMODITY BASKET:
   Universe: NIFTYBEES, MID150BEES, JUNIORBEES, GOLDBEES, SILVERBEES
   Capital : INR 125,000.00 (5 Slots Cap, 20% per slot)

2. SECTORAL BASKET:
   Universe: AUTOBEES, PHARMABEES, INFRABEES, PSUBNKBEES, MODEFENCE, GROWWMETAL
   Capital : INR 125,000.00 (5 Slots Cap, 20% per slot)

EXECUTION RULES:
- Chartink Filters : Close > SMA(30) AND Volume >= 2.0 * SMA(15) AND Open > Prev_Close
- Signal Date (t)  : Daily candle t confirmation.
- Entry Date (t+1) : Next Trading Day t+1 at 10:00 AM Open Price (5M intraday data).
- Exit Date (t_exit+1): Triggered when Close[t] < SMA(30)[t], executed at 10:00 AM Open on t+1.
- Detailed Log     : Explicit entry_reason and exit_reason fields added to every trade.

OUTPUT FILES (Saved in sma_etf_scan_results):
- index_basket_100pct_2x_volume_surge.csv / .xlsx
- sectoral_basket_100pct_2x_volume_surge.csv / .xlsx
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

INDEX_UNIVERSE = ["NIFTYBEES", "MID150BEES", "JUNIORBEES", "GOLDBEES", "SILVERBEES"]
SECTORAL_UNIVERSE = ["AUTOBEES", "PHARMABEES", "INFRABEES", "PSUBNKBEES", "MODEFENCE", "GROWWMETAL"]

DAILY_DATA_DIR = Path("e:/etf data fetching from dhan/dhan_etf_daily_data")
INTRADAY_5M_DIR = Path("e:/etf data fetching from dhan/ETF_5M_EXCEL")
OUTPUT_DIR = Path("e:/etf data fetching from dhan/sma_etf_scan_results")

CLOSE_SMA_PERIOD = 30
VOLUME_SMA_PERIOD = 15
SURGE_MULTIPLIER = 2.0  # 100% Volume Surge (Double Volume)
INITIAL_CAPITAL = 125000.0
MAX_CONCURRENT_SLOTS = 5

SYMBOL_MAP = {s: s for s in INDEX_UNIVERSE + SECTORAL_UNIVERSE}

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


def run_basket_2x_surge_simulation(
    basket_name: str,
    universe: List[str],
    initial_capital: float = 125000.0,
    max_slots: int = 5
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    print("\n" + "=" * 90)
    print(f"RUNNING {basket_name.upper()} SIMULATION (+100% / 2.0x DOUBLE VOLUME SURGE)")
    print(f"Capital: INR {initial_capital:,.2f} | Concurrent Slots: {max_slots}")
    print("=" * 90)

    etf_daily_data_map = {}
    for sym in universe:
        daily_df = fetch_daily_ohlcv_data(sym)
        if daily_df is None or len(daily_df) < CLOSE_SMA_PERIOD + 2:
            continue

        df = daily_df.copy()
        df["Symbol"] = sym
        df["Close_SMA_30"] = df["Close"].rolling(window=CLOSE_SMA_PERIOD).mean()
        df["Volume_SMA_15"] = df["Volume"].rolling(window=VOLUME_SMA_PERIOD).mean()
        df["Prev_Close"] = df["Close"].shift(1)

        df["Condition_1"] = df["Close"] > df["Close_SMA_30"]
        df["Condition_2"] = df["Volume"] >= (df["Volume_SMA_15"] * SURGE_MULTIPLIER)
        df["Condition_3"] = df["Open"] > df["Prev_Close"]

        df["Entry_Signal"] = df["Condition_1"] & df["Condition_2"] & df["Condition_3"]
        df["Exit_Signal"] = df["Close"] < df["Close_SMA_30"]

        etf_daily_data_map[sym] = df.set_index("Date")

    nifty_df = fetch_daily_ohlcv_data("NIFTYBEES").set_index("Date")
    dates = nifty_df.index
    n_dates = len(dates)

    cash_balance = initial_capital
    active_positions = {}
    completed_trades = []
    daily_equity_curve = []
    free_slots = list(range(1, max_slots + 1))

    for i in range(CLOSE_SMA_PERIOD + 2, n_dates - 1):
        curr_date = dates[i]
        next_date = dates[i + 1]

        portfolio_val = cash_balance
        for slot_id, pos in list(active_positions.items()):
            sym = pos["symbol"]
            if curr_date in etf_daily_data_map[sym].index:
                c_close = etf_daily_data_map[sym].loc[curr_date, "Close"]
                c_high = etf_daily_data_map[sym].loc[curr_date, "High"]
                c_low = etf_daily_data_map[sym].loc[curr_date, "Low"]

                pos["max_close_so_far"] = max(pos["max_close_so_far"], c_close)
                pos["peak_high"] = max(pos["peak_high"], c_high)
                pos["trough_low"] = min(pos["trough_low"], c_low)

                portfolio_val += pos["shares"] * c_close

        daily_equity_curve.append({"Date": curr_date, "Portfolio_Equity": portfolio_val})

        # STEP 1: EXITS (AT 10:00 AM OPEN ON NEXT DATE t+1 WHEN CLOSE[t] < SMA30[t])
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

                peak_high = pos["peak_high"]
                trough_low = pos["trough_low"]
                peak_mfe_pct = ((peak_high - entry_price) / entry_price) * 100.0
                max_mae_pct = ((trough_low - entry_price) / entry_price) * 100.0

                sig_d_str = pos["signal_date"].strftime("%Y-%m-%d")
                exit_sig_d_str = curr_date.strftime("%Y-%m-%d")

                completed_trades.append({
                    "trade_id": len(completed_trades) + 1,
                    "slot_id": f"Slot {slot_id}",
                    "symbol": sym,
                    "signal_date": sig_d_str,
                    "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
                    "entry_time": "10:00 AM",
                    "entry_price_inr": round(entry_price, 2),
                    "allocated_cash_inr": round(pos["cost_basis"], 2),
                    "shares_qty": pos["shares"],
                    "signal_day_volume": int(pos["signal_vol"]),
                    "signal_day_volume_sma15": int(pos["signal_vol_sma15"]),
                    "volume_surge_ratio": round(pos["signal_vol"] / pos["signal_vol_sma15"], 2) if pos["signal_vol_sma15"] > 0 else 0,
                    "exit_signal_date": exit_sig_d_str,
                    "exit_date": next_date.strftime("%Y-%m-%d"),
                    "exit_time": "10:00 AM",
                    "exit_price_inr": round(exit_price, 2),
                    "realized_pnl_inr": round(pnl_inr, 2),
                    "return_pct": round(pnl_pct, 2),
                    "holding_days": (next_date - pos["entry_date"]).days,
                    "peak_high_inr": round(peak_high, 2),
                    "trough_low_inr": round(trough_low, 2),
                    "peak_mfe_pct": round(peak_mfe_pct, 2),
                    "max_drawdown_mae_pct": round(max_mae_pct, 2),
                    "entry_reason": f"{sym} IN: Slot {slot_id} triggered on {sig_d_str} due to 3 Chartink Filters satisfied (Close>SMA30, Vol>2x SMA15, Open>PrevClose)",
                    "exit_reason": f"{sym} OUT: Slot {slot_id} freed on {exit_sig_d_str} due to Close ({c_close:.2f}) < SMA30 ({sma30_val:.2f}) breakdown satisfied",
                    "account_cash_after_exit_inr": round(cash_balance, 2),
                    "is_win": bool(pnl_inr > 0)
                })

                del active_positions[slot_id]
                slots_freed_today.append(slot_id)

        # STEP 2: ENTRIES (AT 10:00 AM OPEN ON NEXT DATE t+1 WHEN SIGNAL[t] == TRUE)
        if free_slots:
            active_symbols = set([pos["symbol"] for pos in active_positions.values()])
            candidates = []

            for sym in universe:
                if sym in active_symbols or sym not in etf_daily_data_map:
                    continue
                if curr_date not in etf_daily_data_map[sym].index or next_date not in etf_daily_data_map[sym].index:
                    continue

                if etf_daily_data_map[sym].loc[curr_date, "Entry_Signal"]:
                    candidates.append(sym)

            for sym in candidates:
                if not free_slots or len(active_positions) >= max_slots:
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

                alloc_cash = total_equity / max_slots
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

    # Final Liquidation at 10:00 AM on Last Date
    last_date = dates[-1]
    for slot_id, pos in list(active_positions.items()):
        sym = pos["symbol"]
        daily_open = etf_daily_data_map[sym].loc[last_date, "Open"] if last_date in etf_daily_data_map[sym].index else pos["entry_price"]
        exit_price = get_1000_open_price(sym, last_date, daily_open)
        exit_val = pos["shares"] * exit_price
        cash_balance += exit_val

        pnl_inr = exit_val - pos["cost_basis"]
        pnl_pct = ((exit_price - pos["entry_price"]) / pos["entry_price"]) * 100.0

        peak_high = pos["peak_high"]
        trough_low = pos["trough_low"]
        peak_mfe_pct = ((peak_high - pos["entry_price"]) / pos["entry_price"]) * 100.0
        max_mae_pct = ((trough_low - pos["entry_price"]) / pos["entry_price"]) * 100.0

        sig_d_str = pos["signal_date"].strftime("%Y-%m-%d")
        exit_sig_d_str = last_date.strftime("%Y-%m-%d")

        completed_trades.append({
            "trade_id": len(completed_trades) + 1,
            "slot_id": f"Slot {slot_id}",
            "symbol": sym,
            "signal_date": sig_d_str,
            "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
            "entry_time": "10:00 AM",
            "entry_price_inr": round(pos["entry_price"], 2),
            "allocated_cash_inr": round(pos["cost_basis"], 2),
            "shares_qty": pos["shares"],
            "signal_day_volume": int(pos["signal_vol"]),
            "signal_day_volume_sma15": int(pos["signal_vol_sma15"]),
            "volume_surge_ratio": round(pos["signal_vol"] / pos["signal_vol_sma15"], 2) if pos["signal_vol_sma15"] > 0 else 0,
            "exit_signal_date": exit_sig_d_str,
            "exit_date": last_date.strftime("%Y-%m-%d"),
            "exit_time": "10:00 AM",
            "exit_price_inr": round(exit_price, 2),
            "realized_pnl_inr": round(pnl_inr, 2),
            "return_pct": round(pnl_pct, 2),
            "holding_days": (last_date - pos["entry_date"]).days,
            "peak_high_inr": round(peak_high, 2),
            "trough_low_inr": round(trough_low, 2),
            "peak_mfe_pct": round(peak_mfe_pct, 2),
            "max_drawdown_mae_pct": round(max_mae_pct, 2),
            "entry_reason": f"{sym} IN: Slot {slot_id} triggered on {sig_d_str} due to 3 Chartink Filters satisfied (Close>SMA30, Vol>2x SMA15, Open>PrevClose)",
            "exit_reason": f"{sym} OUT: End of Backtest Liquidation on {exit_sig_d_str}",
            "account_cash_after_exit_inr": round(cash_balance, 2),
            "is_win": bool(pnl_inr > 0)
        })

    trades_df = pd.DataFrame(completed_trades)
    equity_df = pd.DataFrame(daily_equity_curve).set_index("Date")

    final_equity = cash_balance
    start_d = equity_df.index[0]
    end_d = equity_df.index[-1]
    years = (end_d - start_d).days / 365.25

    tot_ret_pct = ((final_equity - initial_capital) / initial_capital) * 100.0
    cagr_pct = (((final_equity / initial_capital) ** (1.0 / years)) - 1.0) * 100.0

    curve = equity_df["Portfolio_Equity"]
    max_dd_pct = ((curve - curve.cummax()) / curve.cummax() * 100.0).min()

    nifty_start = nifty_df.loc[start_d, "Open"] if start_d in nifty_df.index else nifty_df["Open"].iloc[0]
    nifty_end = nifty_df.loc[end_d, "Close"] if end_d in nifty_df.index else nifty_df["Close"].iloc[-1]
    nifty_ret_pct = ((nifty_end - nifty_start) / nifty_start) * 100.0

    wins = trades_df[trades_df["realized_pnl_inr"] > 0]
    win_rate = (len(wins) / len(trades_df) * 100.0) if len(trades_df) > 0 else 0.0
    gross_p = wins["realized_pnl_inr"].sum() if not wins.empty else 0.0
    gross_l = abs(trades_df[trades_df["realized_pnl_inr"] <= 0]["realized_pnl_inr"].sum())
    profit_factor = (gross_p / gross_l) if gross_l > 0 else 999.0

    summary_df = pd.DataFrame([
        {"Metric": "Basket Name", "Value": basket_name},
        {"Metric": "Volume Requirement", "Value": "Volume >= 2.0x SMA15 (+100% Double Volume)"},
        {"Metric": "Execution Model", "Value": "10:00 AM Entry & 10:00 AM Exit (Next Day Open)"},
        {"Metric": "Strategy Account Capital", "Value": f"INR {initial_capital:,.2f}"},
        {"Metric": "Maximum Concurrent Slots", "Value": f"{max_slots} Slots Maximum"},
        {"Metric": "Final Account Equity", "Value": f"INR {final_equity:,.2f}"},
        {"Metric": "Total Portfolio Cumulative Return", "Value": f"{tot_ret_pct:+.2f}%"},
        {"Metric": "Portfolio Compound Annual CAGR", "Value": f"{cagr_pct:.2f}% per year"},
        {"Metric": "Maximum Portfolio Drawdown", "Value": f"{max_dd_pct:.2f}%"},
        {"Metric": "Total Completed Slot Trades", "Value": len(trades_df)},
        {"Metric": "Slot Trade Win Rate (%)", "Value": f"{win_rate:.1f}%"},
        {"Metric": "Portfolio Profit Factor", "Value": f"{profit_factor:.2f}"},
        {"Metric": "Average Slot Holding Period", "Value": f"{trades_df['holding_days'].mean():.1f} Days"},
        {"Metric": "Average Peak MFE Gain (%)", "Value": f"+{trades_df['peak_mfe_pct'].mean():.2f}%"},
        {"Metric": "Average Max MAE Drawdown (%)", "Value": f"{trades_df['max_drawdown_mae_pct'].mean():.2f}%"},
        {"Metric": "Benchmark Nifty 50 Return", "Value": f"{nifty_ret_pct:+.2f}%"},
        {"Metric": "NET STRATEGY ALPHA / OUTPERFORMANCE", "Value": f"{tot_ret_pct - nifty_ret_pct:+.2f}% Net Alpha over Nifty 50!"},
    ])

    print(summary_df.to_string(index=False))
    return trades_df, summary_df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Index & Commodity Basket (+100% / 2.0x Double Volume)
    idx_trades, idx_summary = run_basket_2x_surge_simulation("Index & Commodity ETF Basket", INDEX_UNIVERSE)
    idx_excel = OUTPUT_DIR / "index_basket_100pct_2x_volume_surge.xlsx"
    idx_csv = OUTPUT_DIR / "index_basket_100pct_2x_volume_surge.csv"
    idx_trades.to_csv(idx_csv, index=False)
    with pd.ExcelWriter(idx_excel, engine="openpyxl") as writer:
        idx_summary.to_excel(writer, sheet_name="Index_2x_Summary", index=False)
        idx_trades.to_excel(writer, sheet_name="Index_2x_Trades", index=False)

    # 2. Sectoral Basket (+100% / 2.0x Double Volume)
    sec_trades, sec_summary = run_basket_2x_surge_simulation("Sectoral ETF Basket", SECTORAL_UNIVERSE)
    sec_excel = OUTPUT_DIR / "sectoral_basket_100pct_2x_volume_surge.xlsx"
    sec_csv = OUTPUT_DIR / "sectoral_basket_100pct_2x_volume_surge.csv"
    sec_trades.to_csv(sec_csv, index=False)
    with pd.ExcelWriter(sec_excel, engine="openpyxl") as writer:
        sec_summary.to_excel(writer, sheet_name="Sectoral_2x_Summary", index=False)
        sec_trades.to_excel(writer, sheet_name="Sectoral_2x_Trades", index=False)

    print(f"\n[+] Saved Index Basket 2.0x Volume Surge Excel: {idx_excel.resolve()}")
    print(f"[+] Saved Sectoral Basket 2.0x Volume Surge Excel: {sec_excel.resolve()}")


if __name__ == "__main__":
    main()
