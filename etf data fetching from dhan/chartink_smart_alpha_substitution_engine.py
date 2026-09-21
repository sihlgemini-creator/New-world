#!/usr/bin/env python3
"""
===============================================================================
CHARTINK SMART ALPHA SUBSTITUTION & ROTATION PORTFOLIO ENGINE
===============================================================================
Production-grade engine implementing Dynamic Alpha Substitution:
- When a low-alpha / index ETF (e.g. NIFTYBEES, INFRABEES, PHARMABEES) triggers
  a 3-Chartink GREEN signal, the strategy substitutes the trade with the #1 Top 
  Alpha Generator (e.g. MID150BEES, PSUBNKBEES, SILVERBEES, GOLDBEES).

Rules & Setup:
1. Basket 1: Index & Commodity (5 slots, ₹1,25,000 INR)
2. Basket 2: Sectoral (5 slots, ₹1,25,000 INR)
3. Combined Portfolio: 10 slots, ₹2,50,000 INR
4. Intraday Execution: 09:20 AM Open Entry & 15:20 PM Close Exit (5M Data)
5. Supertrend(10, 3.5) Exit Trail + Trailing Profit Lock (+10% Peak -> +2% Floor)
6. No Same-Day Exit & Entry (Slot freed on Day T+1, available for Day T+2 entry)

Outputs:
- Excel Report: chartink_backtest_results/smart_alpha_substitution_trades.xlsx
- CSV Report  : chartink_backtest_results/smart_alpha_substitution_trades.csv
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

# Empirical Top Alpha Substitution Table (When signal ETF triggers, map to Top Alpha Leaders)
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

INDEX_BASKET_UNIVERSE = ["NIFTYBEES", "MID150BEES", "JUNIORBEES", "GOLDBEES", "SILVERBEES"]
SECTORAL_BASKET_UNIVERSE = ["AUTOBEES", "CONSUMBEES", "PHARMABEES", "PSUBNKBEES", "MODEFENCE", "INFRABEES", "GROWWMETAL"]
COMBINED_UNIVERSE = INDEX_BASKET_UNIVERSE + SECTORAL_BASKET_UNIVERSE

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


def get_0920_entry_open(symbol: str, date_obj: Any, fallback_price: float) -> float:
    df = load_5m_data(symbol)
    if df is None or df.empty:
        return fallback_price
    try:
        f_date = pd.to_datetime(date_obj, format="mixed").strftime("%Y-%m-%d")
    except Exception:
        f_date = str(date_obj)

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


def get_1520_exit_close(symbol: str, date_obj: Any, fallback_price: float) -> float:
    df = load_5m_data(symbol)
    if df is None or df.empty:
        return fallback_price
    try:
        f_date = pd.to_datetime(date_obj, format="mixed").strftime("%Y-%m-%d")
    except Exception:
        f_date = str(date_obj)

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


def calculate_indicators(df: pd.DataFrame, st_multiplier: float = 3.5) -> pd.DataFrame:
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)

    if n < 50:
        return df

    period = 10
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    atr = np.zeros(n)
    atr[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    hl2 = (high + low) / 2.0
    basic_ub = hl2 + (st_multiplier * atr)
    basic_lb = hl2 - (st_multiplier * atr)

    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    supertrend = np.zeros(n)
    direction = np.zeros(n)

    for i in range(n):
        if i < period - 1:
            continue
        if i == period - 1:
            final_ub[i] = basic_ub[i]
            final_lb[i] = basic_lb[i]
            direction[i] = 1 if close[i] > final_ub[i] else -1
            supertrend[i] = final_lb[i] if direction[i] == 1 else final_ub[i]
            continue

        final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]) else final_ub[i - 1]
        final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]) else final_lb[i - 1]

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

    df["SMA50"] = df["Close"].rolling(window=50).mean()
    df["Volume_SMA16"] = df["Volume"].rolling(window=16).mean()
    df["Entry_Signal"] = (df["Supertrend_Direction"] == 1) & (df["Close"] > df["SMA50"]) & (df["Volume"] > df["Volume_SMA16"])

    return df


def run_smart_alpha_substitution_engine(
    universe: List[str],
    basket_name: str,
    initial_capital: float = 250000.0,
    max_slots: int = 10,
    enable_substitution: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    print("\n" + "=" * 90)
    mode_label = "WITH SMART ALPHA SUBSTITUTION" if enable_substitution else "STANDARD EXECUTION"
    print(f"RUNNING {basket_name.upper()} ({mode_label}) | Capital: INR {initial_capital:,.2f} | Slots: {max_slots}")
    print("=" * 90)

    nifty_df = load_daily_data("NIFTYBEES")
    nifty_df = calculate_indicators(nifty_df, st_multiplier=3.5).set_index("Date")

    etf_data = {}
    for sym in COMBINED_UNIVERSE:
        try:
            df = load_daily_data(sym)
            df = calculate_indicators(df, st_multiplier=3.5)
            etf_data[sym] = df.set_index("Date")
        except Exception:
            pass

    dates = nifty_df.index
    n_dates = len(dates)

    cash_balance = initial_capital
    active_positions = {}
    completed_trades = []
    daily_equity_curve = []
    slot_last_owner = {}
    free_slots = list(range(1, max_slots + 1))

    for i in range(50, n_dates - 1):
        curr_date = dates[i]
        next_date = dates[i + 1]

        portfolio_val = cash_balance
        for slot_id, pos in list(active_positions.items()):
            sym = pos["symbol"]
            if curr_date in etf_data[sym].index:
                c_price = etf_data[sym].loc[curr_date, "Close"]
                pos["max_close_so_far"] = max(pos["max_close_so_far"], c_price)
                portfolio_val += pos["shares"] * c_price

        daily_equity_curve.append({"Date": curr_date, "Portfolio_Equity": portfolio_val})

        # STEP 1: EXITS
        slots_freed_this_candle = []
        for slot_id in list(active_positions.keys()):
            pos = active_positions[slot_id]
            sym = pos["symbol"]
            if curr_date not in etf_data[sym].index or next_date not in etf_data[sym].index:
                continue

            c_price = etf_data[sym].loc[curr_date, "Close"]
            st_dir = etf_data[sym].loc[curr_date, "Supertrend_Direction"]
            entry_price = pos["entry_price"]

            peak_close_gain_pct = ((pos["max_close_so_far"] - entry_price) / entry_price) * 100.0
            profit_floor_price = entry_price * 1.02

            should_exit = False
            exit_reason = ""

            if st_dir == -1:
                should_exit = True
                exit_reason = "Supertrend RED Exit"
            elif peak_close_gain_pct >= 10.0 and c_price <= profit_floor_price:
                should_exit = True
                exit_reason = "Trailing Profit Lock (+10% Peak -> +2% Floor)"

            if should_exit:
                daily_open = etf_data[sym].loc[next_date, "Open"]
                exit_price = get_1520_exit_close(sym, next_date, daily_open)
                exit_val = pos["shares"] * exit_price
                cash_balance += exit_val

                pnl_inr = exit_val - pos["cost_basis"]
                pnl_pct = ((exit_price - entry_price) / entry_price) * 100.0

                completed_trades.append({
                    "trade_id": len(completed_trades) + 1,
                    "slot_id": slot_id,
                    "symbol": sym,
                    "action": f"{sym} OUT",
                    "signal_symbol": pos["signal_symbol"],
                    "substitution_applied": pos["substitution_applied"],
                    "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
                    "entry_time": "09:20 AM",
                    "entry_price_inr": round(entry_price, 2),
                    "allocated_cash_inr": round(pos["cost_basis"], 2),
                    "shares_qty": pos["shares"],
                    "exit_date": next_date.strftime("%Y-%m-%d"),
                    "exit_time": "15:20 PM",
                    "exit_price_inr": round(exit_price, 2),
                    "realized_pnl_inr": round(pnl_inr, 2),
                    "return_pct": round(pnl_pct, 2),
                    "holding_days": (next_date - pos["entry_date"]).days,
                    "entry_reason": pos["entry_reason"],
                    "exit_reason": f"{sym} OUT: {exit_reason} (Freed Slot {slot_id})",
                    "account_cash_after_exit_inr": round(cash_balance, 2),
                    "is_win": bool(pnl_inr > 0)
                })

                slot_last_owner[slot_id] = f"{sym} (Exited on {next_date.strftime('%Y-%m-%d')})"
                del active_positions[slot_id]
                slots_freed_this_candle.append(slot_id)

        # STEP 2: ENTRIES WITH SMART ALPHA SUBSTITUTION
        if free_slots:
            active_symbols = set([pos["symbol"] for pos in active_positions.values()])
            candidates = []

            for signal_sym in universe:
                if signal_sym not in etf_data:
                    continue
                if curr_date not in etf_data[signal_sym].index or next_date not in etf_data[signal_sym].index:
                    continue

                if etf_data[signal_sym].loc[curr_date, "Entry_Signal"]:
                    # Determine target symbol to enter
                    if enable_substitution and signal_sym in ALPHA_SUBSTITUTION_MAP:
                        target_sym = None
                        for sub_candidate in ALPHA_SUBSTITUTION_MAP[signal_sym]:
                            if sub_candidate not in active_symbols and sub_candidate in etf_data:
                                if curr_date in etf_data[sub_candidate].index and next_date in etf_data[sub_candidate].index:
                                    target_sym = sub_candidate
                                    break
                        if not target_sym:
                            target_sym = signal_sym
                    else:
                        target_sym = signal_sym

                    if target_sym not in active_symbols:
                        candidates.append((signal_sym, target_sym))
                        active_symbols.add(target_sym)

            for signal_sym, target_sym in candidates:
                if not free_slots:
                    break

                daily_open = etf_data[target_sym].loc[next_date, "Open"]
                entry_price = get_0920_entry_open(target_sym, next_date, daily_open)
                if entry_price <= 0:
                    continue

                total_equity = cash_balance + sum([p["shares"]*etf_data[p["symbol"]].loc[curr_date, "Close"] for p in active_positions.values() if curr_date in etf_data[p["symbol"]].index])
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
                sub_applied = bool(target_sym != signal_sym)

                active_positions[slot_id] = {
                    "symbol": target_sym,
                    "signal_symbol": signal_sym,
                    "substitution_applied": sub_applied,
                    "entry_date": next_date,
                    "entry_price": entry_price,
                    "shares": shares,
                    "cost_basis": actual_cost,
                    "max_close_so_far": etf_data[target_sym].loc[curr_date, "Close"],
                    "entry_reason": f"{target_sym} IN: Slot {slot_id} [Substituted for signal {signal_sym}]" if sub_applied else f"{target_sym} IN: Slot {slot_id} [Standard Signal]"
                }

        if slots_freed_this_candle:
            free_slots.extend(slots_freed_this_candle)
            free_slots.sort()

    # Final Liquidation
    last_date = dates[-1]
    for slot_id, pos in list(active_positions.items()):
        sym = pos["symbol"]
        daily_open = etf_data[sym].loc[last_date, "Open"] if last_date in etf_data[sym].index else pos["entry_price"]
        exit_price = get_1520_exit_close(sym, last_date, daily_open)
        exit_val = pos["shares"] * exit_price
        cash_balance += exit_val

        pnl_inr = exit_val - pos["cost_basis"]
        pnl_pct = ((exit_price - pos["entry_price"]) / pos["entry_price"]) * 100.0

        completed_trades.append({
            "trade_id": len(completed_trades) + 1,
            "slot_id": slot_id,
            "symbol": sym,
            "action": f"{sym} OUT",
            "signal_symbol": pos["signal_symbol"],
            "substitution_applied": pos["substitution_applied"],
            "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
            "entry_time": "09:20 AM",
            "entry_price_inr": round(pos["entry_price"], 2),
            "allocated_cash_inr": round(pos["cost_basis"], 2),
            "shares_qty": pos["shares"],
            "exit_date": last_date.strftime("%Y-%m-%d"),
            "exit_time": "15:20 PM",
            "exit_price_inr": round(exit_price, 2),
            "realized_pnl_inr": round(pnl_inr, 2),
            "return_pct": round(pnl_pct, 2),
            "holding_days": (last_date - pos["entry_date"]).days,
            "entry_reason": pos["entry_reason"],
            "exit_reason": "End of Backtest Liquidation",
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

    sub_count = trades_df["substitution_applied"].sum() if "substitution_applied" in trades_df.columns else 0

    summary_df = pd.DataFrame([
        {"Metric": "Basket Strategy", "Value": f"{basket_name} ({mode_label})"},
        {"Metric": "Strategy Account Capital", "Value": f"INR {initial_capital:,.2f}"},
        {"Metric": "Maximum Concurrent Slots", "Value": f"{max_slots} Slots Maximum"},
        {"Metric": "Final Account Equity", "Value": f"INR {final_equity:,.2f}"},
        {"Metric": "Total Portfolio Cumulative Return", "Value": f"{tot_ret_pct:+.2f}%"},
        {"Metric": "Portfolio Compound Annual CAGR", "Value": f"{cagr_pct:.2f}% per year"},
        {"Metric": "Maximum Portfolio Drawdown", "Value": f"{max_dd_pct:.2f}%"},
        {"Metric": "Total Completed Slot Trades", "Value": len(trades_df)},
        {"Metric": "Alpha Substitutions Applied", "Value": f"{sub_count} Trades ({sub_count/len(trades_df)*100:.1f}% of trades)"},
        {"Metric": "Slot Trade Win Rate (%)", "Value": f"{win_rate:.1f}%"},
        {"Metric": "Portfolio Profit Factor", "Value": f"{profit_factor:.2f}"},
        {"Metric": "Average Slot Holding Period", "Value": f"{trades_df['holding_days'].mean():.1f} Days"},
        {"Metric": "Benchmark Nifty 50 Return", "Value": f"{nifty_ret_pct:+.2f}%"},
        {"Metric": "NET STRATEGY ALPHA / OUTPERFORMANCE", "Value": f"{tot_ret_pct - nifty_ret_pct:+.2f}% Net Alpha over Nifty 50!"},
    ])

    print(summary_df.to_string(index=False))
    return trades_df, summary_df


def main():
    print("=" * 90)
    print("RUNNING COMPREHENSIVE SMART ALPHA SUBSTITUTION BENCHMARK")
    print("=" * 90)

    # 1. Combined 10-Slot Portfolio (Standard vs Smart Alpha Substitution)
    std_10_df, std_10_sum = run_smart_alpha_substitution_engine(COMBINED_UNIVERSE, "Combined 10-Slot Portfolio", initial_capital=250000.0, max_slots=10, enable_substitution=False)
    sub_10_df, sub_10_sum = run_smart_alpha_substitution_engine(COMBINED_UNIVERSE, "Combined 10-Slot Portfolio", initial_capital=250000.0, max_slots=10, enable_substitution=True)

    # 2. Index Basket (Standard vs Smart Alpha Substitution)
    std_b1_df, std_b1_sum = run_smart_alpha_substitution_engine(INDEX_BASKET_UNIVERSE, "Index & Commodity Basket", initial_capital=125000.0, max_slots=5, enable_substitution=False)
    sub_b1_df, sub_b1_sum = run_smart_alpha_substitution_engine(INDEX_BASKET_UNIVERSE, "Index & Commodity Basket", initial_capital=125000.0, max_slots=5, enable_substitution=True)

    # 3. Sectoral Basket (Standard vs Smart Alpha Substitution)
    std_b2_df, std_b2_sum = run_smart_alpha_substitution_engine(SECTORAL_BASKET_UNIVERSE, "Sectoral ETF Basket", initial_capital=125000.0, max_slots=5, enable_substitution=False)
    sub_b2_df, sub_b2_sum = run_smart_alpha_substitution_engine(SECTORAL_BASKET_UNIVERSE, "Sectoral ETF Basket", initial_capital=125000.0, max_slots=5, enable_substitution=True)

    # Export to Excel & CSV
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    excel_file = OUT_DIR / "smart_alpha_substitution_trades.xlsx"
    csv_file = OUT_DIR / "smart_alpha_substitution_trades.csv"

    try:
        sub_10_df.to_csv(csv_file, index=False)
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            sub_10_sum.to_excel(writer, sheet_name="10Slot_SmartAlpha_Summary", index=False)
            sub_10_df.to_excel(writer, sheet_name="10Slot_SmartAlpha_Trades", index=False)
            sub_b1_sum.to_excel(writer, sheet_name="IndexBasket_SmartAlpha_Summary", index=False)
            sub_b1_df.to_excel(writer, sheet_name="IndexBasket_SmartAlpha_Trades", index=False)
            sub_b2_sum.to_excel(writer, sheet_name="SectorBasket_SmartAlpha_Summary", index=False)
            sub_b2_df.to_excel(writer, sheet_name="SectorBasket_SmartAlpha_Trades", index=False)
        print(f"\n[+] Smart Alpha Substitution Excel Report Saved to: {excel_file.resolve()}")
    except Exception as e:
        print(f"[!] Excel save handle: {e}")


if __name__ == "__main__":
    main()
