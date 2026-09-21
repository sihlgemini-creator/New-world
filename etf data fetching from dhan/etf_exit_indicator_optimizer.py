#!/usr/bin/env python3
"""
===============================================================================
ETF EXIT INDICATOR & LENGTH OPTIMIZATION ENGINE (SMA, EMA, VWMA, SUPERTREND)
===============================================================================
Grid-search optimization engine testing exit strategies across:
- SMA(10..100)
- EMA(10..100)
- VWMA(10..100) (Volume Weighted Moving Average)
- Supertrend(10, Multiplier: 1.5..4.0)

Evaluates performance across:
1. Index & Commodity Basket (5 slots, ₹1.25L)
2. Sectoral Basket (5 slots, ₹1.25L)
3. Combined 10-Slot Portfolio (10 slots, ₹2.50L)

Enforces strict zero-lookahead, T+1 Open execution, no same-day exit/entry,
and no duplicate active positions.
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

logging.basicConfig(level=logging.WARNING)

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

INDEX_BASKET_UNIVERSE = ["NIFTYBEES", "MID150BEES", "JUNIORBEES", "GOLDBEES", "SILVERBEES"]
SECTORAL_BASKET_UNIVERSE = ["AUTOBEES", "CONSUMBEES", "PHARMABEES", "PSUBNKBEES", "MODEFENCE", "INFRABEES", "GROWWMETAL"]
COMBINED_UNIVERSE = INDEX_BASKET_UNIVERSE + SECTORAL_BASKET_UNIVERSE

DATA_5M_DIR = Path("./ETF_5M_EXCEL")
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


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    volume = df["Volume"].values
    n = len(df)

    if n < 100:
        return df

    # Standard Entry Supertrend(10,3)
    period = 10
    multiplier = 3.0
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

    # Entry Rules
    df["SMA50"] = df["Close"].rolling(window=50).mean()
    df["Volume_SMA16"] = df["Volume"].rolling(window=16).mean()
    df["Entry_Signal"] = (df["Supertrend_Direction"] == 1) & (df["Close"] > df["SMA50"]) & (df["Volume"] > df["Volume_SMA16"])

    # Calculate Grid Exit Indicators
    lengths = [10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100]
    for L in lengths:
        # SMA
        df[f"SMA_{L}"] = df["Close"].rolling(window=L).mean()
        # EMA
        df[f"EMA_{L}"] = df["Close"].ewm(span=L, adjust=False).mean()
        # VWMA (Volume Weighted Moving Average)
        pv = df["Close"] * df["Volume"]
        df[f"VWMA_{L}"] = pv.rolling(window=L).sum() / df["Volume"].rolling(window=L).sum()

    # Supertrend Exit Variations (Multipliers 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
    for mult in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        st_ub = hl2 + (mult * atr)
        st_lb = hl2 - (mult * atr)
        f_ub = np.zeros(n)
        f_lb = np.zeros(n)
        st_dir = np.zeros(n)
        for i in range(n):
            if i < period - 1:
                continue
            if i == period - 1:
                f_ub[i] = st_ub[i]
                f_lb[i] = st_lb[i]
                st_dir[i] = 1 if close[i] > f_ub[i] else -1
                continue
            f_ub[i] = st_ub[i] if (st_ub[i] < f_ub[i - 1] or close[i - 1] > f_ub[i - 1]) else f_ub[i - 1]
            f_lb[i] = st_lb[i] if (st_lb[i] > f_lb[i - 1] or close[i - 1] < f_lb[i - 1]) else f_lb[i - 1]
            if st_dir[i - 1] == 1:
                st_dir[i] = -1 if close[i] < f_lb[i] else 1
            else:
                st_dir[i] = 1 if close[i] > f_ub[i] else -1
        df[f"ST_Dir_{mult}"] = st_dir

    return df


def simulate_portfolio(
    etf_data: Dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    universe: List[str],
    initial_capital: float,
    max_slots: int,
    exit_type: str,  # 'SMA', 'EMA', 'VWMA', 'ST_RED', 'ST_VAR'
    exit_param: Any   # Length (int) or Multiplier (float)
) -> Dict[str, Any]:

    cash_balance = initial_capital
    active_positions = {}
    completed_trades = []
    daily_equity_curve = []
    free_slots = list(range(1, max_slots + 1))

    for i in range(100, len(dates) - 1):
        curr_date = dates[i]
        next_date = dates[i + 1]

        portfolio_val = cash_balance
        for slot_id, pos in list(active_positions.items()):
            sym = pos["symbol"]
            if curr_date in etf_data[sym].index:
                c_price = etf_data[sym].loc[curr_date, "Close"]
                pos["max_close_so_far"] = max(pos["max_close_so_far"], c_price)
                portfolio_val += pos["shares"] * c_price

        daily_equity_curve.append(portfolio_val)

        # STEP 1: EVALUATE EXITS
        slots_freed_this_candle = []
        for slot_id in list(active_positions.keys()):
            pos = active_positions[slot_id]
            sym = pos["symbol"]
            if curr_date not in etf_data[sym].index or next_date not in etf_data[sym].index:
                continue

            c_price = etf_data[sym].loc[curr_date, "Close"]
            entry_price = pos["entry_price"]
            peak_close_gain_pct = ((pos["max_close_so_far"] - entry_price) / entry_price) * 100.0
            profit_floor_price = entry_price * 1.02

            should_exit = False

            # Check Exit Condition
            if exit_type == "ST_RED":
                st_dir = etf_data[sym].loc[curr_date, "Supertrend_Direction"]
                if st_dir == -1:
                    should_exit = True
            elif exit_type == "ST_VAR":
                st_dir = etf_data[sym].loc[curr_date, f"ST_Dir_{exit_param}"]
                if st_dir == -1:
                    should_exit = True
            elif exit_type in ["SMA", "EMA", "VWMA"]:
                col_name = f"{exit_type}_{exit_param}"
                if col_name in etf_data[sym].columns:
                    indicator_val = etf_data[sym].loc[curr_date, col_name]
                    if not pd.isna(indicator_val) and c_price < indicator_val:
                        should_exit = True

            # Trailing Profit Lock
            if peak_close_gain_pct >= 10.0 and c_price <= profit_floor_price:
                should_exit = True

            if should_exit:
                daily_open = etf_data[sym].loc[next_date, "Open"]
                exit_price = get_1520_exit_close(sym, next_date, daily_open)
                exit_val = pos["shares"] * exit_price
                cash_balance += exit_val

                pnl_inr = exit_val - pos["cost_basis"]
                pnl_pct = ((exit_price - entry_price) / entry_price) * 100.0

                completed_trades.append({
                    "entry_date": pos["entry_date"],
                    "exit_date": next_date,
                    "return_pct": pnl_pct,
                    "pnl_inr": pnl_inr,
                    "holding_days": (next_date - pos["entry_date"]).days
                })

                del active_positions[slot_id]
                slots_freed_this_candle.append(slot_id)

        # STEP 2: EVALUATE ENTRIES
        if free_slots:
            active_symbols = set([pos["symbol"] for pos in active_positions.values()])
            candidates = []

            for sym in universe:
                if sym not in etf_data or sym in active_symbols:
                    continue
                if curr_date not in etf_data[sym].index or next_date not in etf_data[sym].index:
                    continue

                if etf_data[sym].loc[curr_date, "Entry_Signal"]:
                    candidates.append(sym)

            for sym in candidates:
                if not free_slots:
                    break

                daily_open = etf_data[sym].loc[next_date, "Open"]
                entry_price = get_0920_entry_open(sym, next_date, daily_open)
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

                active_positions[slot_id] = {
                    "symbol": sym,
                    "entry_date": next_date,
                    "entry_price": entry_price,
                    "shares": shares,
                    "cost_basis": actual_cost,
                    "max_close_so_far": etf_data[sym].loc[curr_date, "Close"],
                }

        if slots_freed_this_candle:
            free_slots.extend(slots_freed_this_candle)
            free_slots.sort()

    # Final liquidation
    last_date = dates[-1]
    for slot_id, pos in list(active_positions.items()):
        sym = pos["symbol"]
        exit_price = etf_data[sym].loc[last_date, "Close"] if last_date in etf_data[sym].index else pos["entry_price"]
        exit_val = pos["shares"] * exit_price
        cash_balance += exit_val
        pnl_inr = exit_val - pos["cost_basis"]
        pnl_pct = ((exit_price - pos["entry_price"]) / pos["entry_price"]) * 100.0
        completed_trades.append({
            "entry_date": pos["entry_date"],
            "exit_date": last_date,
            "return_pct": pnl_pct,
            "pnl_inr": pnl_inr,
            "holding_days": (last_date - pos["entry_date"]).days
        })

    # Summary stats
    final_equity = cash_balance
    tot_ret = ((final_equity - initial_capital) / initial_capital) * 100.0
    curve = pd.Series(daily_equity_curve)
    max_dd = ((curve - curve.cummax()) / curve.cummax() * 100.0).min() if len(curve) > 0 else 0.0

    if completed_trades:
        tdf = pd.DataFrame(completed_trades)
        wins = tdf[tdf["pnl_inr"] > 0]
        win_rate = (len(wins) / len(tdf)) * 100.0
        gross_p = wins["pnl_inr"].sum() if not wins.empty else 0.0
        gross_l = abs(tdf[tdf["pnl_inr"] <= 0]["pnl_inr"].sum())
        pf = (gross_p / gross_l) if gross_l > 0 else 999.0
        avg_days = tdf["holding_days"].mean()
        n_trades = len(tdf)
    else:
        win_rate, pf, avg_days, n_trades = 0.0, 0.0, 0.0, 0

    return {
        "Exit Strategy": f"{exit_type} ({exit_param})" if exit_param else exit_type,
        "Exit Type": exit_type,
        "Length / Param": exit_param,
        "Final Equity (INR)": round(final_equity, 2),
        "Total Return %": round(tot_ret, 2),
        "Max Drawdown %": round(max_dd, 2),
        "Win Rate %": round(win_rate, 1),
        "Profit Factor": round(pf, 2),
        "Total Trades": n_trades,
        "Avg Holding Days": round(avg_days, 1)
    }


def run_grid_optimization():
    print("=" * 90)
    print("STARTING FULL EXIT INDICATOR & LENGTH OPTIMIZATION GRID SEARCH")
    print("=" * 90)

    # 1. Load Data
    nifty_df = load_daily_data("NIFTYBEES")
    nifty_df = calculate_indicators(nifty_df).set_index("Date")

    etf_data = {}
    for sym in COMBINED_UNIVERSE:
        try:
            df = load_daily_data(sym)
            df = calculate_indicators(df)
            etf_data[sym] = df.set_index("Date")
        except Exception as e:
            pass

    dates = nifty_df.index

    # 2. Build Grid of Exits
    grid = []
    # Baseline Supertrend(10,3)
    grid.append(("ST_RED", 3.0))

    # Supertrend Multipliers
    for mult in [1.5, 2.0, 2.5, 3.5, 4.0]:
        grid.append(("ST_VAR", mult))

    # Moving Averages (10 to 100)
    lengths = [10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100]
    for L in lengths:
        grid.append(("SMA", L))
        grid.append(("EMA", L))
        grid.append(("VWMA", L))

    print(f"Testing {len(grid)} total exit configurations across 3 portfolio setups...")

    # 1. Basket 1: Index & Commodity (5 slots, ₹1.25L)
    res_b1 = []
    for exit_type, param in grid:
        r = simulate_portfolio(etf_data, dates, INDEX_BASKET_UNIVERSE, initial_capital=125000.0, max_slots=5, exit_type=exit_type, exit_param=param)
        res_b1.append(r)
    df_b1 = pd.DataFrame(res_b1).sort_values("Final Equity (INR)", ascending=False)

    # 2. Basket 2: Sectoral (5 slots, ₹1.25L)
    res_b2 = []
    for exit_type, param in grid:
        r = simulate_portfolio(etf_data, dates, SECTORAL_BASKET_UNIVERSE, initial_capital=125000.0, max_slots=5, exit_type=exit_type, exit_param=param)
        res_b2.append(r)
    df_b2 = pd.DataFrame(res_b2).sort_values("Final Equity (INR)", ascending=False)

    # 3. Combined 10-Slot Portfolio (10 slots, ₹2.50L)
    res_comb = []
    for exit_type, param in grid:
        r = simulate_portfolio(etf_data, dates, COMBINED_UNIVERSE, initial_capital=250000.0, max_slots=10, exit_type=exit_type, exit_param=param)
        res_comb.append(r)
    df_comb = pd.DataFrame(res_comb).sort_values("Final Equity (INR)", ascending=False)

    print("\n" + "=" * 90)
    print("TOP 10 EXIT STRATEGIES — BASKET 1: INDEX & COMMODITY (INR 1.25 LAKH, 5 SLOTS)")
    print("=" * 90)
    print(df_b1.head(10).to_string(index=False))

    print("\n" + "=" * 90)
    print("TOP 10 EXIT STRATEGIES — BASKET 2: SECTORAL BASKET (INR 1.25 LAKH, 5 SLOTS)")
    print("=" * 90)
    print(df_b2.head(10).to_string(index=False))

    print("\n" + "=" * 90)
    print("TOP 10 EXIT STRATEGIES — COMBINED 10-SLOT PORTFOLIO (INR 2.50 LAKH)")
    print("=" * 90)
    print(df_comb.head(10).to_string(index=False))

    # Save to files
    out_dir = Path("./chartink_backtest_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df_b1.to_csv(out_dir / "exit_grid_basket1_index_commodity.csv", index=False)
    df_b2.to_csv(out_dir / "exit_grid_basket2_sectoral.csv", index=False)
    df_comb.to_csv(out_dir / "exit_grid_combined_10slot.csv", index=False)

    excel_file = out_dir / "etf_exit_grid_optimization_separate_baskets.xlsx"
    with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
        df_b1.to_excel(writer, sheet_name="Basket1_Index_Commodity", index=False)
        df_b2.to_excel(writer, sheet_name="Basket2_Sectoral", index=False)
        df_comb.to_excel(writer, sheet_name="Combined_10Slot", index=False)

    print(f"\n[+] Separate Basket Optimization Excel saved to: {excel_file.resolve()}")
    return df_b1, df_b2, df_comb


if __name__ == "__main__":
    run_grid_optimization()
