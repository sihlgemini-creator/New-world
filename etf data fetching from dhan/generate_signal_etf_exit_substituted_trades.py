#!/usr/bin/env python3
"""
===============================================================================
SIGNAL-ETF DRIVEN EXIT ENGINE FOR SMART ALPHA SUBSTITUTION
===============================================================================
Implements the Signal-ETF Exit Rule:
- When a trade is substituted (e.g. INFRABEES signal -> Buy GOLDBEES), the position
  is held until the ORIGINAL SIGNAL ETF (INFRABEES) gives an EXIT signal (Supertrend RED).
- Evaluates performance across:
  1. Combined 10-Slot Portfolio (10 Slots Cap, INR 2.50 Lakh)
  2. Combined 5-Slot Portfolio  (5 Slots Cap, INR 1.25 Lakh)
  3. Index & Commodity Basket   (5 Slots Cap, INR 1.25 Lakh)
  4. Sectoral ETF Basket        (5 Slots Cap, INR 1.25 Lakh)

Includes:
- 5-Minute Intraday Execution: 09:20 AM Open Entry & 15:20 PM Close Exit
- High & Low Price Tracking (Peak High, Trough Low)
- Peak MFE % & Max MAE % (Drawdown during trade holding)
- Delayed Slot Reuse: Slot freed on Day T+1, available for Day T+2 entry.

Outputs:
- Master Excel Report: chartink_backtest_results/signal_etf_exit_smart_alpha_trades.xlsx
- CSV Reports        : chartink_backtest_results/signal_exit_*.csv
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


def run_signal_etf_exit_simulation(
    universe: List[str],
    basket_name: str,
    initial_capital: float = 250000.0,
    max_slots: int = 10,
    use_signal_etf_for_exit: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    print("\n" + "=" * 90)
    exit_mode_label = "DRIVEN BY ORIGINAL SIGNAL ETF EXIT" if use_signal_etf_for_exit else "DRIVEN BY EXECUTED ASSET EXIT"
    print(f"RUNNING {basket_name.upper()} ({exit_mode_label}) | Capital: INR {initial_capital:,.2f} | Slots: {max_slots}")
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
    free_slots = list(range(1, max_slots + 1))

    for i in range(50, n_dates - 1):
        curr_date = dates[i]
        next_date = dates[i + 1]

        portfolio_val = cash_balance
        for slot_id, pos in list(active_positions.items()):
            executed_sym = pos["symbol"]
            if curr_date in etf_data[executed_sym].index:
                c_close = etf_data[executed_sym].loc[curr_date, "Close"]
                c_high = etf_data[executed_sym].loc[curr_date, "High"]
                c_low = etf_data[executed_sym].loc[curr_date, "Low"]

                pos["max_close_so_far"] = max(pos["max_close_so_far"], c_close)
                pos["peak_high"] = max(pos["peak_high"], c_high)
                pos["trough_low"] = min(pos["trough_low"], c_low)

                portfolio_val += pos["shares"] * c_close

        daily_equity_curve.append({"Date": curr_date, "Portfolio_Equity": portfolio_val})

        # STEP 1: EXITS (EVALUATED ON SIGNAL ETF OR EXECUTED ETF)
        slots_freed_this_candle = []
        for slot_id in list(active_positions.keys()):
            pos = active_positions[slot_id]
            executed_sym = pos["symbol"]
            signal_sym = pos["signal_symbol"]

            eval_sym = signal_sym if use_signal_etf_for_exit else executed_sym

            if curr_date not in etf_data[eval_sym].index or next_date not in etf_data[executed_sym].index:
                continue

            c_close_eval = etf_data[eval_sym].loc[curr_date, "Close"]
            st_dir_eval = etf_data[eval_sym].loc[curr_date, "Supertrend_Direction"]
            entry_price = pos["entry_price"]

            peak_close_gain_pct = ((pos["max_close_so_far"] - entry_price) / entry_price) * 100.0
            profit_floor_price = entry_price * 1.02

            should_exit = False
            exit_reason = ""

            if st_dir_eval == -1:
                should_exit = True
                exit_reason = f"Supertrend RED Exit on Signal ETF ({eval_sym})" if use_signal_etf_for_exit else f"Supertrend RED Exit on Executed ETF ({eval_sym})"
            elif peak_close_gain_pct >= 10.0 and c_close_eval <= profit_floor_price:
                should_exit = True
                exit_reason = f"Trailing Profit Lock (+10% Peak -> +2% Floor) on {eval_sym}"

            if should_exit:
                daily_open = etf_data[executed_sym].loc[next_date, "Open"]
                exit_price = get_1520_exit_close(executed_sym, next_date, daily_open)
                exit_val = pos["shares"] * exit_price
                cash_balance += exit_val

                pnl_inr = exit_val - pos["cost_basis"]
                pnl_pct = ((exit_price - entry_price) / entry_price) * 100.0

                peak_high = pos["peak_high"]
                trough_low = pos["trough_low"]
                peak_mfe_pct = ((peak_high - entry_price) / entry_price) * 100.0
                max_mae_pct = ((trough_low - entry_price) / entry_price) * 100.0

                completed_trades.append({
                    "trade_id": len(completed_trades) + 1,
                    "slot_id": f"Slot {slot_id}",
                    "signal_symbol": signal_sym,
                    "executed_symbol": executed_sym,
                    "exit_trigger_symbol": eval_sym,
                    "substitution_applied": "YES (Substituted)" if pos["substitution_applied"] else "NO (Standard)",
                    "substitution_details": pos["substitution_details"],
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
                    "peak_high_inr": round(peak_high, 2),
                    "trough_low_inr": round(trough_low, 2),
                    "peak_mfe_pct": round(peak_mfe_pct, 2),
                    "max_drawdown_mae_pct": round(max_mae_pct, 2),
                    "exit_reason": f"{executed_sym} OUT: {exit_reason} (Freed Slot {slot_id})",
                    "account_cash_after_exit_inr": round(cash_balance, 2),
                    "is_win": bool(pnl_inr > 0)
                })

                del active_positions[slot_id]
                slots_freed_this_candle.append(slot_id)

        # STEP 2: ENTRIES WITH ALPHA SUBSTITUTION
        if free_slots:
            active_symbols = set([pos["symbol"] for pos in active_positions.values()])
            candidates = []

            for signal_sym in universe:
                if signal_sym not in etf_data:
                    continue
                if curr_date not in etf_data[signal_sym].index or next_date not in etf_data[signal_sym].index:
                    continue

                if etf_data[signal_sym].loc[curr_date, "Entry_Signal"]:
                    hierarchy = ALPHA_SUBSTITUTION_MAP.get(signal_sym, [signal_sym])

                    chosen_etf = None
                    sub_details = ""
                    p_idx = 0

                    for idx, cand in enumerate(hierarchy, start=1):
                        if cand not in active_symbols and cand in etf_data:
                            if curr_date in etf_data[cand].index and next_date in etf_data[cand].index:
                                chosen_etf = cand
                                p_idx = idx
                                break

                    if chosen_etf is None:
                        continue

                    if chosen_etf == signal_sym:
                        sub_details = f"Direct Signal: Bought {signal_sym}"
                        is_sub = False
                    else:
                        is_sub = True
                        if p_idx == 1:
                            sub_details = f"Signal {signal_sym} -> Substituted with Priority #1: {chosen_etf}"
                        elif p_idx == 2:
                            sub_details = f"Signal {signal_sym} -> Priority #1 occupied -> Substituted with Priority #2: {chosen_etf}"
                        elif p_idx == 3:
                            sub_details = f"Signal {signal_sym} -> Priorities #1 & #2 occupied -> Substituted with Priority #3: {chosen_etf}"
                        else:
                            sub_details = f"Signal {signal_sym} -> Substituted with {chosen_etf}"

                    candidates.append((signal_sym, chosen_etf, is_sub, sub_details))
                    active_symbols.add(chosen_etf)

            for signal_sym, chosen_etf, is_sub, sub_details in candidates:
                if not free_slots:
                    break

                daily_open = etf_data[chosen_etf].loc[next_date, "Open"]
                entry_price = get_0920_entry_open(chosen_etf, next_date, daily_open)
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
                    "symbol": chosen_etf,
                    "signal_symbol": signal_sym,
                    "substitution_applied": is_sub,
                    "substitution_details": sub_details,
                    "entry_date": next_date,
                    "entry_price": entry_price,
                    "shares": shares,
                    "cost_basis": actual_cost,
                    "max_close_so_far": etf_data[chosen_etf].loc[curr_date, "Close"],
                    "peak_high": etf_data[chosen_etf].loc[curr_date, "High"],
                    "trough_low": etf_data[chosen_etf].loc[curr_date, "Low"],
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

        peak_high = pos["peak_high"]
        trough_low = pos["trough_low"]
        peak_mfe_pct = ((peak_high - pos["entry_price"]) / pos["entry_price"]) * 100.0
        max_mae_pct = ((trough_low - pos["entry_price"]) / pos["entry_price"]) * 100.0

        completed_trades.append({
            "trade_id": len(completed_trades) + 1,
            "slot_id": f"Slot {slot_id}",
            "signal_symbol": pos["signal_symbol"],
            "executed_symbol": sym,
            "exit_trigger_symbol": pos["signal_symbol"] if use_signal_etf_for_exit else sym,
            "substitution_applied": "YES (Substituted)" if pos["substitution_applied"] else "NO (Standard)",
            "substitution_details": pos["substitution_details"],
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
            "peak_high_inr": round(peak_high, 2),
            "trough_low_inr": round(trough_low, 2),
            "peak_mfe_pct": round(peak_mfe_pct, 2),
            "max_drawdown_mae_pct": round(max_mae_pct, 2),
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

    sub_count = (trades_df["substitution_applied"] == "YES (Substituted)").sum()

    summary_df = pd.DataFrame([
        {"Metric": "Basket Strategy", "Value": f"{basket_name} ({exit_mode_label})"},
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
        {"Metric": "Average Peak MFE Gain (%)", "Value": f"+{trades_df['peak_mfe_pct'].mean():.2f}%"},
        {"Metric": "Average Max MAE Drawdown (%)", "Value": f"{trades_df['max_drawdown_mae_pct'].mean():.2f}%"},
        {"Metric": "Benchmark Nifty 50 Return", "Value": f"{nifty_ret_pct:+.2f}%"},
        {"Metric": "NET STRATEGY ALPHA / OUTPERFORMANCE", "Value": f"{tot_ret_pct - nifty_ret_pct:+.2f}% Net Alpha over Nifty 50!"},
    ])

    print(summary_df.to_string(index=False))
    return trades_df, summary_df


def main():
    print("=" * 90)
    print("RUNNING SIGNAL-ETF DRIVEN EXIT ENGINE SIMULATION BENCHMARK")
    print("=" * 90)

    # 1. Combined 10-Slot Portfolio (Signal ETF Exit vs Executed ETF Exit)
    sig_10_trades, sig_10_sum = run_signal_etf_exit_simulation(COMBINED_UNIVERSE, "Combined 10-Slot Portfolio", initial_capital=250000.0, max_slots=10, use_signal_etf_for_exit=True)

    # 2. Combined 5-Slot Portfolio (Signal ETF Exit)
    sig_comb5_trades, sig_comb5_sum = run_signal_etf_exit_simulation(COMBINED_UNIVERSE, "Combined 5-Slot Portfolio", initial_capital=125000.0, max_slots=5, use_signal_etf_for_exit=True)

    # 3. Index & Commodity Basket (Signal ETF Exit)
    sig_b1_trades, sig_b1_sum = run_signal_etf_exit_simulation(INDEX_BASKET_UNIVERSE, "Index & Commodity Basket", initial_capital=125000.0, max_slots=5, use_signal_etf_for_exit=True)

    # 4. Sectoral ETF Basket (Signal ETF Exit)
    sig_b2_trades, sig_b2_sum = run_signal_etf_exit_simulation(SECTORAL_BASKET_UNIVERSE, "Sectoral ETF Basket", initial_capital=125000.0, max_slots=5, use_signal_etf_for_exit=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    excel_file = OUT_DIR / "signal_etf_exit_smart_alpha_trades.xlsx"

    # Save CSVs
    sig_10_trades.to_csv(OUT_DIR / "signal_exit_10slot_portfolio_trades.csv", index=False)
    sig_comb5_trades.to_csv(OUT_DIR / "signal_exit_5slot_combined_trades.csv", index=False)
    sig_b1_trades.to_csv(OUT_DIR / "signal_exit_5slot_index_basket_trades.csv", index=False)
    sig_b2_trades.to_csv(OUT_DIR / "signal_exit_5slot_sectoral_basket_trades.csv", index=False)

    try:
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            sig_10_sum.to_excel(writer, sheet_name="10Slot_SignalExit_Summary", index=False)
            sig_10_trades.to_excel(writer, sheet_name="10Slot_SignalExit_Trades", index=False)
            sig_comb5_sum.to_excel(writer, sheet_name="Combined5Slot_SignalExit_Summary", index=False)
            sig_comb5_trades.to_excel(writer, sheet_name="Combined5Slot_SignalExit_Trades", index=False)
            sig_b1_sum.to_excel(writer, sheet_name="IndexBasket_SignalExit_Summary", index=False)
            sig_b1_trades.to_excel(writer, sheet_name="IndexBasket_SignalExit_Trades", index=False)
            sig_b2_sum.to_excel(writer, sheet_name="SectorBasket_SignalExit_Summary", index=False)
            sig_b2_trades.to_excel(writer, sheet_name="SectorBasket_SignalExit_Trades", index=False)
        print(f"\n[+] Signal-ETF Exit Excel Report Saved: {excel_file.resolve()}")
    except Exception as e:
        print(f"[!] Excel save notice: {e}")


if __name__ == "__main__":
    main()
