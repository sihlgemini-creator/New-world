#!/usr/bin/env python3
"""
===============================================================================
CHARTINK STRICT 10-SLOT ETF PORTFOLIO TRADE ENGINE (INR 2.5 LAKH CAPITAL)
===============================================================================
Production-grade ETF portfolio simulation engine enforcing:
1. Capital: Initial ₹2,50,000.00 INR (2.5 Lakhs).
2. Max Concurrent Positions: STRICTLY 10 SLOTS MAXIMUM (₹25,000 per slot initial).
3. Position Sizing: Available Portfolio Equity / 10 Slots (capped at cash balance).
4. Delayed Slot Re-use (No Same-Day Exit & Entry):
   - When an active ETF hits an exit condition on Day T (exits on Day T+1 Open),
     its slot becomes available for new entry evaluations on Day T+1 for execution
     on Day T+2 (NEW DAY).
5. Basket Replenishment:
   - When slots are freed from the 10-slot basket, new valid signals immediately
     occupy the freed slots on the new day.
6. Entry Execution: Next Trading Candle OPEN (Day T+1 Open).
7. Exit Conditions:
   - Individual Supertrend(10,3) turns RED.
   - Trailing Profit Lock (+10% Peak Close -> +2% Profit Floor).

Outputs:
- Excel Workbook: e:/etf data fetching from dhan/chartink_backtest_results/1d_tf_etf_10slot_portfolio_trades.xlsx
- CSV File      : e:/etf data fetching from dhan/chartink_backtest_results/1d_tf_etf_10slot_portfolio_trades.csv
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
# CONFIGURATION & UNIVERSE (16 ETFs)
# =============================================================================
TARGET_UNIVERSE = [
    "AUTOBEES",
    "CONSUMBEES",
    "PHARMABEES",
    "PSUBNKBEES",
    "MODEFENCE",
    "INFRABEES",
    "GROWWMETAL",
    "NIFTYBEES",
    "JUNIORBEES",
    "MID150BEES",
    "GOLDBEES",
    "SILVERBEES",
]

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


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)

    if n < 50:
        return df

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

    # Chartink Rules
    df["SMA50"] = df["Close"].rolling(window=50).mean()
    df["Volume_SMA16"] = df["Volume"].rolling(window=16).mean()

    df["Cond_ST_Green"] = df["Supertrend_Direction"] == 1
    df["Cond_Close_Gt_SMA50"] = df["Close"] > df["SMA50"]
    df["Cond_Vol_Gt_SMA16"] = df["Volume"] > df["Volume_SMA16"]
    df["Entry_Signal"] = df["Cond_ST_Green"] & df["Cond_Close_Gt_SMA50"] & df["Cond_Vol_Gt_SMA16"]

    return df


# =============================================================================
# STRICT 10-SLOT PORTFOLIO SIMULATION ENGINE
# =============================================================================

def run_10slot_portfolio_engine(
    data_dir: str = "./dhan_etf_daily_data",
    output_dir: str = "./chartink_backtest_results",
    initial_capital: float = 250000.0,
    max_slots: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    print("\n" + "=" * 90)
    print(f"EXECUTING STRICT {max_slots}-SLOT ETF PORTFOLIO TRADE ENGINE (INR {initial_capital:,.2f})")
    print(f"Universe ({len(TARGET_UNIVERSE)} ETFs): {', '.join(TARGET_UNIVERSE)}")
    print("=" * 90)

    # 1. Load Data
    nifty_df = load_daily_data("NIFTYBEES", data_dir=data_dir)
    nifty_df = calculate_indicators(nifty_df).set_index("Date")

    etf_data = {}
    for sym in TARGET_UNIVERSE:
        try:
            df = load_daily_data(sym, data_dir=data_dir)
            df = calculate_indicators(df)
            etf_data[sym] = df.set_index("Date")
        except Exception as e:
            print(f"Warning: Could not load data for '{sym}': {e}")

    dates = nifty_df.index
    n_dates = len(dates)

    cash_balance = initial_capital
    active_positions = {}  # slot_id (1..10) -> dict
    completed_trades = []
    daily_equity_curve = []
    slot_last_owner = {}   # slot_id -> str description of last owner

    # Map free slots
    free_slots = list(range(1, max_slots + 1))

    for i in range(50, n_dates - 1):
        curr_date = dates[i]
        next_date = dates[i + 1]

        # Calculate current equity
        portfolio_val = cash_balance
        for slot_id, pos in list(active_positions.items()):
            sym = pos["symbol"]
            if curr_date in etf_data[sym].index:
                c_price = etf_data[sym].loc[curr_date, "Close"]
                pos["max_close_so_far"] = max(pos["max_close_so_far"], c_price)
                pos["high_so_far"] = max(pos["high_so_far"], etf_data[sym].loc[curr_date, "High"])
                pos["low_so_far"] = min(pos["low_so_far"], etf_data[sym].loc[curr_date, "Low"])
                portfolio_val += pos["shares"] * c_price

        daily_equity_curve.append({"Date": curr_date, "Portfolio_Equity": portfolio_val})

        # ---------------------------------------------------------------------
        # STEP 1: EVALUATE EXITS FOR ACTIVE SLOTS
        # ---------------------------------------------------------------------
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
            profit_floor_price = entry_price * 1.02  # +2% Profit Floor

            should_exit = False
            exit_reason = ""

            if st_dir == -1:
                should_exit = True
                exit_reason = "Supertrend RED Exit"
            elif peak_close_gain_pct >= 10.0 and c_price <= profit_floor_price:
                should_exit = True
                exit_reason = "Trailing Profit Lock (+10% Peak -> +2% Floor)"

            if should_exit:
                exit_price = etf_data[sym].loc[next_date, "Open"]
                exit_val = pos["shares"] * exit_price
                cash_balance += exit_val

                pnl_inr = exit_val - pos["cost_basis"]
                pnl_pct = ((exit_price - entry_price) / entry_price) * 100.0
                mfe_pct = ((pos["high_so_far"] - entry_price) / entry_price) * 100.0
                mae_pct = ((pos["low_so_far"] - entry_price) / entry_price) * 100.0

                completed_trades.append({
                    "trade_id": len(completed_trades) + 1,
                    "slot_id": slot_id,
                    "symbol": sym,
                    "action": f"{sym} OUT",
                    "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
                    "entry_price_inr": round(entry_price, 2),
                    "allocated_cash_inr": round(pos["cost_basis"], 2),
                    "shares_qty": pos["shares"],
                    "exit_date": next_date.strftime("%Y-%m-%d"),
                    "exit_price_inr": round(exit_price, 2),
                    "realized_pnl_inr": round(pnl_inr, 2),
                    "return_pct": round(pnl_pct, 2),
                    "peak_mfe_pct": round(mfe_pct, 2),
                    "max_drawdown_mae_pct": round(mae_pct, 2),
                    "holding_days": (next_date - pos["entry_date"]).days,
                    "entry_reason": pos["entry_reason"],
                    "exit_reason": f"{sym} OUT: {exit_reason} (Freed Slot {slot_id} for new ETF entry)",
                    "account_cash_after_exit_inr": round(cash_balance, 2),
                    "is_win": bool(pnl_inr > 0)
                })

                slot_last_owner[slot_id] = f"{sym} (Exited on {next_date.strftime('%Y-%m-%d')} due to {exit_reason})"
                del active_positions[slot_id]
                slots_freed_this_candle.append(slot_id)

        # ---------------------------------------------------------------------
        # STEP 2: FILL EMPTY SLOTS WITH NEW VALID STANDALONE ENTRIES
        # ---------------------------------------------------------------------
        if free_slots:
            active_symbols = set([pos["symbol"] for pos in active_positions.values()])
            candidates = []

            for sym in TARGET_UNIVERSE:
                if sym not in etf_data:
                    continue
                if sym in active_symbols:
                    continue
                if curr_date not in etf_data[sym].index or next_date not in etf_data[sym].index:
                    continue

                row = etf_data[sym].loc[curr_date]

                # Standalone Entry: 3 Chartink Rules
                if row["Entry_Signal"]:
                    candidates.append(sym)

            # Fill available free slots
            for sym in candidates:
                if not free_slots:
                    break

                entry_price = etf_data[sym].loc[next_date, "Open"]
                if entry_price <= 0:
                    continue

                # Sizing: Portfolio Equity / 10 slots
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
                prev_owner = slot_last_owner.get(slot_id, "None (Initial Portfolio Allocation)")

                active_positions[slot_id] = {
                    "symbol": sym,
                    "entry_date": next_date,
                    "entry_price": entry_price,
                    "shares": shares,
                    "cost_basis": actual_cost,
                    "max_close_so_far": etf_data[sym].loc[curr_date, "Close"],
                    "high_so_far": etf_data[sym].loc[curr_date, "High"],
                    "low_so_far": etf_data[sym].loc[curr_date, "Low"],
                    "entry_reason": f"{sym} IN: Occupied Slot {slot_id} [Replaced {prev_owner}] (3 Chartink Rules: ST GREEN + Close > SMA50 + Volume > SMA16)"
                }

        # Slots freed during this candle exit on next_date, so they become available for entry evaluation on next_date (entering on next_date+1)
        if slots_freed_this_candle:
            free_slots.extend(slots_freed_this_candle)
            free_slots.sort()

    # Final Liquidation
    last_date = dates[-1]
    for slot_id, pos in list(active_positions.items()):
        sym = pos["symbol"]
        if last_date in etf_data[sym].index:
            exit_price = etf_data[sym].loc[last_date, "Close"]
        else:
            exit_price = pos["entry_price"]

        exit_val = pos["shares"] * exit_price
        cash_balance += exit_val

        pnl_inr = exit_val - pos["cost_basis"]
        pnl_pct = ((exit_price - pos["entry_price"]) / pos["entry_price"]) * 100.0

        completed_trades.append({
            "trade_id": len(completed_trades) + 1,
            "slot_id": slot_id,
            "symbol": sym,
            "action": f"{sym} OUT",
            "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
            "entry_price_inr": round(pos["entry_price"], 2),
            "allocated_cash_inr": round(pos["cost_basis"], 2),
            "shares_qty": pos["shares"],
            "exit_date": last_date.strftime("%Y-%m-%d"),
            "exit_price_inr": round(exit_price, 2),
            "realized_pnl_inr": round(pnl_inr, 2),
            "return_pct": round(pnl_pct, 2),
            "peak_mfe_pct": round(pnl_pct, 2),
            "max_drawdown_mae_pct": 0.0,
            "holding_days": (last_date - pos["entry_date"]).days,
            "entry_reason": pos["entry_reason"],
            "exit_reason": "End of Backtest Liquidation",
            "account_cash_after_exit_inr": round(cash_balance, 2),
            "is_win": bool(pnl_inr > 0)
        })

    trades_df = pd.DataFrame(completed_trades)
    equity_df = pd.DataFrame(daily_equity_curve).set_index("Date")

    # Metrics Summary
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
    nifty_cagr_pct = (((nifty_end / nifty_start) ** (1.0 / years)) - 1.0) * 100.0

    wins = trades_df[trades_df["realized_pnl_inr"] > 0]
    win_rate = (len(wins) / len(trades_df) * 100.0) if len(trades_df) > 0 else 0.0
    gross_p = wins["realized_pnl_inr"].sum() if not wins.empty else 0.0
    gross_l = abs(trades_df[trades_df["realized_pnl_inr"] <= 0]["realized_pnl_inr"].sum())
    profit_factor = (gross_p / gross_l) if gross_l > 0 else 999.0

    summary_df = pd.DataFrame([
        {"Metric": "Strategy Account Capital", "Value": f"INR {initial_capital:,.2f}"},
        {"Metric": "Maximum Concurrent Slots", "Value": f"{max_slots} Slots Maximum (INR 25,000/slot initial)"},
        {"Metric": "Final Account Equity", "Value": f"INR {final_equity:,.2f}"},
        {"Metric": "Total Portfolio Cumulative Return", "Value": f"{tot_ret_pct:+.2f}%"},
        {"Metric": "Portfolio Compound Annual CAGR", "Value": f"{cagr_pct:.2f}% per year"},
        {"Metric": "Maximum Portfolio Drawdown", "Value": f"{max_dd_pct:.2f}%"},
        {"Metric": "Total Completed Slot Trades", "Value": len(trades_df)},
        {"Metric": "Slot Trade Win Rate (%)", "Value": f"{win_rate:.1f}%"},
        {"Metric": "Portfolio Profit Factor", "Value": f"{profit_factor:.2f}"},
        {"Metric": "Average Slot Holding Period", "Value": f"{trades_df['holding_days'].mean():.1f} Days"},
        {"Metric": "Benchmark Nifty 50 Return", "Value": f"{nifty_ret_pct:+.2f}%"},
        {"Metric": "Benchmark Nifty 50 CAGR", "Value": f"{nifty_cagr_pct:.2f}% per year"},
        {"Metric": "NET STRATEGY ALPHA / OUTPERFORMANCE", "Value": f"{tot_ret_pct - nifty_ret_pct:+.2f}% Net Alpha over Nifty 50!"},
    ])

    # Output Files
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    excel_file = out_path / "1d_tf_etf_10slot_portfolio_trades.xlsx"
    csv_file = out_path / "1d_tf_etf_10slot_portfolio_trades.csv"

    try:
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Overall_Performance_Metrics", index=False)
            trades_df.to_excel(writer, sheet_name="All_Trades_Log", index=False)
        print(f"\n[+] 10-SLOT EXCEL REPORT SAVED : {excel_file.resolve()}")
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_alt = out_path / f"1d_tf_etf_10slot_portfolio_trades_{ts}.xlsx"
        with pd.ExcelWriter(excel_alt, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Overall_Performance_Metrics", index=False)
            trades_df.to_excel(writer, sheet_name="All_Trades_Log", index=False)
        print(f"\n[+] 10-SLOT EXCEL REPORT SAVED TO ALT PATH : {excel_alt.resolve()}")

    try:
        trades_df.to_csv(csv_file, index=False)
        print(f"[+] 10-SLOT CSV Trade Log saved : {csv_file.resolve()}")
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_alt = out_path / f"1d_tf_etf_10slot_portfolio_trades_{ts}.csv"
        trades_df.to_csv(csv_alt, index=False)
        print(f"[+] 10-SLOT CSV Trade Log saved to ALT PATH : {csv_alt.resolve()}")

    print("\n" + "=" * 90)
    print("STRICT 10-SLOT PORTFOLIO ENGINE PERFORMANCE SUMMARY")
    print("=" * 90)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 90)
    print("SAMPLE 10-SLOT TRADE LOG (DYNAMIC RE-ENTRY AFTER EXITS)")
    print("=" * 90)
    cols = ["trade_id", "slot_id", "symbol", "entry_date", "entry_price_inr", "shares_qty", "exit_date", "exit_price_inr", "return_pct", "exit_reason"]
    print(trades_df[cols].head(20).to_string(index=False))
    print("=" * 90)

    return trades_df, summary_df


if __name__ == "__main__":
    run_10slot_portfolio_engine()
