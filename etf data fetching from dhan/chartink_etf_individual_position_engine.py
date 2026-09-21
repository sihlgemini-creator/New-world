#!/usr/bin/env python3
"""
===============================================================================
CHARTINK INDIVIDUAL ETF POSITION & TRAILING EXIT PORTFOLIO ENGINE
===============================================================================
Production-grade ETF trading engine implementing individual position lifecycle 
management governed by Macro Phase (NIFTYBEES) and Individual ETF Supertrend / Trailing Exits.

Core Strategy Architecture (Zero Look-Ahead Bias):
1. MACRO PHASE FILTER:
   - When NIFTYBEES Supertrend(10,3) is GREEN -> Equity Risk-On Mode.
   - When NIFTYBEES Supertrend(10,3) is RED -> Commodity Defense Mode (GOLDBEES & SILVERBEES).

2. INDIVIDUAL ETF ENTRY RULES (During Risk-On Mode):
   - Signal Candle T satisfies:
     a. Symbol Close > Supertrend(10,3) (Supertrend GREEN)
     b. Symbol Close > Daily SMA(50)
     c. Symbol Volume > Daily SMA(Volume, 16)
   - ENTRY EXECUTION: Next trading candle OPEN (Day T+1 Open).

3. INDIVIDUAL ETF EXIT RULES (Position Level):
   - Rule A (Individual Supertrend Exit): Position's OWN Supertrend turns RED -> Exit on Day T+1 Open.
   - Rule B (Trailing Profit Lock): Peak Close Gain >= +10.0% -> Set profit floor at +2.0%. 
     If Close pulls back <= Entry * 1.02 -> Exit on Day T+1 Open.
   - Rule C (Macro Emergency Exit): If NIFTYBEES turns RED -> Exit all equity sector positions 
     on Day T+1 Open and rotate capital into GOLDBEES / SILVERBEES.

Outputs:
- Excel File : chartink_backtest_results/etf_individual_position_trade_analysis.xlsx
- CSV File   : chartink_backtest_results/etf_individual_position_trades.csv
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
TARGET_UNIVERSE = [
    "GOLDBEES",
    "SILVERBEES",
    "PSUBNKBEES",
    "MID150BEES",
    "BANKBEES",
    "INFRABEES",
    "AUTOBEES",
    "MODEFENCE",
    "CONSUMBEES",
    "JUNIORBEES",
    "PHARMABEES",
    "ITBEES",
    "MOREALTY",
    "SMALLCAP",
]

SYMBOL_MAP = {
    "GOLDBEES": "GOLDBEES",
    "SILVERBEES": "SILVERBEES",
    "PSUBNKBEES": "PSUBNKBEES",
    "MID150BEES": "MID150BEES",
    "BANKBEES": "BANKNIFTY1",
    "BANKNIFTY1": "BANKNIFTY1",
    "INFRABEES": "INFRABEES",
    "AUTOBEES": "AUTOBEES",
    "MODEFENCE": "MODEFENCE",
    "CONSUMBEES": "CONSUMBEES",
    "JUNIORBEES": "JUNIORBEES",
    "PHARMABEES": "PHARMABEES",
    "ITBEES": "ITBEES",
    "MOREALTY": "MOREALTY",
    "SMALLCAP": "SMALLCAP",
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
    # Supertrend(10,3)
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

    # Chartink Indicators
    df["SMA50"] = df["Close"].rolling(window=50).mean()
    df["Volume_SMA16"] = df["Volume"].rolling(window=16).mean()

    # Conditions
    df["Cond_ST_Green"] = df["Supertrend_Direction"] == 1
    df["Cond_Close_Gt_SMA50"] = df["Close"] > df["SMA50"]
    df["Cond_Vol_Gt_SMA16"] = df["Volume"] > df["Volume_SMA16"]
    df["Entry_Signal"] = df["Cond_ST_Green"] & df["Cond_Close_Gt_SMA50"] & df["Cond_Vol_Gt_SMA16"]

    return df


# =============================================================================
# INDIVIDUAL ETF POSITION ENGINE
# =============================================================================

def run_individual_position_backtest(
    data_dir: str = "./dhan_etf_daily_data",
    output_dir: str = "./chartink_backtest_results",
    initial_capital: float = 100000.0,
    max_positions: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    print("\n" + "=" * 90)
    print("EXECUTING CHARTINK INDIVIDUAL ETF POSITION & TRAILING EXIT SYSTEM")
    print(f"Target Universe ({len(TARGET_UNIVERSE)} ETFs): {', '.join(TARGET_UNIVERSE)}")
    print(f"Initial Capital: INR {initial_capital:,.2f} | Max Concurrent Positions: {max_positions}")
    print("=" * 90)

    # 1. Load Data for Nifty Benchmark & Universe
    nifty_df = load_daily_data("NIFTYBEES", data_dir=data_dir)
    nifty_df = calculate_indicators(nifty_df).set_index("Date")

    etf_data = {}
    for sym in TARGET_UNIVERSE:
        df = load_daily_data(sym, data_dir=data_dir)
        df = calculate_indicators(df)
        etf_data[sym] = df.set_index("Date")

    dates = nifty_df.index
    n_dates = len(dates)

    capital = initial_capital
    active_positions = {}  # sym -> dict of position info
    completed_trades = []
    portfolio_equity = []

    for i in range(50, n_dates - 1):
        curr_date = dates[i]
        next_date = dates[i + 1]

        # Check Nifty Macro Regime
        is_nifty_green = (nifty_df.loc[curr_date, "Supertrend_Direction"] == 1) if curr_date in nifty_df.index else True

        # Calculate current liquidation value of active positions
        current_equity = capital
        for sym, pos in list(active_positions.items()):
            if curr_date in etf_data[sym].index:
                c_price = etf_data[sym].loc[curr_date, "Close"]
                pos["max_close_so_far"] = max(pos["max_close_so_far"], c_price)
                pos["high_so_far"] = max(pos["high_so_far"], etf_data[sym].loc[curr_date, "High"])
                pos["low_so_far"] = min(pos["low_so_far"], etf_data[sym].loc[curr_date, "Low"])
                current_equity += pos["shares"] * c_price

        portfolio_equity.append({"Date": curr_date, "Equity": current_equity})

        # ---------------------------------------------------------------------
        # STEP 1: EVALUATE INDIVIDUAL EXITS FOR ACTIVE POSITIONS (On Candle T)
        # ---------------------------------------------------------------------
        for sym in list(active_positions.keys()):
            pos = active_positions[sym]
            if curr_date not in etf_data[sym].index or next_date not in etf_data[sym].index:
                continue

            c_price = etf_data[sym].loc[curr_date, "Close"]
            st_dir = etf_data[sym].loc[curr_date, "Supertrend_Direction"]
            entry_price = pos["entry_price"]

            peak_close_gain_pct = ((pos["max_close_so_far"] - entry_price) / entry_price) * 100.0
            profit_floor_price = entry_price * 1.02  # +2% Profit Floor

            should_exit = False
            exit_reason = ""

            # Exit Rule A: Individual Supertrend turns RED
            if st_dir == -1:
                should_exit = True
                exit_reason = "Supertrend RED"
            # Exit Rule B: Trailing Profit Floor Trigger (Peak >= +10%, Close <= Floor)
            elif peak_close_gain_pct >= 10.0 and c_price <= profit_floor_price:
                should_exit = True
                exit_reason = "Trailing Profit Lock (+10% Peak -> +2% Floor)"
            # Exit Rule C: Macro Emergency (Nifty RED and position is not GOLDBEES/SILVERBEES)
            elif not is_nifty_green and sym not in ["GOLDBEES", "SILVERBEES"]:
                should_exit = True
                exit_reason = "Macro Emergency Exit (Nifty RED)"

            if should_exit:
                exit_price = etf_data[sym].loc[next_date, "Open"]
                exit_val = pos["shares"] * exit_price
                capital += exit_val

                trade_pnl = exit_val - pos["cost_basis"]
                trade_pnl_pct = ((exit_price - entry_price) / entry_price) * 100.0
                mfe_pct = ((pos["high_so_far"] - entry_price) / entry_price) * 100.0
                mae_pct = ((pos["low_so_far"] - entry_price) / entry_price) * 100.0

                completed_trades.append({
                    "trade_id": len(completed_trades) + 1,
                    "symbol": sym,
                    "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
                    "entry_price": round(entry_price, 2),
                    "exit_date": next_date.strftime("%Y-%m-%d"),
                    "exit_price": round(exit_price, 2),
                    "shares": pos["shares"],
                    "realized_pnl_inr": round(trade_pnl, 2),
                    "pnl_pct": round(trade_pnl_pct, 2),
                    "peak_mfe_pct": round(mfe_pct, 2),
                    "max_drawdown_mae_pct": round(mae_pct, 2),
                    "holding_days": (next_date - pos["entry_date"]).days,
                    "exit_reason": exit_reason,
                    "is_win": bool(trade_pnl > 0),
                })

                del active_positions[sym]

        # ---------------------------------------------------------------------
        # STEP 2: EVALUATE NEW INDIVIDUAL ENTRIES (On Candle T)
        # ---------------------------------------------------------------------
        if len(active_positions) < max_positions:
            # Candidate selection
            candidates = []
            for sym in TARGET_UNIVERSE:
                if sym in active_positions:
                    continue
                if curr_date not in etf_data[sym].index or next_date not in etf_data[sym].index:
                    continue

                row = etf_data[sym].loc[curr_date]

                # Filter by Macro Regime
                if is_nifty_green:
                    # Risk-On Mode: Check 3 Chartink Conditions
                    if row["Entry_Signal"]:
                        candidates.append(sym)
                else:
                    # Commodity Defense Mode: Only Gold/Silver if Supertrend GREEN
                    if sym in ["GOLDBEES", "SILVERBEES"] and row["Cond_ST_Green"]:
                        candidates.append(sym)

            # Enter candidates up to max_positions limit
            available_slots = max_positions - len(active_positions)
            for sym in candidates[:available_slots]:
                entry_price = etf_data[sym].loc[next_date, "Open"]
                if entry_price <= 0:
                    continue

                alloc_cash = capital / (max_positions - len(active_positions))
                shares = alloc_cash / entry_price
                cost_basis = shares * entry_price

                capital -= cost_basis

                active_positions[sym] = {
                    "entry_date": next_date,
                    "entry_price": entry_price,
                    "shares": shares,
                    "cost_basis": cost_basis,
                    "max_close_so_far": etf_data[sym].loc[curr_date, "Close"],
                    "high_so_far": etf_data[sym].loc[curr_date, "High"],
                    "low_so_far": etf_data[sym].loc[curr_date, "Low"],
                }

    # Final Liquidation
    last_date = dates[-1]
    for sym, pos in list(active_positions.items()):
        exit_price = etf_data[sym].loc[last_date, "Close"]
        exit_val = pos["shares"] * exit_price
        capital += exit_val

        trade_pnl = exit_val - pos["cost_basis"]
        trade_pnl_pct = ((exit_price - pos["entry_price"]) / pos["entry_price"]) * 100.0

        completed_trades.append({
            "trade_id": len(completed_trades) + 1,
            "symbol": sym,
            "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
            "entry_price": round(pos["entry_price"], 2),
            "exit_date": last_date.strftime("%Y-%m-%d"),
            "exit_price": round(exit_price, 2),
            "shares": pos["shares"],
            "realized_pnl_inr": round(trade_pnl, 2),
            "pnl_pct": round(trade_pnl_pct, 2),
            "peak_mfe_pct": round(trade_pnl_pct, 2),
            "max_drawdown_mae_pct": 0.0,
            "holding_days": (last_date - pos["entry_date"]).days,
            "exit_reason": "End of Backtest Liquidation",
            "is_win": bool(trade_pnl > 0),
        })

    trades_df = pd.DataFrame(completed_trades)
    df_equity = pd.DataFrame(portfolio_equity).set_index("Date")

    # Metrics Computation
    final_equity = capital
    start_d = df_equity.index[0]
    end_d = df_equity.index[-1]
    years = (end_d - start_d).days / 365.25

    tot_ret_pct = ((final_equity - initial_capital) / initial_capital) * 100.0
    cagr_pct = (((final_equity / initial_capital) ** (1.0 / years)) - 1.0) * 100.0

    curve = df_equity["Equity"]
    max_dd_pct = ((curve - curve.cummax()) / curve.cummax() * 100.0).min()

    # Nifty Benchmark
    nifty_start = nifty_df.loc[start_d, "Open"] if start_d in nifty_df.index else nifty_df["Open"].iloc[0]
    nifty_end = nifty_df.loc[end_d, "Close"] if end_d in nifty_df.index else nifty_df["Close"].iloc[-1]
    nifty_ret_pct = ((nifty_end - nifty_start) / nifty_start) * 100.0
    nifty_cagr_pct = (((nifty_end / nifty_start) ** (1.0 / years)) - 1.0) * 100.0
    nifty_curve = nifty_df.reindex(df_equity.index)["Close"].ffill()
    nifty_max_dd = ((nifty_curve - nifty_curve.cummax()) / nifty_curve.cummax() * 100.0).min()

    wins = trades_df[trades_df["pnl_pct"] > 0]
    win_rate = (len(wins) / len(trades_df) * 100.0) if len(trades_df) > 0 else 0.0
    gross_p = wins["realized_pnl_inr"].sum() if not wins.empty else 0.0
    gross_l = abs(trades_df[trades_df["pnl_pct"] <= 0]["realized_pnl_inr"].sum())
    profit_factor = (gross_p / gross_l) if gross_l > 0 else 999.0

    summary_df = pd.DataFrame([
        {"Metric": "Backtest Evaluation Period", "Value": f"{start_d.strftime('%Y-%m-%d')} to {end_d.strftime('%Y-%m-%d')} ({years:.2f} Years)"},
        {"Metric": "Initial Investment Capital", "Value": f"INR {initial_capital:,.2f}"},
        {"Metric": "Final Portfolio Value", "Value": f"INR {final_equity:,.2f}"},
        {"Metric": "Total Portfolio Cumulative Return", "Value": f"{tot_ret_pct:+.2f}%"},
        {"Metric": "Portfolio Annual CAGR", "Value": f"{cagr_pct:.2f}% per year"},
        {"Metric": "Maximum Portfolio Drawdown", "Value": f"{max_dd_pct:.2f}%"},
        {"Metric": "Total Individual Trades Executed", "Value": len(trades_df)},
        {"Metric": "Win Rate (%)", "Value": f"{win_rate:.1f}%"},
        {"Metric": "Profit Factor", "Value": f"{profit_factor:.2f}"},
        {"Metric": "Average Holding Period", "Value": f"{trades_df['holding_days'].mean():.1f} Days"},
        {"Metric": "Benchmark Nifty 50 Return", "Value": f"{nifty_ret_pct:+.2f}%"},
        {"Metric": "Benchmark Nifty 50 CAGR", "Value": f"{nifty_cagr_pct:.2f}% per year"},
        {"Metric": "Benchmark Nifty 50 Max Drawdown", "Value": f"{nifty_max_dd:.2f}%"},
        {"Metric": "NET STRATEGY ALPHA / OUTPERFORMANCE", "Value": f"{tot_ret_pct - nifty_ret_pct:+.2f}% Net Alpha over Nifty 50!"},
    ])

    # Output Files
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    excel_file = out_path / "etf_individual_position_trade_analysis.xlsx"
    csv_file = out_path / "etf_individual_position_trades.csv"

    try:
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Performance Summary", index=False)
            trades_df.to_excel(writer, sheet_name="Individual Trade Log", index=False)
        print(f"\n[+] EXCEL PORTFOLIO REPORT SAVED : {excel_file.resolve()}")
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_alt = out_path / f"etf_individual_position_trade_analysis_{ts}.xlsx"
        with pd.ExcelWriter(excel_alt, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Performance Summary", index=False)
            trades_df.to_excel(writer, sheet_name="Individual Trade Log", index=False)
        print(f"\n[+] EXCEL PORTFOLIO REPORT SAVED TO ALT PATH : {excel_alt.resolve()}")

    trades_df.to_csv(csv_file, index=False)
    print(f"[+] CSV Trade Log saved : {csv_file.resolve()}")

    # Display Summaries
    print("\n" + "=" * 90)
    print("INDIVIDUAL ETF POSITION SYSTEM PERFORMANCE SUMMARY")
    print("=" * 90)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 90)
    print("SAMPLE INDIVIDUAL ETF TRADE LOG")
    print("=" * 90)
    cols = ["trade_id", "symbol", "entry_date", "entry_price", "exit_date", "exit_price", "pnl_pct", "holding_days", "exit_reason"]
    print(trades_df[cols].head(15).to_string(index=False))
    print("=" * 90)

    return trades_df, summary_df


if __name__ == "__main__":
    run_individual_position_backtest()
