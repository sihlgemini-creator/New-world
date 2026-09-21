#!/usr/bin/env python3
"""
===============================================================================
CHARTINK CORE-6 DYNAMIC ETF PORTFOLIO & TRADE ANALYSIS ENGINE
===============================================================================
Production-grade dynamic multi-asset portfolio management engine driven strictly
by the Supertrend(10,3) decision signals of the 6 Core ETFs:
  NIFTYBEES, GOLDBEES, SILVERBEES, PSUBNKBEES, MID150BEES, AUTOBEES

Core Strategy Architecture (Zero Look-Ahead Bias):
- Decision signals evaluated on completed daily candle T.
- All portfolio rebalance trades execute strictly on Day T+1 OPEN prices.

Portfolio Basket Allocation Rules:
1. REGIME A (Full Equity Growth Mode - Nifty GREEN & Midcap GREEN):
   - Equal Weight Basket across active outperformers:
     PSUBNKBEES (25%), MID150BEES (25%), AUTOBEES (25%), SILVERBEES (25%)
2. REGIME B (Capital Protection / Commodity Hedge Mode - Nifty RED or Midcap RED):
   - Equal Weight Basket across active safe-havens & credit outperformer:
     GOLDBEES (50%), SILVERBEES (50%) [Include PSUBNKBEES if PSU Bank is GREEN].

Trade Lifecycle Analytics:
- Detailed Trade Log recording every Portfolio Rebalance Regime event.
- Realized Return %, MFE % (Peak Upside), MAE % (Max Drawdown), Holding Days.
- Outputs Excel report to chartink_backtest_results/etf_portfolio_trade_analysis.xlsx.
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
# CONFIGURATION & SYMBOL MAP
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
# DYNAMIC PORTFOLIO SIMULATOR & TRADE LOG GENERATOR
# =============================================================================

def run_portfolio_trade_analysis(
    data_dir: str = "./dhan_etf_daily_data",
    output_dir: str = "./chartink_backtest_results",
    initial_capital: float = 100000.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    print("\n" + "=" * 90)
    print("EXECUTING CHARTINK CORE-6 DYNAMIC ETF PORTFOLIO & TRADE ANALYSIS ENGINE")
    print(f"Core Decision Signal Universe: {', '.join(CORE_6_UNIVERSE)}")
    print(f"Initial Capital: INR {initial_capital:,.2f}")
    print("=" * 90)

    # 1. Load Data
    etf_data = {}
    for s in CORE_6_UNIVERSE:
        df = load_daily_data(s, data_dir=data_dir)
        df = calculate_supertrend(df)
        etf_data[s] = df.set_index("Date")

    # Align dates
    dates = etf_data["NIFTYBEES"].index
    n_dates = len(dates)

    opens = pd.DataFrame({s: etf_data[s]["Open"] for s in CORE_6_UNIVERSE}).sort_index().ffill()
    highs = pd.DataFrame({s: etf_data[s]["High"] for s in CORE_6_UNIVERSE}).sort_index().ffill()
    lows = pd.DataFrame({s: etf_data[s]["Low"] for s in CORE_6_UNIVERSE}).sort_index().ffill()
    closes = pd.DataFrame({s: etf_data[s]["Close"] for s in CORE_6_UNIVERSE}).sort_index().ffill()
    st_dirs = pd.DataFrame({s: etf_data[s]["Supertrend_Direction"] for s in CORE_6_UNIVERSE}).sort_index().ffill()

    # Simulation Variables
    capital = initial_capital
    portfolio_values = []
    regime_trades = []

    current_regime_name = None
    current_regime_start_idx = None
    current_regime_start_date = None
    current_regime_entry_val = None
    current_basket_str = None
    current_target_weights = {s: 0.0 for s in CORE_6_UNIVERSE}
    current_shares = {s: 0.0 for s in CORE_6_UNIVERSE}

    for i in range(50, n_dates - 1):
        curr_date = dates[i]
        next_date = dates[i + 1]

        # Signal evaluation at Day T (curr_date)
        st_t = st_dirs.loc[curr_date]

        is_nifty_green = (st_t["NIFTYBEES"] == 1)
        is_gold_green = (st_t["GOLDBEES"] == 1)
        is_silver_green = (st_t["SILVERBEES"] == 1)
        is_psu_green = (st_t["PSUBNKBEES"] == 1)
        is_mid_green = (st_t["MID150BEES"] == 1)
        is_auto_green = (st_t["AUTOBEES"] == 1)

        target_weights = {s: 0.0 for s in CORE_6_UNIVERSE}

        # Determine 3-Regime Name & Basket
        if is_nifty_green and is_mid_green:
            regime_name = "REGIME A: Broad Equity Growth Expansion"
            eligible = []
            if is_psu_green: eligible.append("PSUBNKBEES")
            if is_mid_green: eligible.append("MID150BEES")
            if is_auto_green: eligible.append("AUTOBEES")
            if is_silver_green: eligible.append("SILVERBEES")
            if not eligible: eligible = ["NIFTYBEES"]

        elif is_psu_green or is_auto_green:
            regime_name = "REGIME B: Sectoral Rotation (Credit & Auto Momentum)"
            eligible = []
            if is_psu_green: eligible.append("PSUBNKBEES")
            if is_auto_green: eligible.append("AUTOBEES")
            if is_silver_green: eligible.append("SILVERBEES")
            if not eligible: eligible = ["GOLDBEES"]

        else:
            regime_name = "REGIME C: Pure Commodity Capital Protection"
            # Strict Pure Commodity Defense Mode: ONLY GOLDBEES & SILVERBEES
            eligible = ["GOLDBEES", "SILVERBEES"]

        # Filter out ETFs that have no valid open price on next_date (e.g. SILVERBEES prior to Feb 2022)
        next_opens = opens.loc[next_date]
        valid_eligible = [s for s in eligible if s in next_opens and not pd.isna(next_opens[s]) and next_opens[s] > 0]
        if not valid_eligible:
            valid_eligible = ["GOLDBEES"]

        w = 1.0 / len(valid_eligible)
        for s in valid_eligible:
            target_weights[s] = w

        basket_str = " + ".join([f"{s} ({w*100:.0f}%)" for s, w in target_weights.items() if w > 0])

        next_opens = opens.loc[next_date]

        # If regime changed or initial setup
        if current_regime_name != regime_name or current_basket_str != basket_str:
            # Liquidate current shares at next_opens
            if current_regime_start_idx is not None:
                liquidated_val = sum([current_shares[s] * next_opens[s] for s in CORE_6_UNIVERSE if current_shares[s] > 0])
                if liquidated_val > 0:
                    capital = liquidated_val

                exit_date = next_date
                exit_idx = i + 1

                # Calculate peak MFE and MAE during holding period
                slice_dates = dates[current_regime_start_idx : exit_idx + 1]
                slice_vals = []
                for sd in slice_dates:
                    v = sum([current_shares[s] * closes.loc[sd, s] for s in CORE_6_UNIVERSE if current_shares[s] > 0])
                    slice_vals.append(v)

                slice_series = pd.Series(slice_vals)
                max_val = slice_series.max() if not slice_series.empty else capital
                min_val = slice_series.min() if not slice_series.empty else capital

                regime_pnl_pct = ((capital - current_regime_entry_val) / current_regime_entry_val) * 100.0
                mfe_pct = ((max_val - current_regime_entry_val) / current_regime_entry_val) * 100.0
                mae_pct = ((min_val - current_regime_entry_val) / current_regime_entry_val) * 100.0
                holding_days = (exit_date - current_regime_start_date).days

                regime_trades.append({
                    "trade_id": len(regime_trades) + 1,
                    "regime_name": current_regime_name,
                    "portfolio_basket": current_basket_str,
                    "entry_date": current_regime_start_date.strftime("%Y-%m-%d"),
                    "entry_portfolio_val": round(current_regime_entry_val, 2),
                    "exit_date": exit_date.strftime("%Y-%m-%d"),
                    "exit_portfolio_val": round(capital, 2),
                    "pnl_pct": round(regime_pnl_pct, 2),
                    "peak_mfe_pct": round(mfe_pct, 2),
                    "max_drawdown_mae_pct": round(mae_pct, 2),
                    "holding_days": holding_days,
                    "is_win": bool(regime_pnl_pct > 0)
                })

            # Buy new shares at next_opens
            current_regime_name = regime_name
            current_regime_start_idx = i + 1
            current_regime_start_date = next_date
            current_regime_entry_val = capital
            current_basket_str = basket_str
            current_target_weights = target_weights

            current_shares = {s: (capital * target_weights[s]) / next_opens[s] if next_opens[s] > 0 and target_weights[s] > 0 else 0.0 for s in CORE_6_UNIVERSE}

        # Daily Portfolio Value tracking based on current shares & daily close
        next_closes = closes.loc[next_date]
        daily_val = sum([current_shares[s] * next_closes[s] for s in CORE_6_UNIVERSE if current_shares[s] > 0])
        portfolio_values.append({"Date": next_date, "Portfolio_Value": daily_val})

    # Close final trade
    if current_regime_start_idx is not None:
        last_date = dates[-1]
        regime_pnl_pct = ((capital - current_regime_entry_val) / current_regime_entry_val) * 100.0
        regime_trades.append({
            "trade_id": len(regime_trades) + 1,
            "regime_name": current_regime_name,
            "portfolio_basket": current_basket_str,
            "entry_date": current_regime_start_date.strftime("%Y-%m-%d"),
            "entry_portfolio_val": round(current_regime_entry_val, 2),
            "exit_date": last_date.strftime("%Y-%m-%d"),
            "exit_portfolio_val": round(capital, 2),
            "pnl_pct": round(regime_pnl_pct, 2),
            "peak_mfe_pct": round(regime_pnl_pct, 2),
            "max_drawdown_mae_pct": 0.0,
            "holding_days": (last_date - current_regime_start_date).days,
            "is_win": bool(regime_pnl_pct > 0)
        })

    df_port = pd.DataFrame(portfolio_values).set_index("Date")
    trades_df = pd.DataFrame(regime_trades)

    # Calculate Portfolio Performance Summary
    start_d = df_port.index[0]
    end_d = df_port.index[-1]
    years = (end_d - start_d).days / 365.25

    tot_ret_pct = ((capital - initial_capital) / initial_capital) * 100.0
    cagr_pct = (((capital / initial_capital) ** (1.0 / years)) - 1.0) * 100.0

    curve = df_port["Portfolio_Value"]
    max_dd_pct = ((curve - curve.cummax()) / curve.cummax() * 100.0).min()

    # Nifty Buy & Hold Benchmark
    nifty_start = opens.loc[start_d, "NIFTYBEES"]
    nifty_end = opens.loc[end_d, "NIFTYBEES"]
    nifty_ret_pct = ((nifty_end - nifty_start) / nifty_start) * 100.0
    nifty_cagr_pct = (((nifty_end / nifty_start) ** (1.0 / years)) - 1.0) * 100.0
    nifty_curve = opens.loc[df_port.index, "NIFTYBEES"]
    nifty_max_dd = ((nifty_curve - nifty_curve.cummax()) / nifty_curve.cummax() * 100.0).min()

    closed_t = trades_df[trades_df["holding_days"] > 0]
    wins = closed_t[closed_t["pnl_pct"] > 0]
    win_rate = (len(wins) / len(closed_t) * 100.0) if len(closed_t) > 0 else 0.0
    
    gross_p = wins["pnl_pct"].sum() if not wins.empty else 0.0
    gross_l = abs(closed_t[closed_t["pnl_pct"] <= 0]["pnl_pct"].sum())
    profit_factor = (gross_p / gross_l) if gross_l > 0 else 999.0

    summary_df = pd.DataFrame([
        {"Metric": "Backtest Evaluation Period", "Value": f"{start_d.strftime('%Y-%m-%d')} to {end_d.strftime('%Y-%m-%d')} ({years:.2f} Years)"},
        {"Metric": "Initial Investment Capital", "Value": f"INR {initial_capital:,.2f}"},
        {"Metric": "Final Portfolio Value", "Value": f"INR {capital:,.2f}"},
        {"Metric": "Total Portfolio Cumulative Return", "Value": f"{tot_ret_pct:+.2f}%"},
        {"Metric": "Portfolio Annual CAGR", "Value": f"{cagr_pct:.2f}% per year"},
        {"Metric": "Maximum Portfolio Drawdown", "Value": f"{max_dd_pct:.2f}%"},
        {"Metric": "Portfolio Rebalance Trades Evaluated", "Value": len(closed_t)},
        {"Metric": "Portfolio Rebalance Win Rate", "Value": f"{win_rate:.1f}%"},
        {"Metric": "Portfolio Profit Factor", "Value": f"{profit_factor:.2f}"},
        {"Metric": "Benchmark Nifty 50 Cumulative Return", "Value": f"{nifty_ret_pct:+.2f}%"},
        {"Metric": "Benchmark Nifty 50 Annual CAGR", "Value": f"{nifty_cagr_pct:.2f}% per year"},
        {"Metric": "Benchmark Nifty 50 Max Drawdown", "Value": f"{nifty_max_dd:.2f}%"},
        {"Metric": "NET STRATEGY ALPHA / OUTPERFORMANCE", "Value": f"{tot_ret_pct - nifty_ret_pct:+.2f}% Net Alpha over Nifty 50!"},
    ])

    # Output Files
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    excel_file = out_path / "etf_portfolio_trade_analysis.xlsx"
    csv_file = out_path / "etf_portfolio_trade_log.csv"

    try:
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Portfolio Performance Summary", index=False)
            trades_df.to_excel(writer, sheet_name="Detailed Portfolio Trade Log", index=False)
        print(f"\n[+] EXCEL PORTFOLIO REPORT SAVED : {excel_file.resolve()}")
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_alt = out_path / f"etf_portfolio_trade_analysis_{ts}.xlsx"
        with pd.ExcelWriter(excel_alt, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Portfolio Performance Summary", index=False)
            trades_df.to_excel(writer, sheet_name="Detailed Portfolio Trade Log", index=False)
        print(f"\n[+] EXCEL PORTFOLIO REPORT SAVED TO ALT PATH : {excel_alt.resolve()}")

    trades_df.to_csv(csv_file, index=False)
    print(f"[+] CSV Portfolio Trade Log saved : {csv_file.resolve()}")

    # Display Print Tables
    print("\n" + "=" * 90)
    print("PORTFOLIO PERFORMANCE SUMMARY (CORE-6 DECISION MODEL)")
    print("=" * 90)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 90)
    print("SAMPLE DETAILED PORTFOLIO REBALANCE TRADE LOG")
    print("=" * 90)
    cols = ["trade_id", "entry_date", "exit_date", "pnl_pct", "peak_mfe_pct", "max_drawdown_mae_pct", "holding_days", "portfolio_basket"]
    print(trades_df[cols].head(15).to_string(index=False))
    print("=" * 90)

    return trades_df, summary_df


if __name__ == "__main__":
    run_portfolio_trade_analysis()
