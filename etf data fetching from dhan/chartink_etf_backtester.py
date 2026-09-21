#!/usr/bin/env python3
"""
===============================================================================
CHARTINK SUPERTREND GREEN + SMA ETF DEDICATED BACKTEST ENGINE
===============================================================================
Production-grade standalone backtester with Excursion Analytics & Trailing Profit Lock.

Strategy Conditions (Evaluated on Completed Signal Candle - Day N):
- Condition 1: Daily Close > Daily Supertrend(10,3)           [Supertrend Already Green]
- Condition 2: Daily Close > Daily SMA(50) on Daily Close      [Price > SMA50]
- Condition 3: Daily Volume > Daily SMA(16) on Daily Volume    [Volume > Volume SMA16]

Trade Entry (Day N+1):
- Entry occurs strictly at Day N+1 OPEN price:
    entry_date  = df["Date"].iloc[signal_index + 1]
    entry_price = df["Open"].iloc[signal_index + 1]

Trade Exit Rules:
1. Profit Protection Floor Exit:
   - If Trade High / Peak Gain reaches >= 10.0% above entry price during trade:
   - Set a Profit Protection Floor at +2.0% (Entry Price * 1.02).
   - If Close pulls back to <= Entry Price * 1.02, exit on Next Open (+2% profit locked).
2. Supertrend Reversal Exit:
   - If 10% peak profit was not reached, hold until Supertrend turns Bearish (Close <= Supertrend).

Output Files:
- Excel File : chartink_backtest_results/etf_chartink_backtest_results.xlsx
- CSV Files   : chartink_backtest_results/etf_chartink_backtest_trades.csv
               chartink_backtest_results/etf_chartink_backtest_summary.csv

Target Sectoral ETF Universe (16 ETFs):
- AUTOBEES, CONSUMBEES, ITBEES, PHARMABEES, BANKBEES, PSUBNKBEES, MODEFENCE, INFRABEES,
  GROWWMETAL, MOREALTY, NIFTYBEES, JUNIORBEES, MID150BEES, SMALLCAP, GOLDBEES, SILVERBEES
===============================================================================
"""

import os
import sys
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
import numpy as np

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")


# =============================================================================
# SYMBOL ALIAS MAPPING & SECTORAL ETF UNIVERSE
# =============================================================================
SYMBOL_MAP = {
    # Sectoral ETFs
    "AUTOBEES": "AUTOBEES",          # Auto Sector
    "CONSUMBEES": "CONSUMBEES",      # Consumer Sector
    "ITBEES": "ITBEES",              # IT / Tech Sector
    "PHARMABEES": "PHARMABEES",      # Pharma / Healthcare Sector
    "BANKBEES": "BANKNIFTY1",        # Bank BeES stored as BANKNIFTY1 in Dhan dataset
    "BANKNIFTY1": "BANKNIFTY1",
    "PSUBNKBEES": "PSUBNKBEES",      # PSU Bank Sector
    "DEFENCEBEES": "MODEFENCE",      # Defence Sector
    "MODEFENCE": "MODEFENCE",
    "GROWWDEFNC": "GROWWDEFNC",
    "INFRABEES": "INFRABEES",        # Infrastructure Sector
    "GROWWMETAL": "GROWWMETAL",      # Metal Sector
    "METAL": "GROWWMETAL",
    "MOREALTY": "MOREALTY",          # Realty Sector
    # Broad Market & Commodity ETFs
    "NIFTYBEES": "NIFTYBEES",        # Nifty 50
    "JUNIORBEES": "JUNIORBEES",      # Nifty Next 50
    "MID150BEES": "MID150BEES",      # Midcap 150
    "SMALLCAPBEES": "SMALLCAP",      # Smallcap 250
    "SMALLCAP": "SMALLCAP",
    "MOSMALL250": "MOSMALL250",
    "GOLDBEES": "GOLDBEES",          # Gold
    "SILVERBEES": "SILVERBEES",      # Silver
}

DEFAULT_TARGET_UNIVERSE = [
    # Sectoral ETFs
    "AUTOBEES",
    "CONSUMBEES",
    "ITBEES",
    "PHARMABEES",
    "BANKBEES",
    "PSUBNKBEES",
    "MODEFENCE",
    "INFRABEES",
    "GROWWMETAL",
    "MOREALTY",
    # Broad Market & Commodities
    "NIFTYBEES",
    "JUNIORBEES",
    "MID150BEES",
    "SMALLCAP",
    "GOLDBEES",
    "SILVERBEES",
]


# =============================================================================
# DATA LOADING & INDICATORS
# =============================================================================

def load_daily_data(symbol: str, data_dir: str = "./dhan_etf_daily_data") -> pd.DataFrame:
    """
    Fetch Daily OHLCV data for a symbol from Parquet or CSV.
    Validates required columns, converts datatypes, removes duplicates,
    and sorts chronologically ASCENDING by Date.
    """
    actual_symbol = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    parquet_path = os.path.join(data_dir, f"{actual_symbol}_daily.parquet")
    csv_path = os.path.join(data_dir, f"{actual_symbol}_daily.csv")

    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
    elif os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(
            f"Data file not found for symbol '{symbol}' (mapped to '{actual_symbol}') in '{data_dir}'"
        )

    # Standardize column headers to Title case
    col_map = {c: c.capitalize() for c in df.columns}
    df = df.rename(columns=col_map)

    required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Data for '{symbol}' missing required column '{col}'")

    # Format Date, drop duplicate dates, sort ascending chronologically
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # Numeric conversion
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Clean missing values
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).reset_index(drop=True)
    return df


def calculate_supertrend(
    df: pd.DataFrame, period: int = 10, multiplier: float = 3.0
) -> pd.DataFrame:
    """
    Calculate exact Supertrend(10,3) using standard Wilder's ATR.
    """
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)

    if n < period:
        df["Supertrend"] = np.nan
        df["Supertrend_Direction"] = np.nan
        return df

    # 1. True Range
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    # 2. ATR(10) Wilder's Smoothing
    atr = np.zeros(n)
    atr[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    # 3. Basic Bands
    hl2 = (high + low) / 2.0
    basic_ub = hl2 + (multiplier * atr)
    basic_lb = hl2 - (multiplier * atr)

    # 4 & 5. Final Bands & Supertrend Iteration
    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    supertrend = np.zeros(n)
    direction = np.zeros(n)  # +1 = Bullish, -1 = Bearish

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

        # Final Upper Band Propagation
        if basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i - 1]

        # Final Lower Band Propagation
        if basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i - 1]

        # Trend & Supertrend Assignment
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


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all required indicators on Daily OHLCV DataFrame:
    - Supertrend(10, 3)
    - 50-period SMA of Daily Close
    - 16-period SMA of Daily Volume
    """
    df = df.copy()
    df = calculate_supertrend(df, period=10, multiplier=3.0)
    df["Close_SMA50"] = df["Close"].rolling(window=50).mean()
    df["Volume_SMA16"] = df["Volume"].rolling(window=16).mean()
    return df


# =============================================================================
# BACKTESTING ENGINE WITH TRAILING PROFIT LOCK (+10% TRIGGER -> +2% FLOOR)
# =============================================================================

def backtest_single_symbol(
    symbol: str,
    data_dir: str = "./dhan_etf_daily_data",
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
    profit_trigger_pct: float = 10.0,
    profit_floor_pct: float = 2.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Simulates trades for a single ETF symbol using exact 3 Chartink conditions,
    Day N+1 OPEN entry execution, and Profit Lock Exit rules:
    - If Trade High reaches >= profit_trigger_pct (e.g. 10%), set a floor at +profit_floor_pct (e.g. 2%).
    - If price pulls back to or below floor, exit on Next Open.
    - Otherwise, hold until Supertrend turns Bearish.
    """
    actual_symbol = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    df_raw = load_daily_data(symbol, data_dir=data_dir)
    df = calculate_indicators(df_raw)
    n = len(df)

    trades = []
    in_position = False
    current_trade = None

    for i in range(50, n):
        row = df.iloc[i]

        # ---------------------------------------------------------------------
        # 1. POSITION MANAGEMENT & EXIT LOGIC
        # ---------------------------------------------------------------------
        if in_position:
            entry_idx = current_trade["entry_index"]
            entry_price = current_trade["entry_price"]
            
            if i >= entry_idx:
                curr_close = row["Close"]
                curr_st = row["Supertrend"]
                curr_st_dir = row["Supertrend_Direction"]

                # Track peak CLOSE reached so far since entry (Strictly Close-to-Close High)
                bars_held_so_far = df.iloc[entry_idx : i + 1]
                max_close_so_far = bars_held_so_far["Close"].max()
                peak_close_gain_so_far_pct = ((max_close_so_far - entry_price) / entry_price) * 100.0

                hit_sl = False
                hit_tp = False
                hit_profit_lock = False

                sl_price = entry_price * (1 - stop_loss_pct / 100.0) if stop_loss_pct else None
                tp_price = entry_price * (1 + take_profit_pct / 100.0) if take_profit_pct else None

                if sl_price and row["Low"] <= sl_price:
                    hit_sl = True
                if tp_price and row["High"] >= tp_price:
                    hit_tp = True

                # Profit Protection Floor Condition (10%+ Close-to-Close Peak -> Lock +2% Floor)
                if profit_trigger_pct is not None and peak_close_gain_so_far_pct >= profit_trigger_pct:
                    floor_price = entry_price * (1.0 + profit_floor_pct / 100.0)
                    if curr_close <= floor_price:
                        hit_profit_lock = True

                # Supertrend Reversal Exit (Close <= Supertrend)
                st_reversal = (curr_close <= curr_st) or (curr_st_dir == -1)

                if hit_sl or hit_tp or hit_profit_lock or st_reversal:
                    if i + 1 < n:
                        exit_row = df.iloc[i + 1]
                        exit_idx = i + 1
                        exit_date = exit_row["Date"].strftime("%Y-%m-%d")
                        
                        if hit_sl and not hit_tp and not hit_profit_lock:
                            exit_price = min(sl_price, exit_row["Open"])
                            exit_reason = "STOP LOSS"
                        elif hit_tp and not hit_sl and not hit_profit_lock:
                            exit_price = max(tp_price, exit_row["Open"])
                            exit_reason = "TAKE PROFIT"
                        elif hit_profit_lock:
                            exit_price = float(exit_row["Open"])  # Exit at Next Open
                            exit_reason = f"PROFIT LOCK EXIT (+{profit_floor_pct:.0f}% FLOOR)"
                        else:
                            exit_price = float(exit_row["Open"])  # Exit at Next Open
                            exit_reason = "SUPERTREND REVERSAL"

                        # Slice holding period bars (from entry bar to signal exit bar i)
                        holding_slice = df.iloc[entry_idx : i + 1]

                        max_high_idx = holding_slice["High"].idxmax()
                        min_low_idx = holding_slice["Low"].idxmin()

                        max_high_price = float(df.loc[max_high_idx, "High"])
                        max_high_date = df.loc[max_high_idx, "Date"].strftime("%Y-%m-%d")

                        min_low_price = float(df.loc[min_low_idx, "Low"])
                        min_low_date = df.loc[min_low_idx, "Date"].strftime("%Y-%m-%d")

                        max_close_idx = holding_slice["Close"].idxmax()
                        min_close_idx = holding_slice["Close"].idxmin()
                        max_close_price = float(df.loc[max_close_idx, "Close"])
                        min_close_price = float(df.loc[min_close_idx, "Close"])

                        # Excursion Calculations
                        mfe_pct = round(((max_high_price - entry_price) / entry_price) * 100.0, 2)
                        mae_pct = round(((min_low_price - entry_price) / entry_price) * 100.0, 2)
                        max_close_gain_pct = round(((max_close_price - entry_price) / entry_price) * 100.0, 2)
                        max_close_dd_pct = round(((min_close_price - entry_price) / entry_price) * 100.0, 2)

                        pnl_pct = round(((exit_price - entry_price) / entry_price) * 100.0, 2)
                        holding_days = (exit_row["Date"] - pd.to_datetime(current_trade["entry_date"])).days

                        current_trade.update({
                            "exit_index": exit_idx,
                            "exit_date": exit_date,
                            "exit_price": round(exit_price, 2),
                            "exit_reason": exit_reason,
                            "pnl_pct": pnl_pct,
                            "holding_days": holding_days,
                            "trade_high_date": max_high_date,
                            "trade_high_price": round(max_high_price, 2),
                            "trade_max_profit_pct": mfe_pct,
                            "trade_low_date": min_low_date,
                            "trade_low_price": round(min_low_price, 2),
                            "trade_max_drawdown_pct": mae_pct,
                            "close_max_high_price": round(max_close_price, 2),
                            "close_max_gain_pct": max_close_gain_pct,
                            "close_min_low_price": round(min_close_price, 2),
                            "close_max_drawdown_pct": max_close_dd_pct,
                            "is_win": bool(pnl_pct > 0),
                            "trade_status": "CLOSED"
                        })
                        trades.append(current_trade)
                        in_position = False
                        current_trade = None

        # ---------------------------------------------------------------------
        # 2. SIGNAL EVALUATION LOGIC (IF NOT IN POSITION)
        # ---------------------------------------------------------------------
        if not in_position:
            c_close = row["Close"]
            c_st = row["Supertrend"]
            c_sma50 = row["Close_SMA50"]
            c_vol = row["Volume"]
            c_vol_sma16 = row["Volume_SMA16"]

            if any(np.isnan([c_close, c_st, c_sma50, c_vol, c_vol_sma16])):
                continue

            # Chartink 3 Conditions (Supertrend Already Green)
            cond1 = bool(c_close > c_st)
            cond2 = bool(c_close > c_sma50)
            cond3 = bool(c_vol > c_vol_sma16)

            if cond1 and cond2 and cond3:
                signal_date = row["Date"].strftime("%Y-%m-%d")

                # Entry execution on next bar i+1 OPEN
                if i + 1 < n:
                    entry_row = df.iloc[i + 1]
                    entry_date = entry_row["Date"].strftime("%Y-%m-%d")
                    entry_price = float(entry_row["Open"])  # <--- DAY N+1 OPEN

                    assert entry_date > signal_date, "Chronology violation in backtest!"
                    assert entry_price == float(df.iloc[i + 1]["Open"]), "Price offset mismatch!"

                    current_trade = {
                        "symbol": symbol,
                        "actual_symbol": actual_symbol,
                        "signal_index": i,
                        "signal_date": signal_date,
                        "signal_close": round(float(c_close), 2),
                        "signal_supertrend": round(float(c_st), 2),
                        "sma50": round(float(c_sma50), 2),
                        "volume": round(float(c_vol), 0),
                        "volume_sma16": round(float(c_vol_sma16), 0),
                        "entry_index": i + 1,
                        "entry_date": entry_date,
                        "entry_price": round(entry_price, 2),
                        "entry_source": "NEXT CANDLE OPEN",
                        "trade_status": "ACTIVE"
                    }
                    in_position = True

    trades_df = pd.DataFrame(trades)

    # Performance Metrics Summary
    if not trades_df.empty and "pnl_pct" in trades_df.columns:
        closed_trades = trades_df[trades_df["trade_status"] == "CLOSED"]
        total_closed = len(closed_trades)
        wins = closed_trades[closed_trades["pnl_pct"] > 0]
        losses = closed_trades[closed_trades["pnl_pct"] <= 0]
        
        win_rate = (len(wins) / total_closed * 100.0) if total_closed > 0 else 0.0
        total_pnl = closed_trades["pnl_pct"].sum() if total_closed > 0 else 0.0
        avg_pnl = closed_trades["pnl_pct"].mean() if total_closed > 0 else 0.0
        
        gross_profit = wins["pnl_pct"].sum() if not wins.empty else 0.0
        gross_loss = abs(losses["pnl_pct"].sum()) if not losses.empty else 0.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)
        
        avg_days = closed_trades["holding_days"].mean() if total_closed > 0 else 0.0
        avg_max_profit = closed_trades["trade_max_profit_pct"].mean() if total_closed > 0 else 0.0
        avg_max_drawdown = closed_trades["trade_max_drawdown_pct"].mean() if total_closed > 0 else 0.0
        avg_close_gain = closed_trades["close_max_gain_pct"].mean() if total_closed > 0 else 0.0
        avg_close_dd = closed_trades["close_max_drawdown_pct"].mean() if total_closed > 0 else 0.0

        metrics = {
            "symbol": symbol,
            "actual_symbol": actual_symbol,
            "total_trades": len(trades_df),
            "closed_trades": total_closed,
            "win_rate_pct": round(win_rate, 2),
            "cum_return_pct": round(total_pnl, 2),
            "avg_trade_return_pct": round(avg_pnl, 2),
            "avg_max_profit_pct(MFE)": round(avg_max_profit, 2),
            "avg_max_drawdown_pct(MAE)": round(avg_max_drawdown, 2),
            "avg_close_max_gain_pct": round(avg_close_gain, 2),
            "avg_close_max_dd_pct": round(avg_close_dd, 2),
            "profit_factor": round(profit_factor, 2),
            "avg_holding_days": round(avg_days, 1),
            "start_date": df["Date"].min().strftime("%Y-%m-%d"),
            "end_date": df["Date"].max().strftime("%Y-%m-%d")
        }
    else:
        metrics = {
            "symbol": symbol,
            "actual_symbol": actual_symbol,
            "total_trades": 0,
            "closed_trades": 0,
            "win_rate_pct": 0.0,
            "cum_return_pct": 0.0,
            "avg_trade_return_pct": 0.0,
            "avg_max_profit_pct(MFE)": 0.0,
            "avg_max_drawdown_pct(MAE)": 0.0,
            "avg_close_max_gain_pct": 0.0,
            "avg_close_max_dd_pct": 0.0,
            "profit_factor": 0.0,
            "avg_holding_days": 0.0,
            "start_date": df["Date"].min().strftime("%Y-%m-%d") if not df.empty else "N/A",
            "end_date": df["Date"].max().strftime("%Y-%m-%d") if not df.empty else "N/A"
        }

    return trades_df, metrics


# =============================================================================
# UNIVERSE BACKTEST & EXCEL/CSV EXPORT
# =============================================================================

def run_full_universe_backtest(
    symbols: List[str] = None,
    data_dir: str = "./dhan_etf_daily_data",
    output_dir: str = "./chartink_backtest_results",
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
    profit_trigger_pct: float = 10.0,
    profit_floor_pct: float = 2.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Runs complete backtest across all symbols, calculates excursion statistics,
    and saves detailed trade logs + performance summary Excel (.xlsx) and CSV files.
    """
    if symbols is None:
        symbols = DEFAULT_TARGET_UNIVERSE

    all_trades_list = []
    all_metrics_list = []

    print("\n" + "#" * 80)
    print(f"EXECUTING CHARTINK ETF BACKTESTER (PROFIT LOCK: +{profit_trigger_pct:.0f}% TRIGGER -> +{profit_floor_pct:.0f}% FLOOR)")
    print(f"Target Universe ({len(symbols)} ETFs): {', '.join(symbols)}")
    print(f"Data Directory  : '{data_dir}'")
    print("#" * 80)

    for sym in symbols:
        trades_df, metrics = backtest_single_symbol(
            sym,
            data_dir=data_dir,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            profit_trigger_pct=profit_trigger_pct,
            profit_floor_pct=profit_floor_pct,
        )
        all_metrics_list.append(metrics)
        if not trades_df.empty:
            all_trades_list.append(trades_df)

        print(
            f"  [+] {sym:12s} | Trades: {metrics['total_trades']:2d} | Win Rate: {metrics['win_rate_pct']:5.1f}% | "
            f"Cum Return: {metrics['cum_return_pct']:+6.2f}% | Max Profit (MFE): {metrics['avg_max_profit_pct(MFE)']:+5.1f}% | "
            f"Max DD (MAE): {metrics['avg_max_drawdown_pct(MAE)']:+5.1f}%"
        )

    # Combine results
    combined_trades_df = pd.concat(all_trades_list, ignore_index=True) if all_trades_list else pd.DataFrame()
    summary_df = pd.DataFrame(all_metrics_list)

    # Output directory
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    excel_file = out_path / "etf_chartink_backtest_results.xlsx"
    trades_file = out_path / "etf_chartink_backtest_trades.csv"
    summary_file = out_path / "etf_chartink_backtest_summary.csv"

    # Export Excel
    try:
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Performance Summary", index=False)
            if not combined_trades_df.empty:
                combined_trades_df.to_excel(writer, sheet_name="Detailed Trade Log", index=False)
        print(f"\n[+] EXCEL FILE SAVED SUCCESSFULLY : {excel_file.resolve()}")
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_alt = out_path / f"etf_chartink_backtest_results_{ts}.xlsx"
        try:
            with pd.ExcelWriter(excel_alt, engine="openpyxl") as writer:
                summary_df.to_excel(writer, sheet_name="Performance Summary", index=False)
                if not combined_trades_df.empty:
                    combined_trades_df.to_excel(writer, sheet_name="Detailed Trade Log", index=False)
            print(f"\n[+] EXCEL FILE SAVED TO ALT TIMESTAMP PATH : {excel_alt.resolve()}")
        except Exception as e:
            print(f"\n[!] Could not write Excel file (file locked): {e}")

    # Export CSVs
    try:
        if not combined_trades_df.empty:
            combined_trades_df.to_csv(trades_file, index=False)
            print(f"[+] CSV Trade Log saved to        : {trades_file.resolve()}")
        summary_df.to_csv(summary_file, index=False)
        print(f"[+] CSV Summary saved to          : {summary_file.resolve()}")
    except PermissionError:
        print("[!] Note: CSV files locked by external application (e.g. Excel). Excel file updated above.")

    # Display Summary Table
    print("\n" + "=" * 90)
    print(f"BACKTEST PERFORMANCE SUMMARY BY ETF (PROFIT LOCK: +{profit_trigger_pct:.0f}% TRIGGER -> +{profit_floor_pct:.0f}% FLOOR)")
    print("=" * 90)
    print(
        summary_df[
            [
                "symbol",
                "total_trades",
                "closed_trades",
                "win_rate_pct",
                "cum_return_pct",
                "avg_trade_return_pct",
                "avg_max_profit_pct(MFE)",
                "avg_max_drawdown_pct(MAE)",
                "profit_factor",
                "avg_holding_days",
            ]
        ].to_string(index=False)
    )

    if not summary_df.empty:
        tot_trades = summary_df["total_trades"].sum()
        portfolio_cum_return = summary_df["cum_return_pct"].mean()
        portfolio_win_rate = summary_df["win_rate_pct"].mean()
        portfolio_mfe = summary_df["avg_max_profit_pct(MFE)"].mean()
        portfolio_mae = summary_df["avg_max_drawdown_pct(MAE)"].mean()

        print("-" * 90)
        print(f"PORTFOLIO OVERALL UNIVERSE AVERAGE:")
        print(f"Total Trades Evaluated    : {tot_trades}")
        print(f"Average ETF Return        : {portfolio_cum_return:+.2f}%")
        print(f"Average ETF Win Rate      : {portfolio_win_rate:.2f}%")
        print(f"Average Max Profit (MFE)  : {portfolio_mfe:+.2f}%")
        print(f"Average Max Drawdown (MAE): {portfolio_mae:+.2f}%")
        print("=" * 90)

    return combined_trades_df, summary_df


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Chartink ETF Backtester with Trailing Profit Lock")
    parser.add_argument("--data-dir", type=str, default="./dhan_etf_daily_data", help="Directory containing daily ETF parquet/csv files")
    parser.add_argument("--output-dir", type=str, default="./chartink_backtest_results", help="Directory to save Excel & CSV outputs")
    parser.add_argument("--sl", type=float, default=None, help="Optional Stop Loss percentage (e.g. 5.0)")
    parser.add_argument("--tp", type=float, default=None, help="Optional Take Profit percentage (e.g. 10.0)")
    parser.add_argument("--profit-trigger", type=float, default=10.0, help="Peak profit %% trigger to activate profit lock (Default: 10.0)")
    parser.add_argument("--profit-floor", type=float, default=2.0, help="Minimum profit floor %% to lock in (Default: 2.0)")
    args = parser.parse_args()

    run_full_universe_backtest(
        symbols=DEFAULT_TARGET_UNIVERSE,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        stop_loss_pct=args.sl,
        take_profit_pct=args.tp,
        profit_trigger_pct=args.profit_trigger,
        profit_floor_pct=args.profit_floor,
    )
