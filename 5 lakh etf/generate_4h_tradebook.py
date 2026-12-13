#!/usr/bin/env python3
"""
generate_4h_tradebook.py
========================================================================================
Runs the exact 4-Hour Rank 37615 Dual-ETF SuperTrend Rotational Strategy
on all historical 4H candles in database/4h.db (2021 to 2026).

Produces:
1. ETF_4H_Rank37615_Tradebook.csv
2. ETF_4H_Rank37615_Summary.json
========================================================================================
"""

import sqlite3
import json
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB_4H_PATH = ROOT / "database" / "4h.db"

# Parameters (Rank 37615 Exact)
INITIAL_CAPITAL = 200000.0  # ₹2 Lakhs
NIFTY_ST_LENGTH = 12
NIFTY_ST_MULTIPLIER = 2.2
GOLD_ST_LENGTH = 40
GOLD_ST_MULTIPLIER = 2.0

NIFTY_TAKE_PROFIT = 0.08  # 8.0%
GOLD_TAKE_PROFIT  = 0.12  # 12.0%

TSL_ACTIVATION    = 0.08  # 8.0%
TSL_TRAIL_DROP    = 0.04  # 4.0%
SLIPPAGE_TOLERANCE = 0.0010  # 0.10% friction per trade

def calc_supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int, multiplier: float):
    n = len(c)
    if n < period:
        return np.ones(n, dtype=np.int32), np.zeros(n, dtype=np.float64)
        
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i-1]), abs(l[i] - c[i-1]))
        
    atr = np.zeros(n, dtype=np.float64)
    atr[period-1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period
        
    hl2 = (h + l) / 2.0
    ub = hl2 + multiplier * atr
    lb = hl2 - multiplier * atr
    
    f_ub = np.zeros(n, dtype=np.float64)
    f_lb = np.zeros(n, dtype=np.float64)
    direction = np.ones(n, dtype=np.int32)
    st_val = np.zeros(n, dtype=np.float64)
    
    for i in range(period, n):
        if ub[i] < f_ub[i-1] or c[i-1] > f_ub[i-1]:
            f_ub[i] = ub[i]
        else:
            f_ub[i] = f_ub[i-1]
            
        if lb[i] > f_lb[i-1] or c[i-1] < f_lb[i-1]:
            f_lb[i] = lb[i]
        else:
            f_lb[i] = f_lb[i-1]
            
        if i == period:
            direction[i] = 1 if c[i] > f_ub[i] else -1
        else:
            if direction[i-1] == 1:
                direction[i] = -1 if c[i] < f_lb[i] else 1
            else:
                direction[i] = 1 if c[i] > f_ub[i] else -1
        st_val[i] = f_lb[i] if direction[i] == 1 else f_ub[i]
        
    return direction, st_val

def generate_tradebook():
    print("[*] Loading 4H historical dataset from database/4h.db...")
    conn = sqlite3.connect(str(DB_4H_PATH))
    df_n = pd.read_sql_query("SELECT datetime, open, high, low, close FROM candles WHERE symbol='NIFTYBEES' ORDER BY datetime ASC", conn)
    df_g = pd.read_sql_query("SELECT datetime, open, high, low, close FROM candles WHERE symbol='GOLDBEES' ORDER BY datetime ASC", conn)
    conn.close()

    df_merged = pd.merge(df_n, df_g, on="datetime", suffixes=("_n", "_g"))
    print(f"[+] Total aligned 4H bars: {len(df_merged)}")

    # Calculate SuperTrends
    n_dir, n_st = calc_supertrend(df_merged['high_n'].values, df_merged['low_n'].values, df_merged['close_n'].values, NIFTY_ST_LENGTH, NIFTY_ST_MULTIPLIER)
    g_dir, g_st = calc_supertrend(df_merged['high_g'].values, df_merged['low_g'].values, df_merged['close_g'].values, GOLD_ST_LENGTH, GOLD_ST_MULTIPLIER)

    df_merged['n_dir'] = n_dir
    df_merged['g_dir'] = g_dir

    capital = INITIAL_CAPITAL
    current_pos = "CASH"
    entry_price = 0.0
    entry_time = None
    entry_bar_idx = 0
    highest_price = 0.0
    tsl_activated = False
    tsl_stop = 0.0
    quantity = 0

    trades = []

    # Simulation loop across 4H bars
    for idx in range(len(df_merged)):
        row = df_merged.iloc[idx]
        dt = row['datetime']
        n_close = row['close_n']
        g_close = row['close_g']
        n_d = row['n_dir']
        g_d = row['g_dir']

        # Determine target regime
        if n_d == 1:
            target_regime = "NIFTYBEES"
        elif n_d == -1 and g_d == 1:
            target_regime = "GOLDBEES"
        else:
            target_regime = "CASH"

        # 1. Exit Check if currently holding a position
        if current_pos != "CASH":
            cur_price = n_close if current_pos == "NIFTYBEES" else g_close
            tp_pct = NIFTY_TAKE_PROFIT if current_pos == "NIFTYBEES" else GOLD_TAKE_PROFIT

            if cur_price > highest_price:
                highest_price = cur_price

            gain_from_entry = (cur_price - entry_price) / entry_price

            # TSL Activation
            if gain_from_entry >= TSL_ACTIVATION:
                tsl_activated = True
                calc_stop = highest_price * (1.0 - TSL_TRAIL_DROP)
                if calc_stop > tsl_stop:
                    tsl_stop = calc_stop

            exit_triggered = False
            exit_reason = ""

            if gain_from_entry >= tp_pct:
                exit_triggered = True
                exit_reason = f"Take Profit (+{tp_pct*100:.1f}%)"
            elif tsl_activated and cur_price <= tsl_stop:
                exit_triggered = True
                exit_reason = f"TSL Hit (Stop @ {tsl_stop:.2f})"
            elif current_pos != target_regime:
                exit_triggered = True
                exit_reason = f"Regime Reversal -> Switch to {target_regime}"

            if exit_triggered:
                # Calculate returns with friction
                fill_exit = cur_price * (1.0 - SLIPPAGE_TOLERANCE)
                gross_ret = ((fill_exit - entry_price) / entry_price)
                net_pnl = (fill_exit - entry_price) * quantity
                prev_capital = capital
                capital += net_pnl
                bars_held = idx - entry_bar_idx

                trades.append({
                    "Trade_No": len(trades) + 1,
                    "Symbol": current_pos,
                    "Entry_Time": entry_time,
                    "Entry_Price": round(entry_price, 2),
                    "Exit_Time": dt,
                    "Exit_Price": round(fill_exit, 2),
                    "Quantity": quantity,
                    "Bars_Held_4H": bars_held,
                    "Hold_Duration_Days": round(bars_held * (4 / 6.25), 1),
                    "Gross_PnL_Pct": round(gross_ret * 100, 2),
                    "Net_PnL_Rs": round(net_pnl, 2),
                    "Capital_After_Trade": round(capital, 2),
                    "Exit_Reason": exit_reason
                })

                # Reset to Cash
                current_pos = "CASH"
                entry_price = 0.0
                entry_time = None
                quantity = 0
                highest_price = 0.0
                tsl_activated = False
                tsl_stop = 0.0

        # 2. Entry Check (allows immediate rotation if target_regime != CASH)
        if current_pos == "CASH" and target_regime != "CASH":
            entry_asset = target_regime
            cur_price = n_close if entry_asset == "NIFTYBEES" else g_close
            fill_entry = cur_price * (1.0 + SLIPPAGE_TOLERANCE)
            quantity = int(capital / fill_entry)
            if quantity > 0:
                current_pos = entry_asset
                entry_price = fill_entry
                entry_time = dt
                entry_bar_idx = idx
                highest_price = fill_entry
                tsl_activated = False
                tsl_stop = 0.0

    # Save to CSV
    trade_df = pd.DataFrame(trades)
    csv_path = ROOT / "ETF_4H_Rank37615_Tradebook.csv"
    trade_df.to_csv(csv_path, index=False)

    total_trades = len(trade_df)
    winning_trades = len(trade_df[trade_df['Net_PnL_Rs'] > 0])
    losing_trades = len(trade_df[trade_df['Net_PnL_Rs'] <= 0])
    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
    total_pnl = capital - INITIAL_CAPITAL
    total_return_pct = (total_pnl / INITIAL_CAPITAL) * 100

    summary = {
        "Initial_Capital_Rs": INITIAL_CAPITAL,
        "Final_Capital_Rs": round(capital, 2),
        "Total_Net_PnL_Rs": round(total_pnl, 2),
        "Total_Return_Pct": round(total_return_pct, 2),
        "Total_Trades": total_trades,
        "Winning_Trades": winning_trades,
        "Losing_Trades": losing_trades,
        "Win_Rate_Pct": round(win_rate, 2),
        "Tradebook_File": str(csv_path)
    }

    summary_path = ROOT / "ETF_4H_Rank37615_Summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 70)
    print("        4-HOUR ETF RANK 37615 TRADEBOOK GENERATED SUCCESSFULLY        ")
    print("=" * 70)
    print(f"Total Trades       : {total_trades}")
    print(f"Win Rate           : {win_rate:.1f}% ({winning_trades} Wins / {losing_trades} Losses)")
    print(f"Initial Capital    : INR {INITIAL_CAPITAL:,.2f}")
    print(f"Final Capital      : INR {capital:,.2f}")
    print(f"Total Net PnL      : INR {total_pnl:,.2f} ({total_return_pct:.2f}%)")
    print(f"Tradebook CSV File : {csv_path}")
    print("=" * 70)
    return str(csv_path)

if __name__ == "__main__":
    generate_tradebook()
