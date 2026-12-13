"""
Prop Firm Challenge Simulation for Case B (Breakout-Only) Across 1m-10m Timeframes
=================================================================================
Simulates the exact 2-Phase Prop Challenge on 2024-2026 XAU/USD data across all timeframes (1m-10m).

Prop Firm Rules (from user screenshot):
- Account Size: $5,000 (Scaling applies equally to $10k, $25k, $50k, $100k)
- Phase 1: Profit Target = +8% ($400) | Max Total Loss = 10% ($500) | Daily DD = 5% ($250) | Min Trading Days = 3
- Phase 2: Profit Target = +5% ($250) | Max Total Loss = 10% ($500) | Daily DD = 5% ($250) | Min Trading Days = 3
- Transaction Costs: $5 spread + $7 commission + $4 slippage = $16/lot
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

BASE_DIR = r'E:\strategy testing'
sys.path.append(BASE_DIR)

from xauusd_six_concept_engine import (
    load_timeframe, FeatureEngine,
    TIMEFRAMES, WARMUP_CANDLES, BACKTEST_START_DATE, BACKTEST_END_DATE,
    COST_PER_TRADE_USD, LOT_SIZE_OZ, EPS
)

# Prop Challenge Rules
START_BALANCE = 5000.0
P1_TARGET = 0.08 * START_BALANCE   # +$400 (+8%)
P2_TARGET = 0.05 * START_BALANCE   # +$250 (+5%)
MAX_TOTAL_LOSS = 0.10 * START_BALANCE  # -$500 (-10%)
MAX_DAILY_LOSS = 0.05 * START_BALANCE  # -$250 (-5%)
MIN_TRADING_DAYS = 3

def compute_trade_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['entry_price'] = df['open'].shift(-1)
    
    # 10-bar forward price exit
    df['exit_price'] = df['close'].shift(-10)
    df['trade_return'] = (df['exit_price'] - df['entry_price']) / df['entry_price']
    df['gross_pnl_per_oz'] = df['exit_price'] - df['entry_price']
    return df

def run_single_prop_attempt(trades_df: pd.DataFrame, 
                           lot_size: float, 
                           target_usd: float, 
                           start_idx: int) -> Dict:
    """
    Simulates a single challenge attempt starting from start_idx in trade sequence.
    """
    balance = START_BALANCE
    day_start_balance = START_BALANCE
    current_day = None
    trading_days = set()
    
    peak_balance = START_BALANCE
    max_total_dd = 0.0
    max_daily_dd = 0.0
    
    n_trades = 0
    trade_sub_list = trades_df.iloc[start_idx:].reset_index(drop=True)
    
    status = 'EXPIRED' # default if data ends
    
    for idx, row in trade_sub_list.iterrows():
        n_trades += 1
        t_date = row['datetime'].date()
        
        # New trading day reset
        if t_date != current_day:
            current_day = t_date
            day_start_balance = balance
        
        trading_days.add(t_date)
        
        # Trade PnL (lot_size in standard 100oz lots)
        oz = lot_size * 100.0
        gross_pnl = row['gross_pnl_per_oz'] * oz
        comm_slip = COST_PER_TRADE_USD * lot_size
        net_pnl = gross_pnl - comm_slip
        
        balance += net_pnl
        peak_balance = max(peak_balance, balance)
        
        # Drawdowns
        total_dd = START_BALANCE - balance
        daily_dd = day_start_balance - balance
        
        max_total_dd = max(max_total_dd, total_dd)
        max_daily_dd = max(max_daily_dd, daily_dd)
        
        # Check Fail Rules
        if daily_dd >= MAX_DAILY_LOSS:
            status = 'FAIL_DAILY_DD'
            break
        if total_dd >= MAX_TOTAL_LOSS:
            status = 'FAIL_MAX_LOSS'
            break
        
        # Check Pass Rules
        if (balance - START_BALANCE) >= target_usd and len(trading_days) >= MIN_TRADING_DAYS:
            status = 'PASS'
            break
            
    return {
        'status': status,
        'trades_taken': n_trades,
        'days_taken': len(trading_days),
        'final_balance': balance,
        'max_total_dd_pct': (max_total_dd / START_BALANCE) * 100,
        'max_daily_dd_pct': (max_daily_dd / START_BALANCE) * 100,
        'end_idx': start_idx + n_trades
    }

def run_full_prop_simulation():
    print("=" * 85)
    print("RUNNING PROP CHALLENGE SIMULATION FOR CASE B ACROSS ALL TIMEFRAMES (1m-10m)")
    print("=" * 85)

    timeframes = TIMEFRAMES
    engine_fe = FeatureEngine()

    lot_grid = [0.05, 0.10, 0.15, 0.20, 0.25] # fixed lots on $5k account
    master_summary = []

    for tf in timeframes:
        print(f"\nProcessing {tf} timeframe...")
        df = load_timeframe(tf)
        df = engine_fe.compute(df)
        df = compute_trade_outcomes(df)
        df = df.iloc[WARMUP_CANDLES:].copy()
        
        if BACKTEST_START_DATE is not None:
            df = df[df['datetime'] >= pd.Timestamp(BACKTEST_START_DATE)]
        if BACKTEST_END_DATE is not None:
            df = df[df['datetime'] <= pd.Timestamp(BACKTEST_END_DATE)]

        df['hour'] = df['datetime'].dt.hour
        
        # Combined Optimal Case B Filter
        mask = (df['bullish_breakout_score'] >= 40) & \
               (df['bullish_momentum_score'] >= 40) & \
               (df['bullish_sweep_score'] == 0) & \
               (df['hour'].between(12, 21)) & \
               (df['atr_5'] > df['atr_20']) & \
               df['exit_price'].notna()

        trades_df = df[mask].copy().reset_index(drop=True)
        n_available = len(trades_df)
        
        if n_available < 50:
            print(f"  [{tf}] Insufficient trades ({n_available}), skipping.")
            continue
            
        print(f"  [{tf}] {n_available:,} total qualified signals available.")

        # Monte Carlo Rolling Window Challenge Attempts
        # We step through the dataset in sliding windows of starting trade index
        step_size = max(1, n_available // 100) # 100 simulated challenge attempts
        
        for lot in lot_grid:
            p1_passes = 0
            p2_passes = 0
            total_attempts = 0
            
            p1_trades_list = []
            p1_days_list = []
            max_daily_dds = []
            max_total_dds = []
            
            for start_idx in range(0, n_available - 30, step_size):
                total_attempts += 1
                
                # Phase 1 Attempt (8% target)
                res_p1 = run_single_prop_attempt(trades_df, lot, P1_TARGET, start_idx)
                max_daily_dds.append(res_p1['max_daily_dd_pct'])
                max_total_dds.append(res_p1['max_total_dd_pct'])
                
                if res_p1['status'] == 'PASS':
                    p1_passes += 1
                    p1_trades_list.append(res_p1['trades_taken'])
                    p1_days_list.append(res_p1['days_taken'])
                    
                    # Phase 2 Attempt (5% target) starting after Phase 1 ends
                    p2_start_idx = res_p1['end_idx']
                    if p2_start_idx < n_available:
                        res_p2 = run_single_prop_attempt(trades_df, lot, P2_TARGET, p2_start_idx)
                        if res_p2['status'] == 'PASS':
                            p2_passes += 1

            p1_pass_rate = (p1_passes / total_attempts * 100) if total_attempts > 0 else 0.0
            p2_pass_rate = (p2_passes / p1_passes * 100) if p1_passes > 0 else 0.0
            overall_challenge_pass_rate = (p2_passes / total_attempts * 100) if total_attempts > 0 else 0.0
            
            avg_p1_trades = np.mean(p1_trades_list) if p1_trades_list else 0.0
            avg_p1_days = np.mean(p1_days_list) if p1_days_list else 0.0

            master_summary.append({
                'Timeframe': tf,
                'Lot Size ($5K)': lot,
                'Risk Per Trade Est %': f"{(lot * 100 * 2.0 / START_BALANCE * 100):.1f}%", # ~2.0 ATR risk
                'Attempts Tested': total_attempts,
                'Phase 1 Pass Rate': f"{p1_pass_rate:.1f}%",
                'Phase 2 Pass Rate': f"{p2_pass_rate:.1f}%",
                'Overall Challenge Pass %': f"{overall_challenge_pass_rate:.1f}%",
                'Avg P1 Trades': f"{avg_p1_trades:.1f}",
                'Avg P1 Days': f"{avg_p1_days:.1f}",
                'Avg Max Daily DD %': f"{np.mean(max_daily_dds):.2f}%",
                'Avg Max Total DD %': f"{np.mean(max_total_dds):.2f}%"
            })

    res_df = pd.DataFrame(master_summary)
    print("\n=" * 85)
    print("PROP CHALLENGE SIMULATION MASTER RESULTS (ALL TIMEFRAMES & LOT SIZES)")
    print("=" * 85)
    print(res_df.to_string(index=False))

    out_dir = os.path.join(BASE_DIR, 'XAUUSD_CaseB_Optimization')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'prop_challenge_simulation_results.csv')
    res_df.to_csv(out_path, index=False)
    print(f"\nSaved Prop Challenge results to: {out_path}")

if __name__ == '__main__':
    run_full_prop_simulation()
