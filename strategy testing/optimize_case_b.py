"""
Optimization Script for Case B: Breakout-Only Strategy (XAU/USD 2024-2026)
==========================================================================
This script benchmarks Case B (Breakout-Only, No Sweep) across 1m-10m timeframes,
and evaluates systematic optimization filters to increase accuracy, win rate, 
expectancy, and Net Profit Factor (Net PF) under full transaction costs 
($5 spread + $7 commission + $4 slippage = $16/lot).
"""

import os
import sys
import time
import numpy as np
import pandas as pd

# Add base path
BASE_DIR = r'E:\strategy testing'
sys.path.append(BASE_DIR)

from xauusd_six_concept_engine import (
    load_timeframe, FeatureEngine,
    TIMEFRAMES, WARMUP_CANDLES, BACKTEST_START_DATE, BACKTEST_END_DATE,
    COST_PER_TRADE_USD, LOT_SIZE_OZ, EPS
)

def compute_trade_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Compute forward returns for LONG and SHORT trades directly."""
    df = df.copy()
    df['entry_price'] = df['open'].shift(-1)
    
    for h in [1, 2, 3, 5, 10]:
        df[f'future_close_{h}'] = df['close'].shift(-h)
        df[f'long_return_{h}'] = (df[f'future_close_{h}'] - df['entry_price']) / df['entry_price']
        df[f'short_return_{h}'] = (df['entry_price'] - df[f'future_close_{h}']) / df['entry_price']
        
        # Net returns after $16/lot transaction costs
        gross_pnl_l = df[f'long_return_{h}'] * df['entry_price'] * LOT_SIZE_OZ
        df[f'long_net_return_{h}'] = (gross_pnl_l - COST_PER_TRADE_USD) / (df['entry_price'] * LOT_SIZE_OZ + EPS)
        
        gross_pnl_s = df[f'short_return_{h}'] * df['entry_price'] * LOT_SIZE_OZ
        df[f'short_net_return_{h}'] = (gross_pnl_s - COST_PER_TRADE_USD) / (df['entry_price'] * LOT_SIZE_OZ + EPS)
        
    return df

def get_filter_mask(df: pd.DataFrame, opt_id: int, dir_type: str) -> pd.Series:
    is_long = (dir_type == 'LONG')
    
    bo_score = df['bullish_breakout_score'] if is_long else df['bearish_breakout_score']
    sw_score = df['bullish_sweep_score'] if is_long else df['bearish_sweep_score']
    mom_score = df['bullish_momentum_score'] if is_long else df['bearish_momentum_score']

    base_b = (bo_score > 0) & (sw_score == 0)

    if opt_id == 0: # Baseline Case B
        return base_b
    elif opt_id == 1: # BUY Only
        return base_b if is_long else pd.Series(False, index=df.index)
    elif opt_id == 2: # Good Hours (London/NY 12:00 - 21:00 UTC)
        return base_b & df['hour'].between(12, 21)
    elif opt_id == 3: # Vol Expansion
        return base_b & (df['atr_5'] > df['atr_20'])
    elif opt_id == 4: # Candle Efficiency
        return base_b & (df['body_ratio'] >= 0.50)
    elif opt_id == 5: # Score Confluence >= 40
        return (bo_score >= 40) & (mom_score >= 40) & (sw_score == 0)
    elif opt_id == 6: # High Score Confluence >= 60
        return (bo_score >= 60) & (mom_score >= 50) & (sw_score == 0)
    elif opt_id == 7: # Combined Optimal
        if not is_long:
            return pd.Series(False, index=df.index)
        return (bo_score >= 40) & (mom_score >= 40) & (sw_score == 0) & df['hour'].between(12, 21) & (df['atr_5'] > df['atr_20'])
    elif opt_id == 8: # Ultra Optimal
        if not is_long:
            return pd.Series(False, index=df.index)
        return (bo_score >= 50) & (mom_score >= 50) & (sw_score == 0) & (df['body_ratio'] >= 0.50) & df['hour'].between(12, 21) & (df['atr_5'] > df['atr_20'])
    else:
        return base_b

def run_case_b_optimizations():
    print("=" * 80)
    print("STARTING CASE B (BREAKOUT-ONLY) ACCURACY & WIN RATE OPTIMIZATION")
    print("=" * 80)

    timeframes = TIMEFRAMES # ['1m', '2m', '3m', '4m', '5m', '6m', '7m', '8m', '9m', '10m']
    engine_fe = FeatureEngine()

    all_tf_data = {}
    print("Loading and computing features for all timeframes...")
    for tf in timeframes:
        t0 = time.time()
        df = load_timeframe(tf)
        df = engine_fe.compute(df)
        df = compute_trade_outcomes(df)
        df = df.iloc[WARMUP_CANDLES:].copy()
        if BACKTEST_START_DATE is not None:
            df = df[df['datetime'] >= pd.Timestamp(BACKTEST_START_DATE)]
        if BACKTEST_END_DATE is not None:
            df = df[df['datetime'] <= pd.Timestamp(BACKTEST_END_DATE)]
        
        df['hour'] = df['datetime'].dt.hour
        all_tf_data[tf] = df
        print(f"  [{tf}] loaded {len(df):,} bars in {time.time()-t0:.1f}s")

    filter_names = [
        "0. Baseline Case B (All Breakouts, No Sweep)",
        "1. BUY-Only Breakouts",
        "2. London/NY Session Hours (12:00-21:00 UTC)",
        "3. Volatility Expansion Active (ATR5 > ATR20)",
        "4. Strong Candle Efficiency (Body Ratio >= 0.50)",
        "5. Breakout + Momentum Confluence (Score >= 40)",
        "6. High-Quality Confluence (Score >= 60)",
        "7. Combined Optimal (BUY + Good Hours + Vol Exp + Score>=40)",
        "8. Ultra-Optimal (BUY + Good Hours + Eff>=0.50 + Score>=50)"
    ]

    # Baseline Comparative Table
    baseline_rows = []
    for tf in timeframes:
        df = all_tf_data[tf]
        l_mask = get_filter_mask(df, 0, 'LONG') & df['long_return_10'].notna()
        s_mask = get_filter_mask(df, 0, 'SHORT') & df['short_return_10'].notna()
        
        long_trades = df[l_mask].copy()
        short_trades = df[s_mask].copy()
        
        total_trades = len(long_trades) + len(short_trades)
        
        long_wins = (long_trades['long_return_10'] > 0).sum() if len(long_trades) > 0 else 0
        long_wr = (long_wins / len(long_trades) * 100) if len(long_trades) > 0 else 0.0
        
        short_wins = (short_trades['short_return_10'] > 0).sum() if len(short_trades) > 0 else 0
        short_wr = (short_wins / len(short_trades) * 100) if len(short_trades) > 0 else 0.0
        
        all_net_ret = pd.concat([long_trades['long_net_return_10'], short_trades['short_net_return_10']]).dropna()
        overall_wins = long_wins + short_wins
        overall_wr = (overall_wins / total_trades * 100) if total_trades > 0 else 0.0
        
        pos_pnl = all_net_ret[all_net_ret > 0].sum()
        neg_pnl = abs(all_net_ret[all_net_ret < 0].sum())
        net_pf = (pos_pnl / neg_pnl) if neg_pnl > 0 else 0.0

        baseline_rows.append({
            'Timeframe': tf,
            'Total Trades': f"{total_trades:,}",
            'Long Trades': f"{len(long_trades):,}",
            'Long Win%': f"{long_wr:.2f}%",
            'Short Win%': f"{short_wr:.2f}%",
            'Overall Win%': f"{overall_wr:.2f}%",
            'Net PF': f"{net_pf:.2f}"
        })

    baseline_df = pd.DataFrame(baseline_rows)
    print("\n--- BASELINE CASE B PERFORMANCE TABLE ---")
    print(baseline_df.to_string(index=False))

    # Optimization Matrix Summary
    opt_summary_rows = []
    
    for opt_id, opt_name in enumerate(filter_names):
        tf_results = {}
        total_all_trades = 0
        total_all_wins = 0
        all_net_pnls = []

        for tf in timeframes:
            df = all_tf_data[tf]
            l_mask = get_filter_mask(df, opt_id, 'LONG') & df['long_return_10'].notna()
            s_mask = get_filter_mask(df, opt_id, 'SHORT') & df['short_return_10'].notna()

            l_df = df[l_mask]
            s_df = df[s_mask]

            n_trades = len(l_df) + len(s_df)
            total_all_trades += n_trades

            n_wins = (l_df['long_return_10'] > 0).sum() + (s_df['short_return_10'] > 0).sum()
            total_all_wins += n_wins

            net_ret_series = pd.concat([l_df['long_net_return_10'], s_df['short_net_return_10']]).dropna()
            all_net_pnls.append(net_ret_series)

            wr = (n_wins / n_trades * 100) if n_trades > 0 else 0.0
            tf_results[tf] = f"{n_trades:,} trades | WR: {wr:.2f}%"

        combined_net_ret = pd.concat(all_net_pnls) if all_net_pnls else pd.Series()
        comb_pos = combined_net_ret[combined_net_ret > 0].sum()
        comb_neg = abs(combined_net_ret[combined_net_ret < 0].sum())
        comb_pf = (comb_pos / comb_neg) if comb_neg > 0 else 0.0
        overall_wr = (total_all_wins / total_all_trades * 100) if total_all_trades > 0 else 0.0

        opt_summary_rows.append({
            'Optimization Strategy': opt_name,
            'Total Trades': f"{total_all_trades:,}",
            'Overall Win%': f"{overall_wr:.2f}%",
            'Net PF': f"{comb_pf:.2f}",
            '5m Win%': tf_results['5m'],
            '10m Win%': tf_results['10m']
        })

    opt_df = pd.DataFrame(opt_summary_rows)
    print("\n=" * 80)
    print("CASE B OPTIMIZATION MATRIX COMPARISON (ALL TIMEFRAMES)")
    print("=" * 80)
    print(opt_df.to_string(index=False))

    # Detailed Timeframe Performance for Filter 7 & 8
    for opt_id in [7, 8]:
        opt_title = filter_names[opt_id]
        print("\n=" * 80)
        print(f"DETAILED TIMEFRAME BREAKDOWN: {opt_title}")
        print("=" * 80)
        
        detail_rows = []
        for tf in timeframes:
            df = all_tf_data[tf]
            mask = get_filter_mask(df, opt_id, 'LONG') & df['long_return_10'].notna()
            sigs = df[mask].copy()

            n_trades = len(sigs)
            if n_trades == 0:
                continue
            
            wins_1 = (sigs['long_return_1'] > 0).sum()
            wins_3 = (sigs['long_return_3'] > 0).sum()
            wins_5 = (sigs['long_return_5'] > 0).sum()
            wins_10 = (sigs['long_return_10'] > 0).sum()

            wr_1 = wins_1 / n_trades * 100
            wr_3 = wins_3 / n_trades * 100
            wr_5 = wins_5 / n_trades * 100
            wr_10 = wins_10 / n_trades * 100

            net_ret = sigs['long_net_return_10'].dropna()
            pos_pnl = net_ret[net_ret > 0].sum()
            neg_pnl = abs(net_ret[net_ret < 0].sum())
            net_pf = (pos_pnl / neg_pnl) if neg_pnl > 0 else 0.0

            avg_gross_pnl = sigs['long_return_10'].mean() * 100
            avg_net_pnl_usd = (sigs['long_net_return_10'] * (sigs['entry_price'] * LOT_SIZE_OZ)).mean()

            detail_rows.append({
                'Timeframe': tf,
                'Trades': f"{n_trades:,}",
                '1-Bar Win%': f"{wr_1:.2f}%",
                '3-Bar Win%': f"{wr_3:.2f}%",
                '5-Bar Win%': f"{wr_5:.2f}%",
                '10-Bar Win%': f"{wr_10:.2f}%",
                'Avg Return %': f"{avg_gross_pnl:.3f}%",
                'Avg Net USD/Trade': f"${avg_net_pnl_usd:.2f}",
                'Net PF': f"{net_pf:.2f}"
            })

        detail_df = pd.DataFrame(detail_rows)
        print(detail_df.to_string(index=False))

    # Save output CSVs
    out_dir = os.path.join(BASE_DIR, 'XAUUSD_CaseB_Optimization')
    os.makedirs(out_dir, exist_ok=True)
    baseline_df.to_csv(os.path.join(out_dir, 'case_b_baseline.csv'), index=False)
    opt_df.to_csv(os.path.join(out_dir, 'case_b_optimization_matrix.csv'), index=False)

    print(f"\nSaved all Case B optimization results to: {out_dir}")

if __name__ == '__main__':
    run_case_b_optimizations()

