"""
SL/TP Exit Optimization for Case B (Breakout-Only)
=================================================
Tests dynamic ATR Stop-Loss (SL) and Take-Profit (TP) levels
(e.g., SL = 1.0*ATR, TP = 1.5*ATR / 2.0*ATR / 2.5*ATR) to further optimize 
win rate, win/loss ratio, and Net PF for Case B breakout continuation trades.
"""

import os
import sys
import time
import numpy as np
import pandas as pd

BASE_DIR = r'E:\strategy testing'
sys.path.append(BASE_DIR)

from xauusd_six_concept_engine import (
    load_timeframe, FeatureEngine,
    TIMEFRAMES, WARMUP_CANDLES, BACKTEST_START_DATE, BACKTEST_END_DATE,
    COST_PER_TRADE_USD, LOT_SIZE_OZ, EPS
)

def run_sltp_grid_search():
    print("=" * 80)
    print("RUNNING DYNAMIC ATR SL/TP OPTIMIZATION FOR CASE B BREAKOUTS")
    print("=" * 80)

    timeframes = ['1m', '2m', '3m', '5m', '8m', '10m']
    engine_fe = FeatureEngine()

    # SL / TP Ratios (in multiples of ATR_14)
    sltp_ratios = [
        (1.0, 1.0, "SL 1.0x ATR | TP 1.0x ATR (1:1 R:R)"),
        (1.0, 1.5, "SL 1.0x ATR | TP 1.5x ATR (1:1.5 R:R)"),
        (1.0, 2.0, "SL 1.0x ATR | TP 2.0x ATR (1:2 R:R)"),
        (1.2, 1.8, "SL 1.2x ATR | TP 1.8x ATR (1:1.5 R:R)"),
        (1.5, 2.5, "SL 1.5x ATR | TP 2.5x ATR (1:1.67 R:R)"),
    ]

    all_results = []

    for tf in timeframes:
        print(f"\nProcessing timeframe {tf} for SL/TP optimization...")
        df = load_timeframe(tf)
        df = engine_fe.compute(df)
        df = df.iloc[WARMUP_CANDLES:].copy()
        if BACKTEST_START_DATE is not None:
            df = df[df['datetime'] >= pd.Timestamp(BACKTEST_START_DATE)]
        if BACKTEST_END_DATE is not None:
            df = df[df['datetime'] <= pd.Timestamp(BACKTEST_END_DATE)]

        df['hour'] = df['datetime'].dt.hour
        
        # Case B Filter: BUY + Good Hours + Vol Expansion + Score >= 40
        mask = (df['bullish_breakout_score'] >= 40) & \
               (df['bullish_momentum_score'] >= 40) & \
               (df['bullish_sweep_score'] == 0) & \
               (df['hour'].between(12, 21)) & \
               (df['atr_5'] > df['atr_20'])

        sigs = df[mask].copy().reset_index(drop=True)
        if len(sigs) == 0:
            continue

        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        opens = df['open'].values
        atrs = df['atr_14'].values
        sig_indices = df.index[mask].values

        for sl_mult, tp_mult, label in sltp_ratios:
            wins = 0
            losses = 0
            gross_pnls = []
            net_pnls = []

            for idx in sig_indices:
                if idx + 1 >= len(df):
                    continue
                entry_p = opens[idx + 1]
                atr_val = atrs[idx]

                sl_price = entry_p - sl_mult * atr_val
                tp_price = entry_p + tp_mult * atr_val

                hit = None
                exit_price = entry_p

                # Search forward up to 30 bars for SL or TP hit
                for f_idx in range(idx + 1, min(idx + 31, len(df))):
                    curr_h = highs[f_idx]
                    curr_l = lows[f_idx]

                    # Check if both hit in same candle (worst case: SL hit first)
                    if curr_l <= sl_price and curr_h >= tp_price:
                        hit = 'SL'
                        exit_price = sl_price
                        break
                    elif curr_l <= sl_price:
                        hit = 'SL'
                        exit_price = sl_price
                        break
                    elif curr_h >= tp_price:
                        hit = 'TP'
                        exit_price = tp_price
                        break

                if hit is None:
                    # Timeout exit at bar 30
                    exit_idx = min(idx + 30, len(df) - 1)
                    exit_price = closes[exit_idx]
                    hit = 'WIN' if exit_price > entry_p else 'LOSS'

                ret = (exit_price - entry_p) / entry_p
                gross_pnl = ret * entry_p * LOT_SIZE_OZ
                net_pnl = gross_pnl - COST_PER_TRADE_USD

                gross_pnls.append(gross_pnl)
                net_pnls.append(net_pnl)

                if net_pnl > 0:
                    wins += 1
                else:
                    losses += 1

            n_total = wins + losses
            wr = (wins / n_total * 100) if n_total > 0 else 0.0
            
            net_pnls_s = pd.Series(net_pnls)
            pos_sum = net_pnls_s[net_pnls_s > 0].sum()
            neg_sum = abs(net_pnls_s[net_pnls_s < 0].sum())
            net_pf = (pos_sum / neg_sum) if neg_sum > 0 else 0.0
            avg_net_usd = net_pnls_s.mean() if len(net_pnls_s) > 0 else 0.0

            all_results.append({
                'Timeframe': tf,
                'SL/TP Model': label,
                'Trades': n_total,
                'Win Rate %': f"{wr:.2f}%",
                'Net PF': f"{net_pf:.2f}",
                'Avg Net $/Trade': f"${avg_net_usd:.2f}",
                'Total Net PnL': f"${net_pnls_s.sum():,.2f}"
            })

    res_df = pd.DataFrame(all_results)
    print("\n=" * 80)
    print("CASE B DYNAMIC ATR SL/TP OPTIMIZATION RESULTS")
    print("=" * 80)
    print(res_df.to_string(index=False))

    out_file = os.path.join(BASE_DIR, 'XAUUSD_CaseB_Optimization', 'case_b_sltp_results.csv')
    res_df.to_csv(out_file, index=False)
    print(f"\nSaved SL/TP optimization results to: {out_file}")

if __name__ == '__main__':
    run_sltp_grid_search()

