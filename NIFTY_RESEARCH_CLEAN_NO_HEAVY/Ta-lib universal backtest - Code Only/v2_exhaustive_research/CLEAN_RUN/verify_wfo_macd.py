"""Rolling Walk-Forward Verification for Best MACD Strategy
Tests the strategy across 4 rolling windows (60 days train / 20 days test) on 2026 data.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

CLEAN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CLEAN_DIR))

from clean_engine import (
    load_clean_1m, build_macd_signals, make_causal_stream,
    simulate_positional_core, compute_authoritative_metrics,
    ENTRY_AFTER, MAX_HOLD_POS_BARS
)

def run_wfo():
    print("=" * 80)
    print("ROLLING WALK-FORWARD (WFO) VERIFICATION FOR BEST MACD STRATEGY")
    print("=" * 80)
    
    d1 = load_clean_1m()
    dt_arr = d1["df"]["datetime"]
    days_arr = d1["day_id"]
    n_days = d1["n_days"] # 160 days
    
    # Strategy parameters: MACD (16, 26, 13) on 20m, hist0, pure_trail_075R_075x, RR 2.0
    tf, fast, slow, signal, arch = 20, 16, 26, 13, "hist0"
    lo, sh, atr = build_macd_signals(tf, fast, slow, signal, arch)
    ei, ed, es = make_causal_stream(tf, lo, sh, atr)
    
    # 4 Rolling Windows: 60 days Train / 20 days Test (Step = 20 days)
    # W1: Train [0:60], Test [60:80]
    # W2: Train [20:80], Test [80:100]
    # W3: Train [40:100], Test [100:120]
    # W4: Train [60:120], Test [120:140]
    # W5: Train [80:140], Test [140:160]
    
    windows = [
        ("Window 1", 0, 60, 60, 80),
        ("Window 2", 20, 80, 80, 100),
        ("Window 3", 40, 100, 100, 120),
        ("Window 4", 60, 120, 120, 140),
        ("Window 5", 80, 140, 140, 160)
    ]
    
    wfo_results = []
    
    for w_name, tr0, tr1, te0, te1 in windows:
        # Create temporary bar split for window
        w_split = np.full(len(days_arr), -1, np.int8)
        w_split[(days_arr >= tr0) & (days_arr < tr1)] = 0 # Train
        w_split[(days_arr >= te0) & (days_arr < te1)] = 1 # Test OOS
        
        # Simulate
        recs = simulate_positional_core(
            d1["o"], d1["h"], d1["l"], d1["c"], d1["minute"], d1["day_id"], w_split,
            ei, ed, es, es * 2.0,
            ENTRY_AFTER, MAX_HOLD_POS_BARS,
            2, 0.75, 0.75
        )
        
        # Filter by window partitions
        tr_recs = recs[recs[:, 12] == 0]
        te_recs = recs[recs[:, 12] == 1]
        
        m_tr = compute_authoritative_metrics(tr_recs)
        m_te = compute_authoritative_metrics(te_recs)
        
        d_tr0 = dt_arr[days_arr == tr0].iloc[0].strftime("%Y-%m-%d")
        d_tr1 = dt_arr[days_arr == tr1 - 1].iloc[-1].strftime("%Y-%m-%d")
        d_te0 = dt_arr[days_arr == te0].iloc[0].strftime("%Y-%m-%d")
        d_te1 = dt_arr[days_arr == te1 - 1].iloc[-1].strftime("%Y-%m-%d")
        
        print(f"\n[{w_name}]")
        print(f"  Train: [{d_tr0} to {d_tr1}] ({m_tr['trades']} trades, WR: {m_tr['win_rate']*100:.2f}%, PnL: {m_tr['net_pnl']:.2f} pts)")
        print(f"  Test:  [{d_te0} to {d_te1}] ({m_te['trades']} trades, WR: {m_te['win_rate']*100:.2f}%, PnL: {m_te['net_pnl']:.2f} pts)")
        
        wfo_results.append({
            "Window": w_name,
            "Train Period": f"{d_tr0} to {d_tr1}",
            "Train Trades": m_tr["trades"],
            "Train Win Rate (%)": round(m_tr["win_rate"] * 100, 2),
            "Train PnL": round(m_tr["net_pnl"], 2),
            "Test Period (OOS)": f"{d_te0} to {d_te1}",
            "Test Trades": m_te["trades"],
            "Test Win Rate (%)": round(m_te["win_rate"] * 100, 2),
            "Test PnL": round(m_te["net_pnl"], 2)
        })
        
    df_wfo = pd.DataFrame(wfo_results)
    df_wfo.to_csv(CLEAN_DIR / "MACD_ROLLING_WFO_REPORT.csv", index=False)
    print("\n" + "=" * 80)
    print("WFO VERIFICATION COMPLETE. REPORT SAVED TO: MACD_ROLLING_WFO_REPORT.csv")
    print("=" * 80)

if __name__ == "__main__":
    run_wfo()
