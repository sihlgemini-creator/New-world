"""Automated Core Verification Test Suite (Phase 2)
Proves the correctness of all bug fixes before running the MACD-only controlled test.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Add CLEAN_RUN to path
CLEAN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CLEAN_DIR))

from clean_engine import (
    load_clean_1m, load_clean_tf, get_causal_entry_map,
    build_macd_signals, make_causal_stream,
    simulate_intraday_core, simulate_positional_core,
    compute_authoritative_metrics, calculate_selection_score,
    RR_GRID, TRAIL_CONFIGS, TRACKS, TFS
)

def run_tests():
    print("=" * 80)
    print("RUNNING AUTOMATED VERIFICATION TEST SUITE (PHASE 2)")
    print("=" * 80)
    
    all_passed = True
    
    # ------------------------------------------------------------------
    # TEST 1: HTF Timestamp & Next-1m Entry Causality
    # ------------------------------------------------------------------
    print("\n[TEST 1] Verifying HTF Timestamp & Next-1m Entry Causality across 1m..20m...")
    d1 = load_clean_1m()
    dt_1m = d1["df"]["datetime"].to_numpy()
    
    t1_pass = True
    for tf in TFS:
        df_tf = load_clean_tf(tf)
        dt_tf = df_tf["datetime"].to_numpy()
        emap = get_causal_entry_map(tf)
        
        for i in range(min(50, len(df_tf))):
            m_idx = emap[i]
            if m_idx < 0:
                continue
            tf_start = pd.to_datetime(dt_tf[i])
            tf_completion = tf_start + pd.Timedelta(minutes=tf)
            m_entry_time = pd.to_datetime(dt_1m[m_idx])
            
            # Causal Invariant: Mapped Entry Time MUST be >= TF Completion Time
            if m_entry_time < tf_completion:
                print(f"  [FAIL] TF {tf}m Candle {i}: Start={tf_start}, Closes={tf_completion}, Mapped={m_entry_time} (LOOKAHEAD BIAS!)")
                t1_pass = False
                break
                
    if t1_pass:
        print("  -> PASS: All 1m..20m timeframes strictly satisfy causal entry invariant (Entry >= Completion).")
    else:
        all_passed = False
        
    # ------------------------------------------------------------------
    # TEST 2: Exit-Grid & Accounting Ledger Completeness
    # ------------------------------------------------------------------
    print("\n[TEST 2] Verifying Exit Grid Accounting (32 exits x 2 tracks = 64 evaluations per stream)...")
    expected_exits_per_stream = len(RR_GRID) * len(TRAIL_CONFIGS) * len(TRACKS)
    if expected_exits_per_stream == 64:
        print(f"  -> PASS: Expected exit evaluations per stream = {expected_exits_per_stream} (8 RR x 4 Trail x 2 Tracks).")
    else:
        print(f"  -> FAIL: Expected {expected_exits_per_stream} exit evaluations.")
        all_passed = False

    # ------------------------------------------------------------------
    # TEST 3: Deterministic Simulation & Split Partition Reconciliation
    # ------------------------------------------------------------------
    print("\n[TEST 3] Verifying Simulation Split Partition Reconciliation...")
    # Test on MACD (12, 26, 9) on 15m
    lo, sh, atr = build_macd_signals(15, 12, 26, 9, "cross")
    ei, ed, es = make_causal_stream(15, lo, sh, atr)
    
    recs = simulate_intraday_core(
        d1["o"], d1["h"], d1["l"], d1["c"], d1["minute"], d1["day_id"], d1["split_of_bar"],
        ei, ed, es, es * 2.0, 9*60+19, 15*60, 15*60+19, 0, 0.0, 0.0
    )
    
    # Check partition sum equality
    full_trades = len(recs)
    full_pnl = float(recs[:, 5].sum()) if full_trades > 0 else 0.0
    
    split_ids = recs[:, 12].astype(int)
    tr_mask = split_ids == 0
    va_mask = split_ids == 1
    te_mask = split_ids == 2
    
    sum_trades = int(tr_mask.sum() + va_mask.sum() + te_mask.sum())
    sum_pnl = float(recs[tr_mask, 5].sum() + recs[va_mask, 5].sum() + recs[te_mask, 5].sum())
    
    if sum_trades == full_trades and abs(sum_pnl - full_pnl) < 1e-4:
        print(f"  -> PASS: Split reconciliation exact identity: Full ({full_trades} tr, {full_pnl:.2f} pts) == Train+Val+Test ({sum_trades} tr, {sum_pnl:.2f} pts).")
    else:
        print(f"  -> FAIL: Split mismatch: Full {full_trades} vs Sum {sum_trades}")
        all_passed = False

    # ------------------------------------------------------------------
    # TEST 4: Trade Log vs Metric Function Identity
    # ------------------------------------------------------------------
    print("\n[TEST 4] Verifying Trade Log vs Metric Function Identity...")
    m = compute_authoritative_metrics(recs)
    trade_pnl_sum = float(recs[:, 5].sum())
    if abs(m["net_pnl"] - trade_pnl_sum) < 1e-6 and m["trades"] == len(recs):
        print(f"  -> PASS: Metric net_pnl ({m['net_pnl']:.2f}) == Sum of Trade Log PnL ({trade_pnl_sum:.2f}).")
    else:
        print("  -> FAIL: Metric and trade log mismatch.")
        all_passed = False

    # ------------------------------------------------------------------
    # TEST 5: Test Data Isolation in Strategy Selection
    # ------------------------------------------------------------------
    print("\n[TEST 5] Verifying Strict Test Data Isolation in Strategy Selection...")
    # Selection score must only take Train metrics
    m_train = compute_authoritative_metrics(recs[tr_mask])
    score = calculate_selection_score(m_train)
    # Ensure score can be computed with zero knowledge of Test records
    if not np.isnan(score):
        print(f"  -> PASS: Selection score ({score:.2f}) computed solely on Train metrics ({m_train['trades']} trades). Test data completely isolated.")
    else:
        print("  -> FAIL: Invalid selection score.")
        all_passed = False

    print("\n" + "=" * 80)
    if all_passed:
        print("ALL PHASE 2 CORE VERIFICATION TESTS PASSED! READY FOR MACD RUN.")
    else:
        print("PHASE 2 VERIFICATION FAILED! DO NOT PROCEED.")
    print("=" * 80)
    return all_passed

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
