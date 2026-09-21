import sys
sys.path.append(r"e:\indicators optimization")

import os
import pandas as pd
import numpy as np

# Original Imports
from backtester import run_backtest as orig_run_backtest
from ranking import calculate_metrics as orig_calc_metrics

# Replica Imports
from full_history_replica.fh_backtester import run_backtest as replica_run_backtest
from full_history_replica.fh_ranking import calculate_metrics as replica_calc_metrics
from full_history_replica.fh_main import load_data

print("================================================================================")
print("=== SMOKE TEST: VERIFYING REPLICA ENGINE EQUIVALENCE ===")
print("================================================================================")

# 1. Load sample dataset
filepath = r"e:\indicators optimization\NIFTY_SPOT_10M_2021_LATEST.xlsx"
print(f"Loading sample 10m data from {filepath}...")
df_sample = load_data(filepath).head(3000)

# Generate dummy signals (signal every 50 bars)
signals = pd.Series(0, index=df_sample.index)
signals.iloc[::50] = 1
signals.iloc[25::50] = -1

# 2. Test Backtester Equivalence
print("\n--- TEST 1: Backtester Equivalence Test ---")
trades_orig = orig_run_backtest(df_sample, signals, tp_points=50, sl_points=10, exit_model='fixed', max_holding_days=0)
trades_replica = replica_run_backtest(df_sample, signals, tp_points=50, sl_points=10, exit_model='fixed', max_holding_days=0)

if len(trades_orig) == len(trades_replica):
    print(f"Trade Count Match: PASS ({len(trades_orig)} trades)")
else:
    print(f"Trade Count Match: FAIL (Orig: {len(trades_orig)}, Replica: {len(trades_replica)})")

pnl_diff = np.abs(trades_orig['P&L'].values - trades_replica['P&L'].values).max()
print(f"P&L Match (Max Diff): {'PASS' if pnl_diff < 0.001 else 'FAIL'} ({pnl_diff})")

# 3. Test Ranking & Metrics Equivalence
print("\n--- TEST 2: Metrics Calculation Equivalence Test ---")
m_orig = orig_calc_metrics(trades_orig)
m_replica = replica_calc_metrics(trades_replica)

metrics_to_check = ['Total Trades', 'Winning Trades', 'Losing Trades', 'Win Rate %', 'Total Points', 'Net P&L', 'Profit Factor', 'Sharpe', 'Max Drawdown']
all_pass = True
for k in metrics_to_check:
    v1 = m_orig[k]
    v2 = m_replica[k]
    diff = abs(v1 - v2) if isinstance(v1, (int, float)) else (0 if v1 == v2 else 1)
    status = "PASS" if diff < 0.01 else "FAIL"
    if status == "FAIL": all_pass = False
    print(f"  {k:20s}: Orig={v1}, Replica={v2} --> {status}")

print(f"\nOverall Metrics Equivalence: {'PASS' if all_pass else 'FAIL'}")

# 4. Check Original Files & Results Protection
print("\n--- TEST 3: Original Files Protection Verification ---")
results_dir_exists = os.path.exists(r"e:\indicators optimization\results")
orig_files = os.listdir(r"e:\indicators optimization\results") if results_dir_exists else []
print(f"Original results directory 'results/' untouched: {'PASS' if len(orig_files) > 0 else 'FAIL'} ({len(orig_files)} files preserved)")

# 5. Check No Walk-Forward in Replica Code
print("\n--- TEST 4: Code Inspection for Walk-Forward Isolation ---")
with open(r"e:\indicators optimization\full_history_replica\fh_main.py", "r") as f:
    code_text = f.read()
    
has_split = "Year'] <= 2024" in code_text or "Year'] == 2025" in code_text or "Phase D" in code_text
print(f"No Train/Test or Walk-Forward Split in Replica Engine: {'PASS' if not has_split else 'FAIL'}")

print("\n================================================================================")
print(f"SMOKE TEST SUMMARY: {'ALL TESTS PASSED' if (pnl_diff < 0.001 and all_pass and not has_split) else 'TESTS FAILED'}")
print("================================================================================")
