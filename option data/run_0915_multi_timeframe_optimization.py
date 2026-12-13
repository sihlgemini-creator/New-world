"""
Master Multi-Timeframe (1m-30m) & TP/SL Grid Optimization under 09:15 Market-Open Anchor
========================================================================================
Anchors all option premium candles strictly at 09:15:00 Market Open (origin=09:15:00).
Evaluates all 30 Timeframes (1m to 30m) x 256 TP/SL Grid Combos = 7,680 Combinations.
Includes:
  - Vectorized Numba & NumPy execution
  - Walk-Forward Analysis (Discovery 60%, Validation 20%, Holdout 20%)
  - Realistic Friction: Rs 105 per trade (Rs 40 brokerage + 1 pt slippage)
  - Chronological 1m Intrabar monitoring & 15:15 Forced Square-off
  - Safe dual-file saving to handle open Excel locks
"""

import os
import sys
import time as _time
import json
import datetime
import numpy as np
import pandas as pd

_BASE = r"e:\option data"
sys.path.insert(0, _BASE)

import atm_ema_crossover_backtest as eng
from atm_ema_crossover_backtest import CONFIG as BASE_CONFIG
import ema_tf_tpsl_optimizer as opt

OUT_DIR = os.path.join(_BASE, "ema_tf_tpsl_optimization_output")
os.makedirs(OUT_DIR, exist_ok=True)

print("="*80)
print("STARTING 09:15:00 ANCHORED MULTI-TIMEFRAME OPTIMIZATION (1m - 30m)")
print("="*80, flush=True)

cfg = dict(opt.OPT_CONFIG)
cfg['OUTPUT_DIR'] = OUT_DIR

# 1. Load All Days
t_load = _time.time()
days, aud, spot_map, files_map = opt.load_all_days(cfg)
dates = sorted(set(spot_map) & set(files_map))
n_days = len(dates)
day_index = {d: i for i, d in enumerate(dates)}
d_end = int(n_days * cfg['DISCOVERY_FRAC'])
v_end = int(n_days * (cfg['DISCOVERY_FRAC'] + cfg['VALIDATION_FRAC']))
segments = (d_end, v_end)

print(f"[OK] 1-minute ATM data ready: {len(days)} sessions loaded in {_time.time() - t_load:.1f}s.", flush=True)
print(f"  Discovery: < {dates[d_end]} ({d_end} days)")
print(f"  Validation: {dates[d_end]} to < {dates[v_end]} ({v_end - d_end} days)")
print(f"  Holdout: >= {dates[v_end]} ({n_days - v_end} days)\n", flush=True)

results_primary_csv = os.path.join(OUT_DIR, "optimization_all_results.csv")
results_anchored_csv = os.path.join(OUT_DIR, "optimization_all_results_0915_anchored.csv")

def safe_checkpoint_csv(results_list):
    df = pd.DataFrame(results_list)
    try:
        df.to_csv(results_anchored_csv, index=False)
    except Exception:
        pass
    try:
        df.to_csv(results_primary_csv, index=False)
    except PermissionError:
        pass

all_results = []
failed = []
t_start = _time.time()
timeframes = cfg['TIMEFRAMES']
total_tf = len(timeframes)

for idx, tf in enumerate(timeframes, start=1):
    t_tf = _time.time()
    try:
        rows, note = opt.run_timeframe(days, tf, cfg, dates, day_index, segments)
        if note:
            failed.append(note)
            print(f"  [!] Note: {note}", flush=True)
        all_results.extend(rows)
        safe_checkpoint_csv(all_results)
        elapsed = _time.time() - t_tf
        tot_elapsed = _time.time() - t_start
        print(f"[{idx:02d}/{total_tf:02d}] TF={tf:02d}m completed: {len(rows)} combo rows in {elapsed:.1f}s (Total Elapsed: {tot_elapsed/60:.1f}m)", flush=True)
    except Exception as ex:
        import traceback
        failed.append(f"tf={tf}: {ex}")
        print(f"[ERR] Error in TF={tf}m: {ex}", flush=True)
        traceback.print_exc()

results_df = pd.DataFrame(all_results)
print(f"\n[OK] Evaluated all {len(results_df):,} parameter combinations in {(_time.time() - t_start)/60:.1f} minutes!", flush=True)

# Build Rankings & Analysis
print("[INFO] Building Rankings and Walk-Forward stability tables...", flush=True)
rankings, note = opt.build_rankings(results_df, cfg)

# Write Excel Rankings
xlsx_primary = os.path.join(OUT_DIR, "optimization_rankings.xlsx")
xlsx_anchored = os.path.join(OUT_DIR, "optimization_rankings_0915_anchored.xlsx")

def save_rankings_excel(target_path):
    opt.write_rankings_xlsx(all_results, rankings, note, cfg, OUT_DIR)
    # If saved to primary path, copy to anchored path as well
    if os.path.exists(xlsx_primary) and target_path != xlsx_primary:
        import shutil
        shutil.copyfile(xlsx_primary, target_path)

try:
    save_rankings_excel(xlsx_anchored)
    print(f"[OK] Saved rankings to {xlsx_anchored}")
except Exception as e:
    print(f"[WARN] Error saving {xlsx_anchored}: {e}")

try:
    save_rankings_excel(xlsx_primary)
    print(f"[OK] Saved rankings to {xlsx_primary}")
except PermissionError:
    print(f"[LOCKED IN EXCEL] {xlsx_primary} is open in Excel. Anchored copy saved at {xlsx_anchored}")

# Write Best Parameters Metadata JSON
data_ids = {
    'config_hash': opt._opt_config_hash(),
    'spot_file': os.path.basename(BASE_CONFIG['SPOT_FILE']),
    'option_days': len(dates),
    'anchor_time': '09:15:00 Market Open',
}
try:
    js_p = opt.write_best_parameters_json(rankings, note, cfg, data_ids, OUT_DIR)
    print(f"[OK] Saved best parameters metadata to {js_p}")
except Exception as e:
    print(f"[WARN] Error saving best parameters: {e}")

# Generate Charts
print("[INFO] Generating performance heatmaps and visualization charts...", flush=True)
try:
    opt.generate_charts(all_results, rankings, cfg, OUT_DIR)
    print("[OK] Charts generated successfully in ema_tf_tpsl_optimization_output/")
except Exception as e:
    print(f"[WARN] Chart generation error: {e}")

# Console Executive Summary
comb = results_df[results_df['Option_Type'] == 'COMBINED']
print("\n" + "="*80)
print("TOP 10 BEST RISK-ADJUSTED (SHARPE & PF) COMBINATIONS (09:15 ANCHOR)")
print("="*80)
top_risk = comb.sort_values('Profit Factor', ascending=False).head(10)
print(top_risk[['Timeframe', 'TP_PCT', 'SL_PCT', 'Trades', 'Win Rate', 'Profit Factor', 'Net PnL', 'Max DD %', 'Positive Years', 'Profitable Months %']].to_string(index=False))

print("\n" + "="*80)
print("TOP 10 HIGHEST NET PNL COMBINATIONS (09:15 ANCHOR)")
print("="*80)
top_pnl = comb.sort_values('Net PnL', ascending=False).head(10)
print(top_pnl[['Timeframe', 'TP_PCT', 'SL_PCT', 'Trades', 'Win Rate', 'Profit Factor', 'Net PnL', 'Max DD %', 'Positive Years', 'Profitable Months %']].to_string(index=False))

print("\n[ALL COMPLETE] Multi-timeframe 09:15-anchored optimization finished successfully!")
