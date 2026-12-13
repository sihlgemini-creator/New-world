"""
Big SL / Small TP & Trailing Stop Loss (TSL) Optimization across Strikes & Timeframes
=====================================================================================
Optimized with Numba parallel kernels for instant execution.
"""

import os
import sys
import json
import time as _time
import datetime
from datetime import time, timedelta
import numpy as np
import pandas as pd
from numba import njit, prange

_BASE = r"e:\option data"
sys.path.insert(0, _BASE)

import atm_ema_crossover_backtest as eng
from atm_ema_crossover_backtest import CONFIG as BASE_CONFIG
import ema_tf_tpsl_optimizer as opt

OUTPUT_DIR = os.path.join(_BASE, "big_sl_tsl_optimization_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load multi-strike daily data from cache
print("[INFO] Loading cached multi-strike data...", flush=True)
manifest_p = os.path.join(_BASE, "opt_cache_strikes", "manifest.json")
with open(manifest_p) as f:
    manifest = json.load(f)

sorted_keys = sorted(manifest.keys())
valid_dates = [datetime.datetime.strptime(k, "%Y%m%d").date() for k in sorted_keys]
n_days = len(valid_dates)
day_index = {d: i for i, d in enumerate(valid_dates)}

d_end = int(n_days * 0.60)
v_end = int(n_days * 0.80)
segments = (d_end, v_end)

print(f"[OK] {n_days} sessions available. Discovery < {valid_dates[d_end]}, Validation < {valid_dates[v_end]}, Holdout >= {valid_dates[v_end]}")

OFFSETS = [-2, -1, 0, 1, 2, 3]  # ITM2, ITM1, ATM, OTM1, OTM2, OTM3
TIMEFRAMES = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 25, 30]

days_by_offset = {off: {} for off in OFFSETS}
t0 = _time.time()
for k in sorted_keys:
    d = datetime.datetime.strptime(k, "%Y%m%d").date()
    p = os.path.join(_BASE, "opt_cache_strikes", f"strikes_1m_{k}.parquet")
    if os.path.exists(p):
        try:
            df = pd.read_parquet(p)
            for off in OFFSETS:
                sub = df[df['Offset'] == off]
                if not sub.empty:
                    days_by_offset[off][d] = sub
        except Exception:
            pass
print(f"[OK] Multi-strike data loaded in {_time.time() - t0:.1f}s")


# 2. High-performance Numba Kernel
@njit(fastmath=True)
def simulate_single_trade(hi, lo, op, m0, sq_rel, ema_loc, ema_price, E, tp_pct, sl_init_pct, tsl_pct, slip):
    tp_price = E * (1.0 - tp_pct / 100.0)
    curr_sl = E * (1.0 + sl_init_pct / 100.0)
    lowest_low = E
    
    for t in range(sq_rel + 1):
        if t == sq_rel:
            raw_open = op[m0 + t]
            if not np.isfinite(raw_open):
                raw_open = E
            return t + m0, raw_open + slip, 3, False  # 3 = SQ
            
        h_t = hi[m0 + t]
        l_t = lo[m0 + t]
        o_t = op[m0 + t]
        
        # Trailing SL update
        if tsl_pct > 0.0:
            if np.isfinite(l_t) and l_t < lowest_low:
                lowest_low = l_t
                trail_level = lowest_low * (1.0 + tsl_pct / 100.0)
                if trail_level < curr_sl:
                    curr_sl = trail_level
                    
        sl_hit = (h_t >= curr_sl) if np.isfinite(h_t) else False
        tp_hit = (l_t <= tp_price) if np.isfinite(l_t) else False
        ema_hit = (t == ema_loc)
        
        if sl_hit and tp_hit:
            px = o_t if (np.isfinite(o_t) and o_t > curr_sl) else curr_sl
            return t + m0, px + slip, 1, True  # 1 = SL, ambig = True
            
        if sl_hit:
            px = o_t if (np.isfinite(o_t) and o_t > curr_sl) else curr_sl
            return t + m0, px + slip, 1, False # 1 = SL
            
        if tp_hit:
            px = o_t if (np.isfinite(o_t) and o_t < tp_price) else tp_price
            return t + m0, px + slip, 0, False # 0 = TP
            
        if ema_hit:
            return t + m0, ema_price + slip, 2, False # 2 = EMA
            
    raw_open = op[m0 + sq_rel]
    if not np.isfinite(raw_open):
        raw_open = E
    return sq_rel + m0, raw_open + slip, 3, False


@njit(parallel=True, fastmath=True)
def batch_simulate(hi_mat, lo_mat, op_mat, m0s, sq_rels, ema_locs, ema_prices, Es,
                   tp_pct, sl_init_pct, tsl_pct, slip):
    N = len(Es)
    out_locs = np.empty(N, dtype=np.int32)
    out_prices = np.empty(N, dtype=np.float64)
    out_reasons = np.empty(N, dtype=np.int8)
    out_ambigs = np.empty(N, dtype=np.bool_)
    
    for i in prange(N):
        xl, xp, xr, xa = simulate_single_trade(
            hi_mat[i], lo_mat[i], op_mat[i], m0s[i], sq_rels[i],
            ema_locs[i], ema_prices[i], Es[i],
            tp_pct, sl_init_pct, tsl_pct, slip
        )
        out_locs[i] = xl
        out_prices[i] = xp
        out_reasons[i] = xr
        out_ambigs[i] = xa
        
    return out_locs, out_prices, out_reasons, out_ambigs


def run_strike_scenario_numba(off, tf, leg_indices, day_indices, entries,
                             hi_mat, lo_mat, op_mat, m0s, sq_rels, ema_locs, ema_prices, Es,
                             tp_pct, sl_init_pct, tsl_pct, mode_name):
    slip = BASE_CONFIG['SLIPPAGE_POINTS']
    tsl_val = float(tsl_pct) if tsl_pct is not None else 0.0
    
    # Run parallel batch simulation
    exit_locs, exit_prices, reasons, ambigs = batch_simulate(
        hi_mat, lo_mat, op_mat, m0s, sq_rels, ema_locs, ema_prices, Es,
        float(tp_pct), float(sl_init_pct), tsl_val, slip
    )

    rows = []
    leg_trades = {}
    for leg in ('CE', 'PE'):
        idx = leg_indices[leg]
        tr = {'ei': [], 'day': [], 'eloc': [], 'xloc': [], 'eprice': [],
              'xprice': [], 'reason': [], 'ambig': [], 'hold': []}
        open_until = (-1, -1)
        for k in idx:
            di = day_indices[k]
            eloc = int(m0s[k])
            if (di, eloc) <= open_until:
                continue
            xl = int(exit_locs[k])
            open_until = (di, xl)
            tr['ei'].append(k)
            tr['day'].append(di)
            tr['eloc'].append(eloc)
            tr['xloc'].append(xl)
            tr['eprice'].append(Es[k])
            tr['xprice'].append(exit_prices[k])
            tr['reason'].append(reasons[k])
            tr['ambig'].append(ambigs[k])
            tr['hold'].append(xl - eloc)
        leg_trades[leg] = {k: np.asarray(v) for k, v in tr.items()}

    comb_tr = opt.merge_legs(leg_trades['CE'], leg_trades['PE'])
    moneyness_label = ('ATM' if off == 0 else ('ITM' + str(-off) if off < 0 else 'OTM' + str(off)))

    for leg_type, tr in [('CE', leg_trades['CE']), ('PE', leg_trades['PE']), ('COMBINED', comb_tr)]:
        m = opt.compute_combo_metrics(tr, valid_dates, BASE_CONFIG, segments)
        row = {
            'Offset': off,
            'Moneyness': moneyness_label,
            'Timeframe': tf,
            'Mode': mode_name,
            'TP_PCT': tp_pct,
            'SL_PCT': sl_init_pct,
            'TSL_PCT': tsl_pct if tsl_pct is not None else 0,
            'Option_Type': leg_type,
        }
        row.update(m)
        rows.append(row)
    return rows


# 3. Parameter grids
STATIC_GRID = [
    # (tp, sl) - Big SL, Small TP
    (15, 30), (15, 40), (15, 50),
    (20, 30), (20, 40), (20, 50), (20, 60), (20, 70), (20, 80),
    (25, 30), (25, 40), (25, 50), (25, 60), (25, 70), (25, 80),
    (30, 40), (30, 50), (30, 60), (30, 70), (30, 80),
]

TSL_GRID = [
    # (tp, initial_sl, tsl) - Trailing Stop Loss
    (15, 30, 20), (15, 40, 25),
    (20, 30, 20), (20, 30, 25), (20, 40, 25), (20, 40, 30), (20, 50, 30),
    (25, 30, 20), (25, 30, 25), (25, 30, 30),
    (25, 40, 20), (25, 40, 25), (25, 40, 30), (25, 50, 25), (25, 50, 30),
    (30, 40, 25), (30, 40, 30), (30, 50, 30),
    (35, 40, 25), (35, 40, 30), (35, 50, 30),
]

print(f"\n[INFO] Starting High-Speed Optimization across {len(OFFSETS)} strikes x {len(TIMEFRAMES)} timeframes...")
print(f"  Static Big SL / Small TP combos: {len(STATIC_GRID)}")
print(f"  TSL combos: {len(TSL_GRID)}")

all_results = []
t_start = _time.time()
cfg_opt = dict(opt.OPT_CONFIG)

for off in OFFSETS:
    days_off = days_by_offset[off]
    for tf in TIMEFRAMES:
        t_iter = _time.time()
        entries = opt.prep_timeframe(days_off, tf, cfg_opt)
        if not entries:
            continue

        N = len(entries)
        hi_mat = np.empty((N, 375), dtype=np.float64)
        lo_mat = np.empty((N, 375), dtype=np.float64)
        op_mat = np.empty((N, 375), dtype=np.float64)
        m0s = np.empty(N, dtype=np.int32)
        sq_rels = np.empty(N, dtype=np.int32)
        ema_locs = np.empty(N, dtype=np.int32)
        ema_prices = np.empty(N, dtype=np.float64)
        Es = np.empty(N, dtype=np.float64)
        day_indices = np.empty(N, dtype=np.int32)

        leg_indices = {'CE': [], 'PE': []}
        for k in range(N):
            e = entries[k]
            leg_indices[e['Leg']].append(k)
            day_indices[k] = day_index[e['Date']]
            m0 = e['entry_loc']
            m0s[k] = m0
            sq_rel = e['sq_loc'] - m0
            if sq_rel < 0 or sq_rel >= (375 - m0):
                sq_rel = (375 - m0) - 1
            sq_rels[k] = sq_rel
            Es[k] = e['entry_price']
            hi_mat[k] = e['hi']
            lo_mat[k] = e['lo']
            op_mat[k] = e['op']

            # EMA exit
            ema_l, ema_p = -1, np.nan
            day_base = pd.Timestamp(e['Date']) + timedelta(hours=9, minutes=15)
            for j in sorted(e['cross_exits']):
                t_open, px = e['cross_exits'][j]
                if t_open > e['Entry_Time']:
                    ema_l = int((t_open - day_base).total_seconds() // 60) - m0
                    ema_p = px
                    break
            ema_locs[k] = ema_l
            ema_prices[k] = ema_p if np.isfinite(ema_p) else 0.0

        for k in ('CE', 'PE'):
            leg_indices[k] = np.array(leg_indices[k], dtype=np.int64)

        # Run Static Big SL / Small TP
        for tp, sl in STATIC_GRID:
            rows = run_strike_scenario_numba(
                off, tf, leg_indices, day_indices, entries,
                hi_mat, lo_mat, op_mat, m0s, sq_rels, ema_locs, ema_prices, Es,
                tp, sl, None, "STATIC_BIG_SL"
            )
            all_results.extend(rows)

        # Run Trailing Stop Loss
        for tp, sl_init, tsl in TSL_GRID:
            rows = run_strike_scenario_numba(
                off, tf, leg_indices, day_indices, entries,
                hi_mat, lo_mat, op_mat, m0s, sq_rels, ema_locs, ema_prices, Es,
                tp, sl_init, tsl, "TRAILING_SL"
            )
            all_results.extend(rows)

        print(f"  Offset={off:+d} TF={tf}m done in {_time.time() - t_iter:.2f}s ({len(entries)} entries)", flush=True)

df_res = pd.DataFrame(all_results)
csv_path = os.path.join(OUTPUT_DIR, "big_sl_tsl_optimization_all_results.csv")
anchored_csv = os.path.join(OUTPUT_DIR, "big_sl_tsl_optimization_all_results_0915_anchored.csv")

try:
    df_res.to_csv(anchored_csv, index=False)
    print(f"\n[OK] Saved {len(df_res)} rows to {anchored_csv}")
except Exception as e:
    print(f"[WARN] Could not save {anchored_csv}: {e}")

try:
    df_res.to_csv(csv_path, index=False)
    print(f"[OK] Saved {len(df_res)} rows to {csv_path}")
except PermissionError:
    print(f"[LOCKED IN EXCEL] {csv_path} is open in Excel/Editor. Anchored copy saved at {anchored_csv}")

# Excel Summary Workbook
xlsx_path = os.path.join(OUTPUT_DIR, "big_sl_tsl_optimization_summary.xlsx")
anchored_xlsx = os.path.join(OUTPUT_DIR, "big_sl_tsl_optimization_summary_0915_anchored.xlsx")

def write_excel(xw):
    comb = df_res[df_res['Option_Type'] == 'COMBINED']
    # 1. Top Accuracy (Win Rate)
    comb.sort_values('Win Rate', ascending=False).head(50).to_excel(xw, sheet_name='Top Accuracy (WinRate)', index=False)
    # 2. Top Net PnL (Static Big SL)
    comb[comb['Mode'] == 'STATIC_BIG_SL'].sort_values('Net PnL', ascending=False).head(50).to_excel(xw, sheet_name='Top Static Big SL', index=False)
    # 3. Top Net PnL (Trailing SL)
    comb[comb['Mode'] == 'TRAILING_SL'].sort_values('Net PnL', ascending=False).head(50).to_excel(xw, sheet_name='Top Trailing SL', index=False)
    # 4. Robust Candidates (Discovery>0, Validation>0, Holdout>0)
    rob = comb[(comb['Discovery Net'] > 0) & (comb['Validation Net'] > 0) & (comb['Holdout Net'] > 0)]
    rob.sort_values('Net PnL', ascending=False).head(50).to_excel(xw, sheet_name='Robust Top 50', index=False)
    # 5. Best per Offset
    best_off = comb.sort_values('Net PnL', ascending=False).groupby(['Offset', 'Mode']).first().reset_index()
    best_off.to_excel(xw, sheet_name='Best Per Offset', index=False)

for xp in (anchored_xlsx, xlsx_path):
    try:
        with pd.ExcelWriter(xp, engine='openpyxl') as xw:
            write_excel(xw)
        print(f"[OK] Summary Excel saved to {xp}")
    except PermissionError:
        print(f"[LOCKED IN EXCEL] {xp} is open in Excel.")
    except Exception as e:
        print(f"[WARN] Error saving {xp}: {e}")

# Print Top Findings to Console
comb = df_res[df_res['Option_Type'] == 'COMBINED']
print("\n" + "="*80)
print("TOP 10 HIGHEST ACCURACY (WIN RATE) COMBINATIONS (09:15 ANCHOR)")
print("="*80)
top_wr = comb.sort_values('Win Rate', ascending=False).head(10)
print(top_wr[['Moneyness', 'Timeframe', 'Mode', 'TP_PCT', 'SL_PCT', 'TSL_PCT', 'Trades', 'Win Rate', 'Profit Factor', 'Net PnL', 'Max DD %']].to_string(index=False))

print("\n" + "="*80)
print("TOP 10 HIGHEST NET PNL COMBINATIONS (09:15 ANCHOR)")
print("="*80)
top_pnl = comb.sort_values('Net PnL', ascending=False).head(10)
print(top_pnl[['Moneyness', 'Timeframe', 'Mode', 'TP_PCT', 'SL_PCT', 'TSL_PCT', 'Trades', 'Win Rate', 'Profit Factor', 'Net PnL', 'Max DD %']].to_string(index=False))

