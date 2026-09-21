"""Combinatorial Sweep — Numba-accelerated version.

Sweep grid:
  10 TFs × 32 rules × 6 SL-mult × 7 RR × 5 RVol-filter = 67,200 combos

With Numba, each backtest runs in <1ms → full sweep completes in ~5-10 minutes.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import talib

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    TIMEFRAMES, START_DATE, REPORTS_DIR,
    RR_GRID, SL_ATR_GRID, RVOL_FILTER_GRID,
    ATR_PERIOD, MIN_TRADES, TOP_N,
    ENTRY_AFTER_MIN, ENTRY_CUTOFF_MIN, SQUAREOFF_MIN, ROUND_TRIP,
)
from data_loader import load_all
from indicators import compute_all
from signal_rules import ALL_RULES, apply_rvol_filter
from backtest_fast import simulate_fast, metrics_fast, warmup


_SESSIONS = [
    ("0915_0930",  9*60+15,  9*60+30),
    ("0930_1030",  9*60+30, 10*60+30),
    ("1030_1200", 10*60+30, 12*60),
    ("1200_1330", 12*60,    13*60+30),
    ("1330_1500", 13*60+30, 15*60),
    ("1500_1515", 15*60,    15*60+15),
]


def _sess_breakdown(t_pnl, t_emin, t_dir):
    out = {}
    for name, s, e in _SESSIONS:
        mask = (t_emin >= s) & (t_emin < e)
        if mask.sum() < 3:
            continue
        sub_pnl = t_pnl[mask]
        wr = float((sub_pnl > 0).mean())
        out[f"s_{name}_n"]  = int(mask.sum())
        out[f"s_{name}_wr"] = round(wr, 4)
    return out


def _prep_df(df: pd.DataFrame):
    """Pre-compute typed arrays from a TF DataFrame."""
    opens   = df["open"].values.astype(np.float64)
    highs   = df["high"].values.astype(np.float64)
    lows    = df["low"].values.astype(np.float64)
    closes  = df["close"].values.astype(np.float64)
    minutes = df["_min"].values.astype(np.int32)
    # Encode _date as consecutive integer day index
    dates_raw = df["_date"].values
    unique_dates = {d: i for i, d in enumerate(dict.fromkeys(dates_raw))}
    date_idx = np.array([unique_dates[d] for d in dates_raw], dtype=np.int32)
    atr = talib.ATR(highs, lows, closes, ATR_PERIOD)
    # Replace leading NaNs with median so sl_d is never NaN
    med_atr = float(np.nanmedian(atr))
    atr = np.where(np.isnan(atr), med_atr, atr)
    return opens, highs, lows, closes, minutes, date_idx, atr


def sweep_tf(tf: int, df_raw: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    print(f"\n{'='*68}")
    print(f"  TF={tf}m | rows={len(df_raw):,} | combos={len(ALL_RULES)*len(SL_ATR_GRID)*len(RR_GRID)*len(RVOL_FILTER_GRID):,}")

    df  = compute_all(df_raw)
    opens, highs, lows, closes, minutes, date_idx, atr = _prep_df(df)

    rows = []

    for rule_name, rule_fn in ALL_RULES.items():
        try:
            base_signals = rule_fn(df).astype(np.int8)
        except Exception as ex:
            print(f"  [WARN] {rule_name}: {ex}")
            continue

        for rvol_min in RVOL_FILTER_GRID:
            signals = apply_rvol_filter(base_signals, df, rvol_min).astype(np.int8)
            n_sig   = int((signals != 0).sum())
            if n_sig < MIN_TRADES:
                continue

            for sl_mult in SL_ATR_GRID:
                for rr in RR_GRID:
                    res = simulate_fast(
                        opens, highs, lows, closes, minutes, date_idx,
                        signals, atr, sl_mult, rr,
                        ENTRY_AFTER_MIN, ENTRY_CUTOFF_MIN,
                        SQUAREOFF_MIN, ROUND_TRIP,
                    )
                    t_entry, t_exit, t_dir, t_pnl, t_ep, t_xp, t_reason, t_hold, t_emin, t_date = res

                    if len(t_pnl) < MIN_TRADES:
                        continue

                    m    = metrics_fast(t_pnl, t_dir, t_emin, t_date, t_reason, t_hold)
                    sess = _sess_breakdown(t_pnl, t_emin, t_dir)

                    rows.append({
                        "tf_min":      tf,
                        "rule":        rule_name,
                        "sl_atr_mult": sl_mult,
                        "rr":          rr,
                        "rvol_filter": rvol_min,
                        **{k: v for k, v in m.items() if k not in ("label","status")},
                        **sess,
                    })

    result = pd.DataFrame(rows)
    elapsed = time.time() - t0

    if result.empty:
        print(f"  [TF={tf}m] No valid combinations. ({elapsed:.1f}s)")
        return result

    result.sort_values("expectancy", ascending=False, inplace=True)
    result.reset_index(drop=True, inplace=True)
    print(f"  Done: {elapsed:.1f}s | valid={len(result):,}")

    top = result.head(5)[["rule","sl_atr_mult","rr","rvol_filter","n","win_rate","profit_factor","expectancy","net_pnl"]]
    print(f"  Top-5 (Expectancy):\n{top.to_string(index=False)}", flush=True)
    return result


def run_all_sweeps(save: bool = True) -> Dict[int, pd.DataFrame]:
    T0 = time.time()
    print("=" * 68)
    print("NIFTY VOLUME + TECHNICAL INDICATOR — COMBINATORIAL BACKTEST")
    print(f"Data: {START_DATE}  |  TFs: {TIMEFRAMES}")
    print(f"Rules: {len(ALL_RULES)}  |  RR: {RR_GRID}")
    print(f"SL-ATR-mult: {SL_ATR_GRID}  |  RVol-filter: {RVOL_FILTER_GRID}")
    total = len(ALL_RULES) * len(SL_ATR_GRID) * len(RR_GRID) * len(RVOL_FILTER_GRID) * len(TIMEFRAMES)
    print(f"Total combinations across all TFs: {total:,}")
    print("=" * 68)

    # Warm up Numba JIT (compile once, fast for all subsequent calls)
    print("\n[JIT] Compiling Numba kernel ...", flush=True)
    warmup()

    print("\n[DATA] Loading ...", flush=True)
    all_dfs = load_all()

    results: Dict[int, pd.DataFrame] = {}
    for tf in TIMEFRAMES:
        if tf not in all_dfs or len(all_dfs[tf]) < 500:
            print(f"  SKIP TF={tf}m")
            continue
        results[tf] = sweep_tf(tf, all_dfs[tf])

    if save and results:
        _save_excel(results)
        _save_summary(results)

    print(f"\nTotal time: {(time.time()-T0)/60:.1f} min | Reports: {REPORTS_DIR}")
    return results


def _save_excel(results: Dict[int, pd.DataFrame]) -> None:
    fp = REPORTS_DIR / "NIFTY_BACKTEST_ALL_COMBINATIONS.xlsx"
    print(f"\nSaving Excel -> {fp} ...", flush=True)
    with pd.ExcelWriter(fp, engine="openpyxl") as w:
        for tf, df in results.items():
            if not df.empty:
                df.head(200).to_excel(w, sheet_name=f"TF_{tf}m", index=False)

        # Aggregated views
        all_df = pd.concat(results.values(), ignore_index=True)

        for sort_col, sheet in [
            ("expectancy",    "Top_Expectancy"),
            ("win_rate",      "Top_WinRate"),
            ("profit_factor", "Top_ProfitFactor"),
            ("net_pnl",       "Top_NetPnL"),
        ]:
            all_df.sort_values(sort_col, ascending=False, inplace=True)
            all_df.head(TOP_N * 10).to_excel(w, sheet_name=sheet, index=False)

        # Best per TF
        best_rows = []
        for tf, df in results.items():
            if not df.empty:
                row = df.iloc[0].to_dict()
                best_rows.append(row)
        if best_rows:
            pd.DataFrame(best_rows).to_excel(w, sheet_name="Best_Per_TF", index=False)

    print(f"Excel saved: {fp}")


def _save_summary(results: Dict[int, pd.DataFrame]) -> None:
    all_df = pd.concat(results.values(), ignore_index=True)
    fp_csv = REPORTS_DIR / "NIFTY_ALL_RESULTS.csv"
    all_df.to_csv(fp_csv, index=False)
    print(f"CSV saved: {fp_csv}  ({len(all_df):,} rows)")

    cols = ["tf_min","rule","sl_atr_mult","rr","rvol_filter",
            "n","win_rate","profit_factor","expectancy","net_pnl","max_drawdown","sharpe"]

    print("\n" + "="*90)
    print("TOP 20 COMBINATIONS — BY EXPECTANCY (ALL TIMEFRAMES)")
    print("="*90)
    top20 = all_df.sort_values("expectancy", ascending=False).head(20)
    print(top20[cols].to_string(index=False))

    print("\nTOP 10 — BY WIN RATE:")
    print(all_df.sort_values("win_rate", ascending=False).head(10)[cols].to_string(index=False))

    print("\nTOP 10 — BY PROFIT FACTOR:")
    print(all_df.sort_values("profit_factor", ascending=False).head(10)[cols].to_string(index=False))
    print("="*90)
