"""
Proper trade optimization with next-open execution.

Two modes:
1. Signal-to-signal (no SL/TP)
2. With SL/TP (SL/TP ratio capped at 2:1 to avoid curve-fitting)

Entry: open of next candle after signal.
Exit: opposite signal close (mode 1) or first SL/TP hit / opposite signal (mode 2).
"""

from __future__ import annotations

import itertools
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from optimizer.signal_trade_engine import simulate_signal_to_signal, simulate_with_sltp, compute_trade_metrics
from optimizer.vb_strategy import load_csv

OUTPUT_DIR = Path("optimizer/output/proper_trade_opt")
TIMEFRAMES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30]

PER_GRID = list(range(10, 122, 2))
MULT_GRID = [round(x, 1) for x in np.arange(1.0, 10.2, 0.2)]
SL_GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
TP_GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]


def optimize_timeframe(tf: int) -> dict:
    print(f"[START] timeframe {tf}m")
    df = load_csv(f"sensex spot/SENSEX_{tf}m.csv")

    # ── Mode 1: signal-to-signal (no SL/TP) ─────────────────────────────
    results_no_sltp = []
    for per, mult in itertools.product(PER_GRID, MULT_GRID):
        trades = simulate_signal_to_signal(df, per, mult)
        if len(trades) < 50:
            continue
        m = compute_trade_metrics(trades)
        # Score: reward net points, PF, win rate, penalize low trade count
        score = (
            0.35 * min(max(m["net_points"] / 20000, -1), 1)
            + 0.25 * min(max((m["profit_factor"] - 1) / 2, 0), 1)
            + 0.20 * m["win_rate"]
            + 0.20 * min(max(m["trades"] / 500, 0), 1)
        )
        results_no_sltp.append({
            "tf": tf, "vb_per": per, "vb_mult": mult,
            "use_sltp": False, "sl_pct": 0.0, "tp_pct": 0.0,
            **m, "score": score,
        })

    df_no_sltp = pd.DataFrame(results_no_sltp).sort_values("score", ascending=False).reset_index(drop=True)

    # ── Mode 2: with SL/TP ──────────────────────────────────────────────
    results_sltp = []
    # Limit SL/TP ratio to <= 2 to avoid bull-market curve-fitting
    for per, mult, sl, tp in itertools.product(PER_GRID[:8:2], MULT_GRID[::4], SL_GRID, TP_GRID):
        if sl / tp > 2.0:
            continue
        trades = simulate_with_sltp(df, per, mult, sl, tp)
        if len(trades) < 50:
            continue
        m = compute_trade_metrics(trades)
        score = (
            0.35 * min(max(m["net_points"] / 20000, -1), 1)
            + 0.25 * min(max((m["profit_factor"] - 1) / 2, 0), 1)
            + 0.20 * m["win_rate"]
            + 0.20 * min(max(m["trades"] / 500, 0), 1)
        )
        results_sltp.append({
            "tf": tf, "vb_per": per, "vb_mult": mult,
            "use_sltp": True, "sl_pct": sl, "tp_pct": tp,
            **m, "score": score,
        })

    df_sltp = pd.DataFrame(results_sltp).sort_values("score", ascending=False).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_no_sltp.to_csv(OUTPUT_DIR / f"tf_{tf}m_no_sltp.csv", index=False)
    df_sltp.to_csv(OUTPUT_DIR / f"tf_{tf}m_with_sltp.csv", index=False)

    print(f"[DONE] {tf}m: no-sltp={len(df_no_sltp)}, with-sltp={len(df_sltp)}")
    return {"tf": tf, "no_sltp": df_no_sltp, "with_sltp": df_sltp}


def main() -> int:
    n_workers = min(len(TIMEFRAMES), os.cpu_count() or 4)
    print(f"Running proper trade optimization across {len(TIMEFRAMES)} timeframes using {n_workers} workers...")

    results = {}
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(optimize_timeframe, tf): tf for tf in TIMEFRAMES}
        for future in as_completed(futures):
            tf = futures[future]
            try:
                results[tf] = future.result()
            except Exception as exc:
                print(f"[ERROR] {tf}m failed: {exc}")

    # Combine best per timeframe
    summary_rows = []
    for tf, res in results.items():
        if not res["no_sltp"].empty:
            best_no = res["no_sltp"].iloc[0]
            summary_rows.append({
                "tf": tf, "mode": "NO_SLTP",
                "vb_per": best_no["vb_per"], "vb_mult": best_no["vb_mult"],
                "sl_pct": 0, "tp_pct": 0,
                "trades": best_no["trades"], "win_rate": best_no["win_rate"],
                "profit_factor": best_no["profit_factor"], "net_points": best_no["net_points"],
                "avg_trade": best_no["avg_trade"], "score": best_no["score"],
            })
        if not res["with_sltp"].empty:
            best_sl = res["with_sltp"].iloc[0]
            summary_rows.append({
                "tf": tf, "mode": "WITH_SLTP",
                "vb_per": best_sl["vb_per"], "vb_mult": best_sl["vb_mult"],
                "sl_pct": best_sl["sl_pct"], "tp_pct": best_sl["tp_pct"],
                "trades": best_sl["trades"], "win_rate": best_sl["win_rate"],
                "profit_factor": best_sl["profit_factor"], "net_points": best_sl["net_points"],
                "avg_trade": best_sl["avg_trade"], "score": best_sl["score"],
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "summary_best_per_tf.csv", index=False)

    # Best overall by mode
    print("\n=== BEST NO-SLTP SETTING ===")
    best_no = summary[summary["mode"] == "NO_SLTP"].sort_values("score", ascending=False).iloc[0]
    print(best_no.to_string())

    print("\n=== BEST WITH-SLTP SETTING ===")
    best_sl = summary[summary["mode"] == "WITH_SLTP"].sort_values("score", ascending=False).iloc[0]
    print(best_sl.to_string())

    print("\n=== SUMMARY TABLE ===")
    print(summary.to_string(index=False))

    with open(OUTPUT_DIR / "best_recommendation.json", "w") as f:
        json.dump({
            "best_no_sltp": best_no.to_dict(),
            "best_with_sltp": best_sl.to_dict(),
        }, f, indent=2, default=str)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
