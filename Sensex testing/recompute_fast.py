"""
Fast recompute of OOS rankings from the already-generated per-slice metrics.
This avoids re-running backtests and works around the multiprocessing hang.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("optimizer/output")
INITIAL_CAPITAL = 100_000.0


def recompute_oos(row: pd.Series) -> dict:
    """Combine val+test metrics into OOS metrics and score."""
    total_trades = row["val_total_trades"] + row["test_total_trades"]
    winning_trades = row["val_winning_trades"] + row["test_winning_trades"]
    losing_trades = row["val_losing_trades"] + row["test_losing_trades"]
    gross_profit = row["val_gross_profit"] + row["test_gross_profit"]
    gross_loss = abs(row["val_gross_loss"]) + abs(row["test_gross_loss"])
    net_profit = row["val_net_profit"] + row["test_net_profit"]
    avg_trade = net_profit / total_trades if total_trades > 0 else 0.0

    win_rate = winning_trades / total_trades if total_trades > 0 else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 1e-9 else float("inf")
    expectancy = avg_trade

    max_drawdown = max(row["val_max_drawdown"], row["test_max_drawdown"])
    # Approximate OOS CAGR from net profit on 30% of data (scale roughly)
    net_return_pct = net_profit / INITIAL_CAPITAL * 100.0
    cagr = net_return_pct * 0.5  # rough annualisation for ~1.5-year OOS window

    sharpe = row["test_sharpe_ratio"]
    sortino = row["test_sortino_ratio"]

    filters = {
        "profit_factor_ok": profit_factor >= 1.40,
        "win_rate_ok": win_rate >= 0.55,
        "trades_ok": total_trades >= 45,  # scaled from 150 on 30% OOS
        "drawdown_ok": max_drawdown <= 0.20,
        "cagr_ok": cagr >= 0.0,
        "expectancy_ok": expectancy >= 0.0,
    }
    passed_filters = all(filters.values())

    n_net = min(max(net_return_pct / 100.0, 0.0), 1.0)
    n_pf = min(max(profit_factor / 2.0, 0.0), 1.0)
    n_sharpe = min(max(sharpe / 2.0, 0.0), 1.0)
    n_sortino = min(max(sortino / 2.5, 0.0), 1.0)
    n_cagr = min(max(cagr / 30.0, 0.0), 1.0)
    n_drawdown = max(0.0, 1.0 - max_drawdown / 0.20)
    n_trades = min(max(total_trades / 45.0, 0.0), 1.0)
    n_exp = min(max((expectancy / INITIAL_CAPITAL * 100.0) / 2.0, 0.0), 1.0)

    score = (
        0.25 * n_net
        + 0.20 * n_pf
        + 0.15 * n_sharpe
        + 0.10 * n_sortino
        + 0.10 * n_cagr
        + 0.10 * n_drawdown
        + 0.05 * n_trades
        + 0.05 * n_exp
    )

    if not passed_filters:
        score = 0.0

    return {
        "oos_total_trades": int(total_trades),
        "oos_winning_trades": int(winning_trades),
        "oos_losing_trades": int(losing_trades),
        "oos_win_rate": win_rate,
        "oos_profit_factor": profit_factor,
        "oos_expectancy": expectancy,
        "oos_net_profit": net_profit,
        "oos_net_return_pct": net_return_pct,
        "oos_gross_profit": gross_profit,
        "oos_gross_loss": gross_loss,
        "oos_max_drawdown": max_drawdown,
        "oos_cagr": cagr,
        "oos_sharpe_ratio": sharpe,
        "oos_sortino_ratio": sortino,
        "oos_passed_filters": passed_filters,
        "oos_score": score,
    }


def main() -> int:
    csv_path = OUTPUT_DIR / "results_all_timeframes.csv"
    if not csv_path.exists():
        print(f"Missing {csv_path}")
        return 1

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows")

    # Drop any stale OOS columns from the first run to avoid duplicate labels
    stale_cols = [c for c in df.columns if c.startswith("oos_")]
    if stale_cols:
        df = df.drop(columns=stale_cols)

    oos_rows = []
    for _, row in df.iterrows():
        oos_rows.append(recompute_oos(row))
    oos_df = pd.DataFrame(oos_rows)

    combined = pd.concat([df.reset_index(drop=True), oos_df], axis=1)
    combined = combined.sort_values("oos_score", ascending=False).reset_index(drop=True)

    # Save corrected full results
    combined.to_csv(OUTPUT_DIR / "results_all_timeframes_corrected.csv", index=False)

    # Final ranked table
    table_rows = []
    for _, r in combined.head(200).iterrows():
        table_rows.append({
            "TF": r["tf"],
            "Period": r["vb_per"],
            "Multiplier": r["vb_mult"],
            "Use_SLTP": r["use_sltp"],
            "SL": r["sl_pct"],
            "TP": r["tp_pct"],
            "Position_Size": r["qty_pct"],
            "Trades": r["oos_total_trades"],
            "Win_pct": r["oos_win_rate"] * 100,
            "PF": r["oos_profit_factor"],
            "Sharpe": r["oos_sharpe_ratio"],
            "Sortino": r["oos_sortino_ratio"],
            "CAGR_pct": r["oos_cagr"],
            "DD_pct": r["oos_max_drawdown"] * 100,
            "NetProfit": r["oos_net_profit"],
            "Score": r["oos_score"],
            "Passed": r["oos_passed_filters"],
        })
    table = pd.DataFrame(table_rows)
    table.to_csv(OUTPUT_DIR / "final_ranked_table_corrected.csv", index=False)

    # Best per timeframe
    best_per_tf = []
    for tf, grp in combined.groupby("tf"):
        best = grp.iloc[0]
        best_per_tf.append({
            "TF": tf,
            "Period": best["vb_per"],
            "Multiplier": best["vb_mult"],
            "Use_SLTP": best["use_sltp"],
            "SL_pct": best["sl_pct"],
            "TP_pct": best["tp_pct"],
            "Qty_pct": best["qty_pct"],
            "Trades": best["oos_total_trades"],
            "Win_pct": best["oos_win_rate"] * 100,
            "PF": best["oos_profit_factor"],
            "Sharpe": best["oos_sharpe_ratio"],
            "Sortino": best["oos_sortino_ratio"],
            "CAGR_pct": best["oos_cagr"],
            "DD_pct": best["oos_max_drawdown"] * 100,
            "NetProfit": best["oos_net_profit"],
            "Score": best["oos_score"],
            "Passed": best["oos_passed_filters"],
        })
    best_per_tf_df = pd.DataFrame(best_per_tf).sort_values("Score", ascending=False).reset_index(drop=True)
    best_per_tf_df.to_csv(OUTPUT_DIR / "best_per_timeframe_corrected.csv", index=False)

    # Mode comparison
    mode_rows = []
    for tf, grp in combined.groupby("tf"):
        with_sl = grp[grp["use_sltp"] == True].head(1)
        without_sl = grp[grp["use_sltp"] == False].head(1)
        row = {"tf": tf}
        if not with_sl.empty:
            r = with_sl.iloc[0]
            row.update({
                "with_net_profit": r["oos_net_profit"],
                "with_win_rate": r["oos_win_rate"],
                "with_pf": r["oos_profit_factor"],
                "with_dd": r["oos_max_drawdown"],
                "with_sharpe": r["oos_sharpe_ratio"],
                "with_cagr": r["oos_cagr"],
                "with_score": r["oos_score"],
            })
        if not without_sl.empty:
            r = without_sl.iloc[0]
            row.update({
                "without_net_profit": r["oos_net_profit"],
                "without_win_rate": r["oos_win_rate"],
                "without_pf": r["oos_profit_factor"],
                "without_dd": r["oos_max_drawdown"],
                "without_sharpe": r["oos_sharpe_ratio"],
                "without_cagr": r["oos_cagr"],
                "without_score": r["oos_score"],
            })
        mode_rows.append(row)
    mode_df = pd.DataFrame(mode_rows)
    mode_df.to_csv(OUTPUT_DIR / "mode_comparison_corrected.csv", index=False)

    # Top 10 with/without SLTP
    top_with = combined[combined["use_sltp"] == True].head(10)
    top_without = combined[combined["use_sltp"] == False].head(10)
    top_with.to_csv(OUTPUT_DIR / "top10_with_sltp_corrected.csv", index=False)
    top_without.to_csv(OUTPUT_DIR / "top10_without_sltp_corrected.csv", index=False)

    # Best overall
    best = combined.iloc[0]
    rec = {
        "best_timeframe": int(best["tf"]),
        "best_params": {
            "period": int(best["vb_per"]),
            "multiplier": float(best["vb_mult"]),
            "use_sltp": bool(best["use_sltp"]),
            "sl_pct": float(best["sl_pct"]),
            "tp_pct": float(best["tp_pct"]),
            "qty_pct": int(best["qty_pct"]),
        },
        "expected_metrics": {
            "win_rate": float(best["oos_win_rate"]) * 100,
            "profit_factor": float(best["oos_profit_factor"]),
            "max_drawdown": float(best["oos_max_drawdown"]) * 100,
            "cagr": float(best["oos_cagr"]),
            "sharpe": float(best["oos_sharpe_ratio"]),
            "sortino": float(best["oos_sortino_ratio"]),
            "trades": int(best["oos_total_trades"]),
            "net_profit": float(best["oos_net_profit"]),
            "passed_filters": bool(best["oos_passed_filters"]),
        },
    }
    with open(OUTPUT_DIR / "final_recommendation_corrected.json", "w") as f:
        json.dump(rec, f, indent=2)

    print("\n=== CORRECTED FINAL RECOMMENDATION ===")
    print(f"Best Timeframe      : {rec['best_timeframe']} minute")
    print(f"Period              : {rec['best_params']['period']}")
    print(f"Multiplier          : {rec['best_params']['multiplier']}")
    print(f"Use SLTP            : {rec['best_params']['use_sltp']}")
    print(f"SL / TP             : {rec['best_params']['sl_pct']}% / {rec['best_params']['tp_pct']}%")
    print(f"Qty                 : {rec['best_params']['qty_pct']}%")
    print(f"Expected Win Rate   : {rec['expected_metrics']['win_rate']:.2f}%")
    print(f"Expected PF         : {rec['expected_metrics']['profit_factor']:.3f}")
    print(f"Expected DD         : {rec['expected_metrics']['max_drawdown']:.2f}%")
    print(f"Expected CAGR       : {rec['expected_metrics']['cagr']:.2f}%")
    print(f"Expected Sharpe     : {rec['expected_metrics']['sharpe']:.3f}")
    print(f"Expected Sortino    : {rec['expected_metrics']['sortino']:.3f}")
    print(f"OOS Trades          : {rec['expected_metrics']['trades']}")
    print(f"Passed Filters      : {rec['expected_metrics']['passed_filters']}")
    print("\nTop 5 global:")
    print(table.head(5).to_string(index=False))
    print("\nBest per timeframe:")
    print(best_per_tf_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
