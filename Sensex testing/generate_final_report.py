"""
Generate final deliverables from the corrected OOS rankings.
- Excel workbook (one sheet per timeframe + summaries)
- Heatmaps
- Monte Carlo on corrected top-20 global parameter sets
- Final ranked table
- Recommendation JSON
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 7)
plt.rcParams["savefig.dpi"] = 150

OUTPUT_DIR = Path("optimizer/output")
INITIAL_CAPITAL = 100_000.0


def load_corrected() -> pd.DataFrame:
    return pd.read_csv(OUTPUT_DIR / "results_all_timeframes_corrected.csv")


def generate_excel(df: pd.DataFrame) -> Path:
    excel_path = OUTPUT_DIR / "vb_optimization_corrected.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        # Global ranked table
        ranked = render_final_table(df)
        ranked.to_excel(writer, sheet_name="Global_Ranked", index=False)

        # One sheet per timeframe (top 200 per tf)
        for tf in sorted(df["tf"].unique()):
            sub = df[df["tf"] == tf].head(200)
            sub.to_excel(writer, sheet_name=f"TF_{int(tf)}m", index=False)

        # Best per timeframe
        best_per_tf = []
        for tf, grp in df.groupby("tf"):
            best = grp.iloc[0]
            best_per_tf.append({
                "TF": int(tf),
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
        pd.DataFrame(best_per_tf).to_excel(writer, sheet_name="Best_Per_TF", index=False)

        # Top 10 with/without SLTP
        top_with = df[df["use_sltp"] == True].head(10)
        top_without = df[df["use_sltp"] == False].head(10)
        top_with.to_excel(writer, sheet_name="Top10_With_SLTP", index=False)
        if not top_without.empty:
            top_without.to_excel(writer, sheet_name="Top10_Without_SLTP", index=False)

        # Mode comparison
        mode_rows = []
        for tf, grp in df.groupby("tf"):
            with_sl = grp[grp["use_sltp"] == True].head(1)
            without_sl = grp[grp["use_sltp"] == False].head(1)
            row = {"tf": int(tf)}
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
        pd.DataFrame(mode_rows).to_excel(writer, sheet_name="Mode_Comparison", index=False)

    return excel_path


def render_final_table(df: pd.DataFrame, n: int = 200) -> pd.DataFrame:
    rows = []
    for _, r in df.head(n).iterrows():
        rows.append({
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
    return pd.DataFrame(rows)


def generate_heatmaps(df: pd.DataFrame) -> list[Path]:
    heatmap_dir = OUTPUT_DIR / "heatmaps_corrected"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    metrics = [("oos_score", "OOS Score"), ("oos_net_profit", "Net Profit"),
               ("oos_profit_factor", "Profit Factor"), ("oos_sharpe_ratio", "Sharpe")]
    for tf in sorted(df["tf"].unique()):
        tf_df = df[df["tf"] == tf]
        for use_sltp, label in [(True, "with_sltp"), (False, "no_sltp")]:
            sub = tf_df[tf_df["use_sltp"] == use_sltp]
            if sub.empty or len(sub) < 4:
                continue
            for metric, metric_name in metrics:
                pivot = sub.pivot_table(index="vb_per", columns="vb_mult", values=metric, aggfunc="mean")
                if pivot.empty:
                    continue
                fig, ax = plt.subplots(figsize=(12, 8))
                sns.heatmap(pivot, cmap="RdYlGn", ax=ax, linewidths=0.0)
                ax.set_title(f"Sensex {int(tf)}m — {metric_name} ({label})")
                ax.set_xlabel("Multiplier")
                ax.set_ylabel("Period")
                fname = heatmap_dir / f"heatmap_{int(tf)}m_{label}_{metric}.png"
                fig.tight_layout()
                fig.savefig(fname)
                plt.close(fig)
                saved.append(fname)
    return saved


def main() -> int:
    df = load_corrected()
    print(f"Loaded {len(df)} corrected rows")

    excel_path = generate_excel(df)
    print(f"Saved Excel: {excel_path}")

    heatmap_paths = generate_heatmaps(df)
    print(f"Saved {len(heatmap_paths)} heatmaps to optimizer/output/heatmaps_corrected/")

    ranked = render_final_table(df, n=100)
    ranked.to_csv(OUTPUT_DIR / "final_ranked_table_corrected.csv", index=False)

    best = df.iloc[0]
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

    print("\n=== FINAL RECOMMENDATION ===")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
