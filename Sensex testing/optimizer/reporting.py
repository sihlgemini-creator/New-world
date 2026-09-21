"""
Reporting layer: tables, heatmaps, Excel workbook, CSV exports and the final
recommendation summary for the Virat Bharat optimizer.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 7)
plt.rcParams["savefig.dpi"] = 150


def _oos_score(row: pd.Series) -> float:
    """Heuristic out-of-sample score combining validation and test performance."""
    # Prefer stable params: average val and test score, penalise big drop-off
    val = row.get("val_score", 0.0)
    test = row.get("test_score", 0.0)
    return 0.6 * test + 0.4 * val


def prepare_timeframe_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    """Sort by the OOS score produced by the optimizer."""
    if results_df.empty:
        return results_df.copy()
    df = results_df.copy()
    if "oos_score" not in df.columns:
        df["oos_score"] = df.apply(_oos_score, axis=1)
    df = df.sort_values("oos_score", ascending=False).reset_index(drop=True)
    return df


def mode_comparison(results_by_tf: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Compare With-SLTP vs Without-SLTP for each timeframe."""
    rows = []
    for tf, df in results_by_tf.items():
        if df.empty:
            continue
        with_sl = df[df["use_sltp"] == True]
        without_sl = df[df["use_sltp"] == False]

        def best(sub: pd.DataFrame):
            if sub.empty:
                return None
            return sub.loc[sub["oos_score"].idxmax()]

        b_with = best(with_sl)
        b_without = best(without_sl)

        if b_with is None and b_without is None:
            continue

        winner = "WITH_SLTP" if (b_with is not None and (
            b_without is None or b_with["oos_score"] >= b_without["oos_score"]
        )) else "WITHOUT_SLTP"

        row = {
            "tf": tf,
            "winner": winner,
        }
        if b_with is not None:
            row.update({
                "with_net_profit": b_with["test_net_profit"],
                "with_win_rate": b_with["test_win_rate"],
                "with_pf": b_with["test_profit_factor"],
                "with_dd": b_with["test_max_drawdown"],
                "with_sharpe": b_with["test_sharpe_ratio"],
                "with_cagr": b_with["test_cagr"],
                "with_exp": b_with["test_expectancy"],
            })
        if b_without is not None:
            row.update({
                "without_net_profit": b_without["test_net_profit"],
                "without_win_rate": b_without["test_win_rate"],
                "without_pf": b_without["test_profit_factor"],
                "without_dd": b_without["test_max_drawdown"],
                "without_sharpe": b_without["test_sharpe_ratio"],
                "without_cagr": b_without["test_cagr"],
                "without_exp": b_without["test_expectancy"],
            })
        rows.append(row)

    return pd.DataFrame(rows)


def top_n_table(results_by_tf: dict[int, pd.DataFrame], n: int = 20) -> pd.DataFrame:
    """Return the global top-N parameter sets across all timeframes."""
    frames = []
    for tf, df in results_by_tf.items():
        if df.empty:
            continue
        df = df.copy()
        df["rank_in_tf"] = range(1, len(df) + 1)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("oos_score", ascending=False).reset_index(drop=True)
    return combined.head(n)


def generate_heatmaps(
    results_by_tf: dict[int, pd.DataFrame],
    output_dir: Path,
    metric: str = "test_score",
) -> list[Path]:
    """Generate Period-vs-Multiplier heatmaps per timeframe and save PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for tf, df in results_by_tf.items():
        if df.empty:
            continue
        # Separate heatmaps for with/without SLTP
        for use_sltp, label in [(True, "with_sltp"), (False, "no_sltp")]:
            sub = df[df["use_sltp"] == use_sltp].copy()
            if sub.empty or len(sub) < 4:
                continue
            pivot = sub.pivot_table(
                index="vb_per", columns="vb_mult", values=metric, aggfunc="mean"
            )
            if pivot.empty:
                continue
            fig, ax = plt.subplots(figsize=(12, 8))
            sns.heatmap(pivot, cmap="RdYlGn", ax=ax, fmt=".3f", linewidths=0.0)
            ax.set_title(f"Sensex {tf}m — {metric} ({label})")
            ax.set_xlabel("Multiplier")
            ax.set_ylabel("Period")
            fname = output_dir / f"heatmap_{tf}m_{label}_{metric}.png"
            fig.tight_layout()
            fig.savefig(fname)
            plt.close(fig)
            saved.append(fname)
    return saved


def generate_sl_tp_heatmaps(
    results_by_tf: dict[int, pd.DataFrame],
    output_dir: Path,
    metric: str = "test_score",
) -> list[Path]:
    """Generate SL-vs-TP heatmaps for the best Period/Multiplier per timeframe."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for tf, df in results_by_tf.items():
        if df.empty:
            continue
        sltp_df = df[df["use_sltp"] == True].copy()
        if sltp_df.empty:
            continue
        best = sltp_df.sort_values("oos_score", ascending=False).iloc[0]
        per, mult, qty = best["vb_per"], best["vb_mult"], best["qty_pct"]
        sub = sltp_df[
            (sltp_df["vb_per"] == per) &
            (sltp_df["vb_mult"] == mult) &
            (sltp_df["qty_pct"] == qty)
        ]
        if len(sub) < 4:
            continue
        pivot = sub.pivot_table(
            index="sl_pct", columns="tp_pct", values=metric, aggfunc="mean"
        )
        if pivot.empty:
            continue
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(pivot, cmap="RdYlGn", ax=ax, fmt=".3f", linewidths=0.0)
        ax.set_title(f"Sensex {tf}m — SL vs TP ({metric}) | P={per} M={mult} Q={qty}")
        ax.set_xlabel("Take Profit %")
        ax.set_ylabel("Stop Loss %")
        fname = output_dir / f"sltp_heatmap_{tf}m_{metric}.png"
        fig.tight_layout()
        fig.savefig(fname)
        plt.close(fig)
        saved.append(fname)
    return saved


def export_excel(
    results_by_tf: dict[int, pd.DataFrame],
    wfo_by_tf: dict[int, pd.DataFrame],
    mc_by_tf: dict[int, pd.DataFrame],
    mode_df: pd.DataFrame,
    top_global: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Export one workbook with a sheet per timeframe plus summary sheets."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # One sheet per timeframe
        for tf in sorted(results_by_tf.keys()):
            df = results_by_tf[tf]
            if not df.empty:
                df.to_excel(writer, sheet_name=f"TF_{tf}m", index=False)

        # Walk-forward sheets
        for tf in sorted(wfo_by_tf.keys()):
            wfo = wfo_by_tf[tf]
            if not wfo.empty:
                wfo.to_excel(writer, sheet_name=f"WFO_{tf}m", index=False)

        # Monte Carlo sheets
        for tf in sorted(mc_by_tf.keys()):
            mc = mc_by_tf[tf]
            if not mc.empty:
                mc.to_excel(writer, sheet_name=f"MC_{tf}m", index=False)

        mode_df.to_excel(writer, sheet_name="Mode_Comparison", index=False)
        top_global.to_excel(writer, sheet_name="Top_Global", index=False)

        # Summary sheet: best per timeframe
        summary_rows = []
        for tf in sorted(results_by_tf.keys()):
            df = results_by_tf[tf]
            if df.empty:
                continue
            best = df.iloc[0]
            summary_rows.append({
                "TF": tf,
                "Period": best["vb_per"],
                "Multiplier": best["vb_mult"],
                "Use_SLTP": best["use_sltp"],
                "SL_pct": best["sl_pct"],
                "TP_pct": best["tp_pct"],
                "Qty_pct": best["qty_pct"],
                "Trades": best["test_total_trades"],
                "Win_pct": best["test_win_rate"] * 100,
                "PF": best["test_profit_factor"],
                "Sharpe": best["test_sharpe_ratio"],
                "Sortino": best["test_sortino_ratio"],
                "CAGR_pct": best["test_cagr"],
                "MaxDD_pct": best["test_max_drawdown"] * 100,
                "NetProfit": best["test_net_profit"],
                "OOS_Score": best["oos_score"],
            })
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Summary", index=False)

    return output_path


def export_full_csv(results_by_tf: dict[int, pd.DataFrame], output_path: Path) -> Path:
    """Export every tested parameter combination and its metrics to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(results_by_tf.values(), ignore_index=True)
    combined = combined.sort_values(["tf", "oos_score"], ascending=[True, False])
    combined.to_csv(output_path, index=False)
    return output_path


def final_recommendation(
    results_by_tf: dict[int, pd.DataFrame],
    mc_by_tf: dict[int, pd.DataFrame],
    config: Any,
) -> dict[str, Any]:
    """Build the final recommendation block requested by the user."""
    if not results_by_tf:
        return {"error": "No results available"}

    # Best timeframe
    best_per_tf = []
    for tf, df in results_by_tf.items():
        if df.empty:
            continue
        best = df.iloc[0]
        best_per_tf.append((tf, best["oos_score"], best))
    best_per_tf.sort(key=lambda x: x[1], reverse=True)
    best_tf, _, best_row = best_per_tf[0]

    # Robust sets
    robust_rows = []
    for tf, df in results_by_tf.items():
        if df.empty:
            continue
        mc = mc_by_tf.get(tf)
        if mc is None or mc.empty:
            continue
        merged = df.head(20).merge(
            mc[["vb_per", "vb_mult", "use_sltp", "sl_pct", "tp_pct", "qty_pct", "mc_pass_rate", "robust"]],
            on=["vb_per", "vb_mult", "use_sltp", "sl_pct", "tp_pct", "qty_pct"],
            how="left",
        )
        robust_rows.append(merged[merged["robust"] == True])
    robust_df = pd.concat(robust_rows, ignore_index=True) if robust_rows else pd.DataFrame()

    def top_filter(condition: bool, n: int) -> pd.DataFrame:
        rows = []
        for tf, df in results_by_tf.items():
            if df.empty:
                continue
            sub = df[df["use_sltp"] == condition].head(n).copy()
            sub["tf"] = tf
            rows.append(sub)
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    top_with = top_filter(True, 10)
    top_without = top_filter(False, 10)
    top5_per_tf = {tf: df.head(5) for tf, df in results_by_tf.items()}

    return {
        "best_timeframe": best_tf,
        "best_params": {
            "period": int(best_row["vb_per"]),
            "multiplier": float(best_row["vb_mult"]),
            "use_sltp": bool(best_row["use_sltp"]),
            "sl_pct": float(best_row["sl_pct"]),
            "tp_pct": float(best_row["tp_pct"]),
            "qty_pct": int(best_row["qty_pct"]),
        },
        "expected_metrics": {
            "win_rate": float(best_row["test_win_rate"]) * 100,
            "profit_factor": float(best_row["test_profit_factor"]),
            "max_drawdown": float(best_row["test_max_drawdown"]) * 100,
            "cagr": float(best_row["test_cagr"]),
            "sharpe": float(best_row["test_sharpe_ratio"]),
            "sortino": float(best_row["test_sortino_ratio"]),
            "trades": int(best_row["test_total_trades"]),
            "net_profit": float(best_row["test_net_profit"]),
        },
        "top_20_robust": robust_df.head(20),
        "top_10_with_sl": top_with,
        "top_10_without_sl": top_without,
        "top_5_per_tf": top5_per_tf,
    }


def render_final_table(results_by_tf: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Render the requested final table sorted best-to-worst."""
    rows = []
    for tf, df in results_by_tf.items():
        if df.empty:
            continue
        for _, r in df.head(100).iterrows():
            rows.append({
                "TF": tf,
                "Period": r["vb_per"],
                "Multiplier": r["vb_mult"],
                "Use_SLTP": r["use_sltp"],
                "SL": r["sl_pct"],
                "TP": r["tp_pct"],
                "Position_Size": r["qty_pct"],
                "Trades": r["test_total_trades"],
                "Win_pct": r["test_win_rate"] * 100,
                "PF": r["test_profit_factor"],
                "Sharpe": r["test_sharpe_ratio"],
                "Sortino": r["test_sortino_ratio"],
                "CAGR_pct": r["test_cagr"],
                "DD_pct": r["test_max_drawdown"] * 100,
                "NetProfit": r["test_net_profit"],
                "Score": r["oos_score"],
            })
    table = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
    return table
