"""
Recompute final results from the saved Optuna studies using corrected OOS
filters. This avoids re-running the 45-minute optimization search.

The original run applied a hard 150-trade minimum to each 70/15/15 slice,
which was too strict. Here we scale the trade threshold by slice length and
rank by combined OOS (val+test) performance.
"""

from __future__ import annotations

import json
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

from optimizer.metrics import compute_metrics
from optimizer.optimizer import (
    OptConfig,
    TIMEFRAMES,
    _init_worker,
    _min_trades_for_slice,
    _monte_carlo,
    _run_backtest_slice,
    _top_params_from_study,
    _walk_forward_analysis,
)
from optimizer.reporting import (
    export_excel,
    export_full_csv,
    final_recommendation,
    generate_heatmaps,
    generate_sl_tp_heatmaps,
    mode_comparison,
    prepare_timeframe_summary,
    render_final_table,
    top_n_table,
)


def recompute_timeframe(tf: int, config: OptConfig) -> dict:
    """Recompute one timeframe from its saved Optuna study."""
    _init_worker(tf, config)
    import optimizer.optimizer as _opt
    n = len(_opt._worker_df)

    train_end = int(n * config.train_frac)
    val_end = train_end + int(n * config.val_frac)

    study_path = config.output_dir / "studies" / f"study_{tf}m.pkl"
    if not study_path.exists():
        raise FileNotFoundError(study_path)
    with open(study_path, "rb") as f:
        study = pickle.load(f)

    records = []
    for trial in study.trials:
        if trial.state != 1:  # COMPLETE
            continue
        params = trial.params
        params_full = {
            "vb_per": int(params["vb_per"]),
            "vb_mult": float(params["vb_mult"]),
            "use_sltp": params["use_sltp"],
            "qty_pct": int(params["qty_pct"]),
            "sl_pct": float(params.get("sl_pct", 0.0)),
            "tp_pct": float(params.get("tp_pct", 0.0)),
        }
        row = {"tf": tf, "trial": trial.number}
        row.update(params_full)

        for label, (s, e) in [
            ("train", (0, train_end)),
            ("val", (train_end, val_end)),
            ("test", (val_end, n)),
        ]:
            trades, equity, _ = _run_backtest_slice(s, e, params_full, config)
            df_slice = _opt._worker_df.iloc[s:e].reset_index(drop=True)
            metrics = compute_metrics(
                trades, equity, df_slice["Datetime"], config.initial_capital,
                min_trades=_min_trades_for_slice(s, e, n),
            )
            for mkey, mval in metrics.items():
                if mkey == "filters":
                    continue
                row[f"{label}_{mkey}"] = mval

        # Combined OOS
        trades_oos, equity_oos, _ = _run_backtest_slice(train_end, n, params_full, config)
        df_oos = _opt._worker_df.iloc[train_end:n].reset_index(drop=True)
        metrics_oos = compute_metrics(
            trades_oos, equity_oos, df_oos["Datetime"], config.initial_capital,
            min_trades=_min_trades_for_slice(train_end, n, n),
        )
        for mkey, mval in metrics_oos.items():
            if mkey == "filters":
                continue
            row[f"oos_{mkey}"] = mval

        records.append(row)

    results_df = pd.DataFrame(records)
    if not results_df.empty and "oos_score" in results_df.columns:
        results_df = results_df.sort_values("oos_score", ascending=False).reset_index(drop=True)

    wfo_results = _walk_forward_analysis(study, config)
    top_params = _top_params_from_study(study, config.top_n)
    mc_results = []
    for params in top_params:
        mc = _monte_carlo(params, val_end, n, config)
        mc["tf"] = tf
        mc.update(params)
        mc_results.append(mc)
    mc_df = pd.DataFrame(mc_results)

    return {
        "tf": tf,
        "study": study,
        "results_df": results_df,
        "wfo_results": wfo_results,
        "mc_df": mc_df,
        "train_end": train_end,
        "val_end": val_end,
    }


def main() -> int:
    config = OptConfig()
    n_workers = min(len(TIMEFRAMES), config.n_jobs_timeframes or 4)

    results = {}
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(recompute_timeframe, tf, config): tf for tf in TIMEFRAMES}
            for future in as_completed(futures):
                tf = futures[future]
                try:
                    results[tf] = future.result()
                    print(f"[DONE] {tf}m recomputed")
                except Exception as exc:
                    print(f"[ERROR] {tf}m failed: {exc}")
    else:
        for tf in TIMEFRAMES:
            results[tf] = recompute_timeframe(tf, config)
            print(f"[DONE] {tf}m recomputed")

    summaries = {tf: prepare_timeframe_summary(r["results_df"]) for tf, r in results.items()}
    wfo_summaries = {tf: r["wfo_results"] for tf, r in results.items()}
    mc_summaries = {tf: r["mc_df"] for tf, r in results.items()}

    csv_path = export_full_csv(summaries, config.output_dir / "results_all_timeframes.csv")
    print(f"Saved CSV: {csv_path}")

    top_global = top_n_table(summaries, n=config.top_n)
    mode_df = mode_comparison(summaries)
    excel_path = export_excel(
        summaries, wfo_summaries, mc_summaries, mode_df, top_global,
        config.output_dir / "vb_optimization.xlsx",
    )
    print(f"Saved Excel: {excel_path}")

    heatmap_dir = config.output_dir / "heatmaps"
    generated = generate_heatmaps(summaries, heatmap_dir, metric="oos_score")
    generated += generate_heatmaps(summaries, heatmap_dir, metric="oos_net_profit")
    generated += generate_sl_tp_heatmaps(summaries, heatmap_dir, metric="oos_score")
    print(f"Saved {len(generated)} heatmaps")

    final_table = render_final_table(summaries)
    final_table.to_csv(config.output_dir / "final_ranked_table.csv", index=False)

    recommendation = final_recommendation(summaries, mc_summaries, config)
    with open(config.output_dir / "final_recommendation.json", "w") as f:
        json.dump({
            "best_timeframe": recommendation["best_timeframe"],
            "best_params": recommendation["best_params"],
            "expected_metrics": recommendation["expected_metrics"],
        }, f, indent=2, default=str)

    print("\n=== FINAL RECOMMENDATION ===")
    print(f"Best Timeframe: {recommendation['best_timeframe']}m")
    print(f"Best Params: {recommendation['best_params']}")
    print(f"Expected Metrics: {recommendation['expected_metrics']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
