"""
Entry point for the Virat Bharat multi-timeframe parameter optimization.

Usage:
    python run_optimization.py [--trials N] [--timeframes 1,2,3]

Outputs are written to optimizer/output/:
    * results_all_timeframes.csv  — every tested combination
    * vb_optimization.xlsx      — one sheet per timeframe + summaries
    * heatmaps/                 — PNG heatmaps
    * studies/                  — pickled Optuna studies
    * final_recommendation.json — concise top recommendation
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

from optimizer.optimizer import OptConfig, TIMEFRAMES, run_optimization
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Virat Bharat Sensex optimizer")
    parser.add_argument(
        "--trials", type=int, default=600,
        help="Optuna trials per timeframe (default 600)."
    )
    parser.add_argument(
        "--timeframes", type=str, default=None,
        help="Comma-separated list of timeframes to run (default all)."
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Parallel timeframes to run simultaneously (default CPU count)."
    )
    parser.add_argument(
        "--mc-sims", type=int, default=1000,
        help="Monte Carlo simulations per top parameter set."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--top-n", type=int, default=20,
        help="Number of top parameter sets for Monte Carlo and reporting."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    tfs = TIMEFRAMES
    if args.timeframes:
        tfs = [int(x.strip()) for x in args.timeframes.split(",")]
        from optimizer.optimizer import TIMEFRAMES as _ALL
        # monkey-patch so downstream uses the requested subset
        import optimizer.optimizer as _opt_mod
        _opt_mod.TIMEFRAMES = tfs

    config = OptConfig(
        n_trials=args.trials,
        mc_sims=args.mc_sims,
        random_seed=args.seed,
        top_n=args.top_n,
        n_jobs_timeframes=args.workers,
    )

    print("=" * 70)
    print(" Virat Bharat — Sensex Multi-Timeframe Parameter Optimization")
    print("=" * 70)
    print(f"Timeframes : {tfs}")
    print(f"Trials/TF  : {config.n_trials}")
    print(f"Monte Carlo: {config.mc_sims} sims per top-{config.top_n}")
    print(f"Random seed: {config.random_seed}")
    print(f"Output dir : {config.output_dir.resolve()}")
    print("=" * 70)

    start = time.time()
    outcome = run_optimization(config)
    elapsed = time.time() - start
    print(f"\nOptimization finished in {elapsed/60:.1f} minutes.")

    results = outcome["results"]
    if not results:
        print("No results produced. Check errors above.")
        return 1

    # Prepare summaries per timeframe
    summaries = {}
    wfo_summaries = {}
    mc_summaries = {}
    for tf, res in results.items():
        summaries[tf] = prepare_timeframe_summary(res["results_df"])
        wfo_summaries[tf] = res["wfo_results"]
        mc_summaries[tf] = res["mc_df"]

    # Export CSV
    csv_path = export_full_csv(summaries, config.output_dir / "results_all_timeframes.csv")
    print(f"Saved full results CSV : {csv_path}")

    # Excel
    top_global = top_n_table(summaries, n=config.top_n)
    mode_df = mode_comparison(summaries)
    excel_path = export_excel(
        summaries, wfo_summaries, mc_summaries, mode_df, top_global,
        config.output_dir / "vb_optimization.xlsx",
    )
    print(f"Saved Excel workbook   : {excel_path}")

    # Heatmaps
    heatmap_dir = config.output_dir / "heatmaps"
    generated = generate_heatmaps(summaries, heatmap_dir, metric="test_score")
    generated += generate_heatmaps(summaries, heatmap_dir, metric="test_net_profit")
    generated += generate_sl_tp_heatmaps(summaries, heatmap_dir, metric="test_score")
    print(f"Saved {len(generated)} heatmaps to {heatmap_dir}")

    # Final table
    final_table = render_final_table(summaries)
    final_table.to_csv(config.output_dir / "final_ranked_table.csv", index=False)
    print(f"Saved final ranked table: {config.output_dir / 'final_ranked_table.csv'}")

    # Recommendation
    recommendation = final_recommendation(summaries, mc_summaries, config)
    rec_path = config.output_dir / "final_recommendation.json"
    with open(rec_path, "w") as f:
        json.dump({
            "best_timeframe": recommendation["best_timeframe"],
            "best_params": recommendation["best_params"],
            "expected_metrics": recommendation["expected_metrics"],
        }, f, indent=2, default=str)
    print(f"Saved recommendation   : {rec_path}")

    # Console summary
    print("\n" + "=" * 70)
    print(" FINAL RECOMMENDATION")
    print("=" * 70)
    print(f"Best Timeframe      : {recommendation['best_timeframe']} minute")
    bp = recommendation["best_params"]
    em = recommendation["expected_metrics"]
    print(f"Best Period         : {bp['period']}")
    print(f"Best Multiplier     : {bp['multiplier']}")
    print(f"Position Size       : {bp['qty_pct']}%")
    print(f"Use SL/TP           : {bp['use_sltp']}")
    if bp["use_sltp"]:
        print(f"Stop Loss           : {bp['sl_pct']}%")
        print(f"Take Profit         : {bp['tp_pct']}%")
    print(f"Expected Win Rate     : {em['win_rate']:.2f}%")
    print(f"Expected Profit Factor: {em['profit_factor']:.3f}")
    print(f"Expected Drawdown   : {em['max_drawdown']:.2f}%")
    print(f"Expected CAGR       : {em['cagr']:.2f}%")
    print(f"Expected Sharpe     : {em['sharpe']:.3f}")
    print(f"Expected Sortino    : {em['sortino']:.3f}")
    print(f"Average Trades      : {em['trades']}")
    print(f"Net Profit          : {em['net_profit']:.2f}")
    print("=" * 70)

    print("\nTop 5 parameter sets per timeframe:")
    for tf in sorted(recommendation["top_5_per_tf"].keys()):
        df5 = recommendation["top_5_per_tf"][tf].head(5)
        print(f"\n--- {tf}m ---")
        print(df5[[
            "vb_per", "vb_mult", "use_sltp", "sl_pct", "tp_pct", "qty_pct",
            "test_total_trades", "test_win_rate", "test_profit_factor",
            "test_cagr", "test_max_drawdown", "test_net_profit", "oos_score"
        ]].to_string(index=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
