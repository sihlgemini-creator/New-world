"""
Run Monte Carlo robustness tests on the corrected top-20 global parameter sets.
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

from optimizer.optimizer import OptConfig, _init_worker, _min_trades_for_slice, _monte_carlo

OUTPUT_DIR = Path("optimizer/output")


def main() -> int:
    config = OptConfig()
    df = pd.read_csv(OUTPUT_DIR / "results_all_timeframes_corrected.csv")
    top20 = df.head(20)

    mc_results = []
    for _, row in top20.iterrows():
        tf = int(row["tf"])
        _init_worker(tf, config)
        import optimizer.optimizer as _opt
        n = len(_opt._worker_df)
        val_end = int(n * (config.train_frac + config.val_frac))

        params = {
            "vb_per": int(row["vb_per"]),
            "vb_mult": float(row["vb_mult"]),
            "use_sltp": bool(row["use_sltp"]),
            "sl_pct": float(row["sl_pct"]),
            "tp_pct": float(row["tp_pct"]),
            "qty_pct": int(row["qty_pct"]),
        }
        mc = _monte_carlo(params, val_end, n, config)
        mc["tf"] = tf
        mc.update(params)
        mc_results.append(mc)

    mc_df = pd.DataFrame(mc_results)
    mc_df.to_csv(OUTPUT_DIR / "monte_carlo_top20_corrected.csv", index=False)

    print("=== MONTE CARLO TOP 20 ===")
    print(mc_df[["tf", "vb_per", "vb_mult", "sl_pct", "tp_pct", "qty_pct",
                  "mc_pf_mean", "mc_winrate_mean", "mc_maxdd_mean",
                  "mc_pass_rate", "robust"]].to_string(index=False))

    # Add MC sheet to Excel
    excel_path = OUTPUT_DIR / "vb_optimization_corrected.xlsx"
    try:
        with pd.ExcelFile(excel_path) as xls:
            existing_sheets = {name: pd.read_excel(xls, sheet_name=name) for name in xls.sheet_names}
        existing_sheets["MonteCarlo_Top20"] = mc_df
        with pd.ExcelWriter(excel_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
            for name, sheet_df in existing_sheets.items():
                sheet_df.to_excel(writer, sheet_name=name, index=False)
        print(f"Updated Excel with Monte Carlo sheet: {excel_path}")
    except Exception as e:
        print(f"Could not update Excel: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
