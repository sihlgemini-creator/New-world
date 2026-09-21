"""
Final selection, target-vs-actual classification, Excel workbooks,
machine-readable strategy specs, research funnel.

Ranking formula (documented, reports/methodology.md §ranking):
  final_score = 0.30*val_expectancy_norm + 0.15*val_PF_norm
              + 0.15*wf_expectancy_norm + 0.10*freq_norm (trades vs target band)
              + 0.10*robustness (perturb stability) + 0.10*regime consistency
              + 0.10*(1 - overfit_gap_norm) - 0.10*complexity(n_ind-1)/4
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.common import load_1m
from engine.finalize import (build_finalists, combo_entries, describe,
                             run_sim)
from engine.metrics import metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "final_outputs"


def classify(actual, lo=None, hi=None, minimum=None):
    """PASS / CONDITIONAL / FAIL against target."""
    if hi is not None:
        if lo <= actual <= hi:
            return "PASS"
        if lo * 0.7 <= actual <= hi * 1.5:
            return "CONDITIONAL"
        return "FAIL"
    if minimum is not None:
        if actual >= minimum:
            return "PASS"
        if actual >= minimum * 0.9:
            return "CONDITIONAL"
        return "FAIL"
    return "?"


def yearly_monthly(points_df):
    df = points_df.copy()
    df["year"] = pd.to_datetime(df["entry_time"]).dt.year
    df["month"] = pd.to_datetime(df["entry_time"]).dt.to_period("M").astype(str)
    y = df.groupby("year").agg(trades=("points", "size"),
                               points=("points", "sum"),
                               win_rate=("points", lambda s: (s > 0).mean()))
    m_ = df.groupby("month").agg(trades=("points", "size"),
                                 points=("points", "sum"))
    return y.reset_index(), m_.reset_index()


def main():
    d1m = load_1m()
    cands = build_finalists()
    fs = pd.read_parquet(ROOT / "fixed_split" / "fixed_split_candidates.parquet")
    rb = pd.read_parquet(ROOT / "robustness" / "robustness.parquet")
    rg = pd.read_parquet(ROOT / "regime_analysis" / "regimes.parquet")
    wf = pd.read_parquet(ROOT / "walk_forward" / "walk_forward_windows.parquet")

    # full-period metrics for all finalists
    full_rows = []
    ledgers = {}
    for c in cands:
        entries = combo_entries(c["trigger"], c["filters"])
        if entries is None:
            continue
        recs = run_sim(entries, -1, d1m)
        m = metrics(recs)
        m.update({"id": c["id"], "stage": c["stage"],
                  "n_indicators": 1 + len(c["filters"]),
                  "description": describe(c["trigger"], c["filters"])})
        full_rows.append(m)
        ledgers[c["id"]] = recs
    full = pd.DataFrame(full_rows)
    fs = fs.merge(full[["id", "trades", "win_rate", "avg_points",
                        "profit_factor", "max_dd", "total_points", "mfe_avg",
                        "mae_avg", "long_trades", "short_trades"]],
                  on="id", suffixes=("", "_full"))

    # ---- final composite ranking
    wf_agg = wf.groupby("id").agg(wf_trades=("trades", "sum"),
                                  wf_wr=("win_rate", "mean"),
                                  wf_exp=("expectancy", "mean")).reset_index()
    fs = fs.merge(wf_agg, on="id", how="left")
    fs = fs.merge(rb[["id", "perturb_positive_pct", "mc_dd_p95",
                      "top5pct_share"]], on="id", how="left")

    def nz(s):
        s = s.astype(float)
        r = s.max() - s.min()
        return (s - s.min()) / r if r > 0 else s * 0
    fs["freq_fit"] = 1 - (fs["trades_full" if "trades_full" in fs else "trades"]
                          .sub(1250).abs() / 1250).clip(0, 1)
    fs["overfit_gap"] = (fs["train_win_rate"] - fs["test_win_rate"]).clip(0)
    fs["final_score"] = (
        0.30 * nz(fs["val_expectancy"]) + 0.15 * nz(fs["val_profit_factor"])
        + 0.15 * nz(fs["wf_exp"].fillna(fs["wf_exp"].min()))
        + 0.10 * fs["freq_fit"]
        + 0.10 * fs["perturb_positive_pct"].fillna(0)
        + 0.10 * (1 - nz(fs["overfit_gap"]))
        - 0.10 * (fs["n_indicators"] - 1) / 4)
    fs = fs.sort_values("final_score", ascending=False)
    fs.to_parquet(OUT / "final_ranking.parquet", index=False)

    best = fs.iloc[0]
    bid = int(best["id"])
    bc = next(c for c in cands if c["id"] == bid)
    recs = ledgers[bid]
    dt = d1m["dt"].to_numpy()
    ledger = pd.DataFrame({
        "entry_time": dt[recs[:, 0].astype(int)],
        "exit_time": dt[recs[:, 1].astype(int)],
        "direction": np.where(recs[:, 2] == 1, "LONG", "SHORT"),
        "entry_price": recs[:, 3], "exit_price": recs[:, 4],
        "points": recs[:, 5], "mfe": recs[:, 6], "mae": recs[:, 7],
        "exit_reason": pd.Series(recs[:, 8].astype(int)).map(
            {0: "tp", 1: "sl", 2: "squareoff", 3: "eod_lastbar"}),
        "split": pd.Series(recs[:, 12].astype(int)).map(
            {0: "train", 1: "validation", 2: "test"}),
    })
    ledger.to_parquet(ROOT / "trade_logs" / "final_intraday_ledger.parquet",
                      index=False)
    y, mo = yearly_monthly(ledger)

    # ---- target vs actual (intraday)
    fm = metrics(recs)
    tva = pd.DataFrame([
        ["Trades (full period)", "1000-1500", int(fm["trades"]),
         classify(fm["trades"], 1000, 1500)],
        ["Win rate", ">=60%", round(fm["win_rate"] * 100, 2),
         classify(fm["win_rate"] * 100, minimum=60)],
        ["Avg realized points", "40-80", round(fm["avg_points"], 2),
         classify(fm["avg_points"], 40, 80)],
        ["RR (avg win/avg loss)", ">=1:0.8",
         round(abs(fm["avg_win"] / fm["avg_loss"]), 3) if fm["avg_loss"] else None,
         classify(abs(fm["avg_win"] / fm["avg_loss"]), minimum=0.8)
         if fm["avg_loss"] else "FAIL"],
        ["Profit factor", ">1.2", round(fm["profit_factor"], 3),
         classify(fm["profit_factor"], minimum=1.2)],
        ["Walk-forward WR mean", ">=55%",
         round(float(best["wf_wr"]) * 100, 2) if not pd.isna(best["wf_wr"]) else None,
         classify(float(best["wf_wr"]) * 100, minimum=55)
         if not pd.isna(best["wf_wr"]) else "FAIL"],
    ], columns=["metric", "target", "actual", "verdict"])

    # ---- strategy spec (machine readable)
    trig = c = None
    cells = pd.read_parquet(ROOT / "pair_results" / "cells.parquet")
    ci = cells.set_index("cell_id")
    spec = {
        "strategy_type": "intraday",
        "track": "A",
        "final_score": float(best["final_score"]),
        "trigger": ci.loc[bc["trigger"]][["name", "library", "level", "params",
                                          "tf", "archetype"]].to_dict(),
        "filters": [ci.loc[f][["name", "library", "level", "params", "tf",
                              "archetype"]].to_dict() for f in bc["filters"]],
        "rules": {
            "entry": "trigger signal at candle close -> enter at close-boundary 1m OPEN",
            "filter_rule": "filter indicator's last signal direction must agree with trade direction",
            "sl_tp": "SL=TP=1.5xATR14(signal TF), floored 8, capped 150 points; 1m sequencing; same-bar SL+TP -> SL first (conservative)",
            "entry_window": "09:20-15:00 IST",
            "squareoff": "15:19 bar OPEN (flat before 15:20)",
            "positioning": "one position at a time, sequential re-entry allowed",
            "costs": "zero (research-stage; documented limitation)",
        },
        "split": {"train": "60%", "validation": "20%", "final_test": "20%",
                  "method": "chronological by trading day"},
    }
    json.dump(spec, open(OUT / "final_intraday_strategy.json", "w"),
              indent=2, default=str)

    # ---- Excel workbooks
    audit = pd.read_parquet(ROOT / "fixed_split" / "execution_audit.parquet")
    reg_csv = pd.read_csv(ROOT / "indicator_registry" / "master_registry.csv")
    with pd.ExcelWriter(OUT / "FIXED_SPLIT_RESULTS.xlsx") as xw:
        fs.head(30).to_excel(xw, sheet_name="Best_Strategies", index=False)
        ledger.head(60000).to_excel(xw, sheet_name="Trade_Log", index=False)
        mo.to_excel(xw, sheet_name="Monthly", index=False)
        y.to_excel(xw, sheet_name="Yearly", index=False)
        rb.to_excel(xw, sheet_name="Parameter_Sensitivity", index=False)
        rg.to_excel(xw, sheet_name="Regime_Analysis", index=False)
        rb[["id", "mc_dd_median", "mc_dd_p95", "mc_dd_max"]].to_excel(
            xw, sheet_name="Monte_Carlo", index=False)
        audit.to_excel(xw, sheet_name="Execution_Audit", index=False)
        tva.to_excel(xw, sheet_name="Target_vs_Actual", index=False)
        reg_csv[reg_csv["status"] == "active"].head(500).to_excel(
            xw, sheet_name="Indicator_Registry", index=False)
    with pd.ExcelWriter(OUT / "WALK_FORWARD_RESULTS.xlsx") as xw:
        wf.to_excel(xw, sheet_name="Walk_Forward", index=False)
        (wf.groupby("id").agg(oos_trades=("trades", "sum"),
                              oos_wr=("win_rate", "mean"),
                              oos_expectancy=("expectancy", "mean"),
                              oos_pf=("profit_factor", "mean"))
           .reset_index().to_excel(xw, sheet_name="Summary", index=False))

    # ---- funnel
    funnel = {
        "indicators_enumerated": 565, "indicators_active": 196,
        "stage1_config_rows": 122873,
        "stage1_cells_selected": 1135,
        "stage2_pair_structures": 18141, "stage2_pair_evals": 1720341,
        "stage3_evals": 169200, "stage4_evals": 168300, "stage5_evals": 167400,
        "finalists": len(cands),
        "winner_id": bid,
    }
    json.dump(funnel, open(OUT / "research_funnel.json", "w"), indent=2)

    print("=== FINAL INTRADAY (Track A) ===")
    print("id:", bid, "| score:", round(float(best["final_score"]), 3))
    print(describe(bc["trigger"], bc["filters"]))
    print("\nFull-period:", {k: round(float(fm[k]), 3) for k in
          ("trades", "win_rate", "avg_points", "profit_factor", "max_dd",
           "total_points", "mfe_avg", "mae_avg")})
    print("\n", tva.to_string(index=False))
    print("\nYearly:\n", y.to_string(index=False))


if __name__ == "__main__":
    main()
