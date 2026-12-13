"""08 - Directional vs non-directional day classification (Section 10)."""
import logging
import numpy as np
import pandas as pd

from config import OUTPUT_DIR, LOG_DIR, DIR_ABS_MOVE_PCT, DIR_EFFICIENCY, RV_HIGH_PCT, RV_LOW_PCT

log = logging.getLogger("dir")


def classify(r):
    move = abs(r["NIFTY Open-Close Change %"])
    rng = r["NIFTY Range %"]
    eff = r["Directional Efficiency"]
    if rng >= RV_HIGH_PCT and eff < DIR_EFFICIENCY:
        return "HIGH-VOL WHIPSAW"
    if rng <= RV_LOW_PCT:
        return "LOW-VOL COMPRESSION"
    if move >= DIR_ABS_MOVE_PCT and eff >= DIR_EFFICIENCY:
        return "STRONG BULLISH" if r["NIFTY Open-Close Change %"] > 0 else "STRONG BEARISH"
    return "SIDEWAYS"


def run_directional(days):
    d = days.copy()
    d["Directional Class"] = d.apply(classify, axis=1)
    d.to_csv(OUTPUT_DIR / "daily_with_directional.csv", index=False)
    comp = d.groupby("Directional Class").agg(
        Days=("Date", "count"),
        Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Median_Max_Decay_Pct=("Max Decay %", "median"),
        P10_Decay=("Max Decay %", lambda v: (v >= 10).mean() * 100),
        P20_Decay=("Max Decay %", lambda v: (v >= 20).mean() * 100),
        Avg_Max_Expansion_Pct=("Max Expansion %", "mean"),
        P10_Expansion=("Max Expansion %", lambda v: (v >= 10).mean() * 100),
        Avg_Close_Change_Pct=("Net Change %", "mean"),
    ).reset_index()
    comp.to_csv(OUTPUT_DIR / "directional_comparison.csv", index=False)

    # correlation: underlying movement vs straddle behaviour
    corr = {
        "corr_nifty_range_vs_max_decay": d["NIFTY Range"].corr(d["Max Decay %"]),
        "corr_nifty_range_vs_max_expansion": d["NIFTY Range"].corr(d["Max Expansion %"]),
        "corr_abs_oc_vs_max_decay": d["NIFTY Open-Close Change %"].abs().corr(d["Max Decay %"]),
        "corr_efficiency_vs_max_decay": d["Directional Efficiency"].corr(d["Max Decay %"]),
    }
    pd.DataFrame([corr]).to_csv(OUTPUT_DIR / "underlying_correlations.csv", index=False)
    log.info("directional done")
    return d, comp, corr


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, filename=LOG_DIR / "08_dir.log", filemode="w")
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    run_directional(days)
