"""07 - Time-based checkpoints, expiry-day research, opening premium buckets."""
import logging
import numpy as np
import pandas as pd

from config import CACHE_DIR, OUTPUT_DIR, LOG_DIR, CHECKPOINTS, PREMIUM_BUCKETS, YEARS

log = logging.getLogger("expiry7")


def pct_stats(g, o):
    """summary stats of a series of pct-decay-from-open values."""
    v = g.dropna()
    if len(v) == 0:
        return {"N": 0}
    return {
        "N": len(v), "Avg": v.mean(), "Median": v.median(),
        "P10": v.quantile(0.1), "P25": v.quantile(0.25),
        "P75": v.quantile(0.75), "P90": v.quantile(0.9),
        "Pct Profitable (above open)": (v > 0).mean() * 100,
        "Pct Expanded (>0%)": (v > 0).mean() * 100,
    }


def run_time_based(days):
    rows = []
    for p in sorted(CACHE_DIR.glob("straddle_fixed_*.parquet")):
        date = pd.Timestamp(p.stem[15:])
        if date.year not in YEARS:
            continue
        s = pd.read_parquet(p)
        o = s["open"].iloc[0]
        cr = days[days["Date"] == date]
        if len(cr) == 0:
            continue
        cr = cr.iloc[0]
        for cp in CHECKPOINTS:
            cand = s.index[s.index >= cp]
            if len(cand) == 0:
                continue
            prem = s.loc[cand[0], "close"]
            rows.append({"Date": date, "Checkpoint": cp, "Premium": prem,
                         "Pct From Open": (prem / o - 1) * 100,
                         "Group": "ALL"})
            grp = "EXPIRY" if cr["Is Expiry Day"] else "NON-EXPIRY"
            rows.append({"Date": date, "Checkpoint": cp, "Premium": prem,
                         "Pct From Open": (prem / o - 1) * 100, "Group": grp})
            if cr["Is Monthly Expiry"]:
                g2 = "MONTHLY_EXPIRY"
            elif cr["Is Expiry Day"]:
                g2 = "WEEKLY_EXPIRY"
            elif cr["Is Day Before Expiry"]:
                g2 = "DAY_BEFORE_EXPIRY"
            elif cr["Is First Day After Expiry"]:
                g2 = "DAY_AFTER_EXPIRY"
            else:
                g2 = "MID_CYCLE"
            rows.append({"Date": date, "Checkpoint": cp, "Premium": prem,
                         "Pct From Open": (prem / o - 1) * 100, "Group": g2})
    tb = pd.DataFrame(rows)
    tb.to_csv(OUTPUT_DIR / "time_based_long.csv", index=False)

    summ = (tb.groupby(["Group", "Checkpoint"])["Pct From Open"]
            .apply(lambda v: pd.Series(pct_stats(v, None)))
            .reset_index())
    summ.to_csv(OUTPUT_DIR / "time_based_summary.csv", index=False)
    return tb, summ


def run_expiry_research(days):
    ex = days[days["Is Expiry Day"]].copy()
    ex.to_csv(OUTPUT_DIR / "expiry_day_summary.csv", index=False)
    comp = ex.groupby("Expiry Regime").agg(
        Days=("Date", "count"),
        Avg_Opening=("Opening Straddle", "mean"),
        Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Median_Max_Decay_Pct=("Max Decay %", "median"),
        Avg_Close_Decay_Pct=("Net Change %", "mean"),
        Avg_NIFTY_Range=("NIFTY Range", "mean"),
    ).reset_index()
    comp.to_csv(OUTPUT_DIR / "expiry_regime_comparison.csv", index=False)
    return ex, comp


def run_buckets(days):
    b = days.copy()
    b["Bucket"] = pd.cut(b["Opening Straddle"], bins=PREMIUM_BUCKETS, right=False)
    rows = []
    for (kind, g0) in [("ALL", b), ("NON-EXPIRY", b[~b["Is Expiry Day"]]),
                       ("EXPIRY", b[b["Is Expiry Day"]])]:
        for bucket, g in g0.groupby("Bucket", observed=True):
            if len(g) < 5:
                continue
            def prob(col, thr):
                return (g[col] >= thr).mean() * 100
            def probd(col, thr):
                return (g[col] <= -thr).mean() * 100
            rows.append({
                "Group": kind, "Bucket": str(bucket), "Days": len(g),
                "Avg Opening Premium": g["Opening Straddle"].mean(),
                "Avg Max Decay %": g["Max Decay %"].mean(),
                "Median Max Decay %": g["Max Decay %"].median(),
                "Avg Closing Decay %": -g["Net Change %"].mean(),
                "P(5% decay)": prob("Max Decay %", 5), "P(10% decay)": prob("Max Decay %", 10),
                "P(15% decay)": prob("Max Decay %", 15), "P(20% decay)": prob("Max Decay %", 20),
                "P(10% expansion)": prob("Max Expansion %", 10),
                "P(20% expansion)": prob("Max Expansion %", 20),
                "Avg NIFTY Range": g["NIFTY Range"].mean(),
                "Avg Time To Max Decay": _avg_time(g["Time of Min"]),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "premium_buckets.csv", index=False)
    return out


def _avg_time(times):
    mins = []
    for t in times.dropna():
        h, m = str(t).split(":")[:2]
        mins.append(int(h) * 60 + int(m))
    if not mins:
        return None
    avg = int(np.mean(mins))
    return f"{avg // 60:02d}:{avg % 60:02d}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, filename=LOG_DIR / "07_expiry.log", filemode="w")
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    run_time_based(days)
    run_expiry_research(days)
    run_buckets(days)
