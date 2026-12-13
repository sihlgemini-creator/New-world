"""06 - Decay & expansion probability analysis (Section 6).

Produces four probability tables (intraday max, closing, before-opposite, after)
for decay and expansion thresholds, with time stats and breakdowns.
"""
import logging
import numpy as np
import pandas as pd

from config import CACHE_DIR, OUTPUT_DIR, LOG_DIR, DECAY_THRESHOLDS, EXPANSION_THRESHOLDS, YEARS

log = logging.getLogger("prob")


def t2m(t):
    """HH:MM -> minutes since midnight; NaT-safe."""
    if pd.isna(t):
        return np.nan
    h, m = str(t).split(":")[:2]
    return int(h) * 60 + int(m)


def run_probabilities():
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    rows_decay, rows_exp = [], []

    # precompute per-day intraday series facts from daily file where possible,
    # but thresholds "before opposite" need intraday series -> iterate parquet
    for p in sorted(CACHE_DIR.glob("straddle_fixed_*.parquet")):
        date = pd.Timestamp(p.stem[15:])
        if date.year not in YEARS:
            continue
        s = pd.read_parquet(p)
        o = s["open"].iloc[0]
        for pct in sorted(set(DECAY_THRESHOLDS + EXPANSION_THRESHOLDS)):
            thr_d = o * (1 - pct / 100)
            thr_e = o * (1 + pct / 100)
            hit_d = s["low"] <= thr_d
            hit_e = s["high"] >= thr_e
            first_d = s.index[hit_d][0] if hit_d.any() else None
            first_e = s.index[hit_e][0] if hit_e.any() else None
            rows_decay.append({"Date": date, "Threshold %": pct,
                               "Hit": first_d is not None, "Time": first_d,
                               "Minutes To Hit": t2m(first_d) - t2m(s.index[0]) if first_d else np.nan,
                               "Before Opposite": bool(first_d is not None and (first_e is None or first_d < first_e))})
            rows_exp.append({"Date": date, "Threshold %": pct,
                             "Hit": first_e is not None, "Time": first_e,
                             "Minutes To Hit": t2m(first_e) - t2m(s.index[0]) if first_e else np.nan,
                             "Before Opposite": bool(first_e is not None and (first_d is None or first_e < first_d))})

    dec = pd.DataFrame(rows_decay)
    exp = pd.DataFrame(rows_exp)
    dec.to_csv(OUTPUT_DIR / "decay_hits_per_day.csv", index=False)
    exp.to_csv(OUTPUT_DIR / "expansion_hits_per_day.csv", index=False)

    def summarize(hits, kind):
        out = []
        for pct, g in hits.groupby("Threshold %"):
            hit = g[g["Hit"]]
            out.append({
                "Kind": kind, "Threshold %": pct, "Days Reached": len(hit),
                "Pct of Days": len(hit) / len(g) * 100,
                "Pct Before Opposite": hit["Before Opposite"].mean() * 100 if len(hit) else np.nan,
                "Avg Minutes To Hit": hit["Minutes To Hit"].mean() if len(hit) else np.nan,
                "Median Minutes To Hit": hit["Minutes To Hit"].median() if len(hit) else np.nan,
                "Avg Time To Hit": _avg_time(hit["Time"]) if len(hit) else None,
            })
        return pd.DataFrame(out)

    summ = pd.concat([
        summarize(dec, "Intraday max decay (any time)"),
        summarize(dec[dec["Before Opposite"]], "Decay before max expansion"),
        summarize(exp, "Intraday max expansion (any time)"),
        summarize(exp[exp["Before Opposite"]], "Expansion before max decay"),
    ])
    # closing decay from daily summary
    for pct in sorted(set(DECAY_THRESHOLDS + EXPANSION_THRESHOLDS), reverse=True):
        pass
    close_dec = days.copy()
    summ_rows = []
    for pct in sorted(DECAY_THRESHOLDS, reverse=True):
        n = int((days["Net Change %"] <= -pct).sum())
        summ_rows.append({"Kind": "Closing decay", "Threshold %": pct,
                          "Days Reached": n, "Pct of Days": n / len(days) * 100})
    for pct in sorted(EXPANSION_THRESHOLDS):
        n = int((days["Net Change %"] >= pct).sum())
        summ_rows.append({"Kind": "Closing expansion", "Threshold %": pct,
                          "Days Reached": n, "Pct of Days": n / len(days) * 100})
    summ = pd.concat([summ, pd.DataFrame(summ_rows)], ignore_index=True)
    summ.to_csv(OUTPUT_DIR / "probability_summary.csv", index=False)
    log.info("probabilities done: %d threshold-days", len(dec))
    return summ


def _avg_time(times):
    mins = [t2m(t) for t in times if pd.notna(t)]
    if not mins:
        return None
    avg = int(np.mean(mins))
    return f"{avg // 60:02d}:{avg % 60:02d}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, filename=LOG_DIR / "06_prob.log", filemode="w")
    run_probabilities()
