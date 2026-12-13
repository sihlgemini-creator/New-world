"""05 - Daily straddle behaviour analytics.

Reads fixed straddle parquet per day + expiry calendar + spot; produces
output/daily_summary.csv with all Section-5 statistics and underlying stats.
"""
import logging
import numpy as np
import pandas as pd

from config import CACHE_DIR, OUTPUT_DIR, LOG_DIR, YEARS
from importlib import import_module

cal_mod = import_module("03_expiry_calendar")

log = logging.getLogger("daily")


def first_time_at_or_after(idx, hhmm):
    """Return first index entry >= hhmm, else None."""
    cand = idx[idx >= hhmm]
    return cand[0] if len(cand) else None


def day_stats(date, s: pd.DataFrame, cal_row, spot_source):
    o = s["open"].iloc[0]
    c = s["close"].iloc[-1]
    hi = s["high"].max()
    lo = s["low"].min()
    t_hi = s["high"].idxmax()
    t_lo = s["low"].idxmin()

    max_exp = hi - o
    max_dec = o - lo
    rets = s["close"] / o - 1
    max_dd = (s["close"].cummax() - s["close"]).max()
    max_rec = (s["close"] - s["close"].cummin()).max()

    def t_to(pct, sign):
        thr = o * (1 + sign * pct / 100)
        if sign < 0:
            hit = s["low"] <= thr
        else:
            hit = s["high"] >= thr
        return hit.idxmax() if hit.any() else None

    spot = s["spot"].dropna()
    s_o = spot.iloc[0]
    s_c = spot.iloc[-1]
    s_hi = spot.max()
    s_lo = spot.min()
    rng = s_hi - s_lo
    direction = np.sign(s_c - s_o)
    max_fav = (s_hi - s_o) if direction >= 0 else (s_o - s_lo)
    max_adv = (s_o - s_lo) if direction >= 0 else (s_hi - s_o)
    eff = abs(s_c - s_o) / rng if rng > 0 else np.nan

    # reversals: sign changes in close-to-close premium change
    chg = s["close"].diff().dropna()
    rev = int((np.sign(chg) * np.sign(chg.shift(1)) < 0).sum())

    return {
        "Date": date, "Year": date.year, "Weekday": date.day_name(),
        "Spot Source": spot_source,
        "Opening NIFTY": s_o, "Opening ATM Strike": int(s["strike"].iloc[0]),
        "Opening CE Premium": np.nan, "Opening PE Premium": np.nan,
        "Opening Straddle": o,
        "Max Straddle": hi, "Min Straddle": lo, "Closing Straddle": c,
        "Time of Max": t_hi, "Time of Min": t_lo,
        "Max Expansion": max_exp, "Max Decay": max_dec,
        "Max Expansion %": max_exp / o * 100, "Max Decay %": max_dec / o * 100,
        "Net Change": c - o, "Net Change %": (c / o - 1) * 100,
        "Max Drawdown From Peak": max_dd, "Max Recovery From Low": max_rec,
        "T-5%Decay": t_to(5, -1), "T-10%Decay": t_to(10, -1),
        "T-15%Decay": t_to(15, -1), "T-5%Expansion": t_to(5, 1),
        "T-10%Expansion": t_to(10, 1),
        "Reversals": rev,
        "NIFTY Open": s_o, "NIFTY High": s_hi, "NIFTY Low": s_lo,
        "NIFTY Close": s_c, "NIFTY Range": rng,
        "NIFTY Range %": rng / s_o * 100,
        "NIFTY Open-Close Change %": (s_c / s_o - 1) * 100,
        "Max Favourable Move": max_fav, "Max Adverse Move": max_adv,
        "Directional Efficiency": eff,
        # calendar
        "Nearest Expiry": cal_row["Nearest Expiry"], "Expiry Type": cal_row["Expiry Type"],
        "Is Expiry Day": cal_row["Is Expiry Day"],
        "Is Monthly Expiry": cal_row["Is Monthly Expiry"],
        "Days To Expiry": cal_row["Days To Expiry"],
        "Expiry Regime": cal_row["Expiry Regime"],
        "Is Day Before Expiry": cal_row["Is Day Before Expiry"],
        "Is First Day After Expiry": cal_row["Is First Day After Expiry"],
    }


def run_daily():
    cal = pd.read_csv(OUTPUT_DIR / "expiry_calendar.csv", parse_dates=["Date"])
    cal = cal.set_index("Date")
    meta = pd.read_csv(OUTPUT_DIR / "straddle_build_meta.csv", parse_dates=["date"])
    meta = meta.set_index("date")
    rows = []
    for p in sorted(CACHE_DIR.glob("straddle_fixed_*.parquet")):
        date = pd.Timestamp(p.stem[15:])
        if date.year not in YEARS:
            continue
        try:
            s = pd.read_parquet(p)
            cr = cal.loc[date]
            ms = meta.loc[date]
            rows.append(day_stats(date, s, cr, ms["spot_source"]))
        except Exception:
            log.exception("daily stats failed %s", date)
    df = pd.DataFrame(rows).sort_values("Date")
    df.to_csv(OUTPUT_DIR / "daily_summary.csv", index=False)
    log.info("daily summary: %d days", len(df))
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, filename=LOG_DIR / "05_daily.log", filemode="w")
    run_daily()
