"""03 - Expiry calendar engine built from observed contract expiries in the data.

For every trading date (from cached days) determine nearest expiry, expiry type,
days-to-expiry, regime (Thursday/Tuesday/monthly/holiday-adjusted) and flags.
Writes output/expiry_calendar.csv
"""
import logging
import pandas as pd
import numpy as np

from config import CACHE_DIR, OUTPUT_DIR, TUESDAY_REGIME_START, STRIKE_INTERVAL, YEARS

log = logging.getLogger("expiry")


def load_all_expiries():
    exps = set()
    for p in sorted(CACHE_DIR.glob("day_*.parquet")):
        df = pd.read_parquet(p, columns=["expiry"])
        exps.update(df["expiry"].dropna().unique())
    return pd.DatetimeIndex(sorted(exps))


def monthlies(expiries):
    """Last expiry of each month = monthly expiry."""
    s = pd.Series(expiries, index=expiries)
    return set(s.groupby(s.index.to_period("M")).max())


def build_calendar():
    expiries = load_all_expiries()
    monthly = monthlies(expiries)
    tuesday_start = pd.Timestamp(TUESDAY_REGIME_START)

    days = pd.DatetimeIndex(sorted(
        pd.Timestamp(p.stem[4:]) for p in CACHE_DIR.glob("day_*.parquet")
        if pd.Timestamp(p.stem[4:]).year in YEARS))

    rows = []
    exp_arr = np.array(expiries.values)
    expiry_set = set(expiries)
    prev_exp = None
    for d in days:
        future = expiries[expiries >= d]  # contracts alive today (incl. same-day expiry)
        past = expiries[expiries <= d]
        nearest = future.min() if len(future) else pd.NaT
        prev_e = past.max() if len(past) else pd.NaT
        next_e = future[1] if len(future) > 1 else pd.NaT

        is_expiry = d in expiry_set
        is_monthly = bool(d in monthly)
        if is_expiry:
            dtype = "MONTHLY" if is_monthly else "WEEKLY"
        elif nearest is pd.NaT:
            dtype = "NONE"
        else:
            dtype = "MONTHLY" if nearest in monthly else "WEEKLY"
        days_to = (nearest - d).days if nearest is not pd.NaT else np.nan

        # regime: historical NIFTY weekly expiries were Thursday until Sep-2025,
        # then Tuesday. Flag anything else as holiday-adjusted / anomalous.
        if d < tuesday_start:
            expected_dow = 3  # Thursday
            regime = "THURSDAY"
        else:
            expected_dow = 1  # Tuesday
            regime = "TUESDAY"
        if is_expiry:
            if is_monthly:
                regime = "MONTHLY"
            elif d.dayofweek != expected_dow:
                regime = "HOLIDAY_ADJUSTED"
        rows.append({
            "Date": d, "Nearest Expiry": nearest, "Expiry Type": dtype,
            "Is Expiry Day": is_expiry, "Is Monthly Expiry": is_monthly,
            "Days To Expiry": days_to, "Previous Expiry": prev_e,
            "Next Expiry": next_e, "Expiry Regime": regime,
            "Is Day Before Expiry": (nearest - d).days == 1 if nearest is not pd.NaT else False,
            "Is First Day After Expiry": (d - prev_e).days == 1 if prev_e is not pd.NaT else False,
        })
    cal = pd.DataFrame(rows)
    cal.to_csv(OUTPUT_DIR / "expiry_calendar.csv", index=False)
    log.info("calendar built: %d days, %d expiries", len(cal), len(expiries))
    return cal


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_calendar()
