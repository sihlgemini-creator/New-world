"""04 - ATM straddle builder.

Per trading day (resumable, cached):
  cache/straddle_fixed_DAY.parquet : time, o,h,l,c of fixed 09:15 ATM straddle + spot
  cache/straddle_roll_DAY.parquet  : same for rolling ATM straddle
Spot: real NSE spot for 2024-2026 (from resampled CSV); synthetic put-call
parity spot (median of K + CE - PE across strikes) for other years - flagged.
"""
import logging
import numpy as np
import pandas as pd

from config import CACHE_DIR, SPOT_CSV, SPOT_YEARS, STRIKE_INTERVAL, LOG_DIR, OUTPUT_DIR, YEARS

log = logging.getLogger("straddle")
_SPOT = None


def load_spot():
    global _SPOT
    if _SPOT is None:
        s = pd.read_csv(SPOT_CSV, parse_dates=["Datetime"])
        s["time"] = s["Datetime"].dt.strftime("%H:%M")
        s["date"] = s["Datetime"].dt.normalize()
        _SPOT = s
    return _SPOT


def synthetic_spot(day_df: pd.DataFrame) -> pd.DataFrame:
    """Minute-level synthetic NIFTY from put-call parity: S = K + CE - PE."""
    ce = day_df[day_df.otype == "CE"].set_index(["strike", "time"])["close"]
    pe = day_df[day_df.otype == "PE"].set_index(["strike", "time"])["close"]
    both = pd.concat([ce.rename("ce"), pe.rename("pe")], axis=1, join="inner").dropna()
    both["s"] = both.index.get_level_values(0) + both["ce"] - both["pe"]
    sp = both.groupby(level=1)["s"].median()
    return sp.rename("spot")


def real_spot(date) -> pd.DataFrame:
    s = load_spot()
    d = s[s["date"] == date]
    return d.set_index("time")["Close"].rename("spot")


def build_day(date, day_df: pd.DataFrame):
    # nearest expiry present that day (contracts expiring today included)
    exp = day_df["expiry"].min()
    df = day_df[day_df["expiry"] == exp]

    if date.year in SPOT_YEARS:
        spot = real_spot(date)
        spot_source = "nse_spot"
        if len(spot) == 0:
            spot = synthetic_spot(df)
            spot_source = "synthetic_parity"
    else:
        spot = synthetic_spot(df)
        spot_source = "synthetic_parity"
    spot = spot.sort_index()

    # opening reference: first valid regular-session observation (09:15)
    open_ref = spot.get("09:15")
    if open_ref is None or np.isnan(open_ref):
        first = spot.dropna()
        if len(first) == 0:
            return None
        open_ref = first.iloc[0]
    atm = int(round(open_ref / STRIKE_INTERVAL) * STRIKE_INTERVAL)

    wide = df.pivot_table(index="time", columns=["strike", "otype"],
                          values=["open", "high", "low", "close"], aggfunc="last")
    times = wide.index

    def straddle_series(strike):
        try:
            ce = wide.xs((strike, "CE"), level=["strike", "otype"], axis=1)
            pe = wide.xs((strike, "PE"), level=["strike", "otype"], axis=1)
        except KeyError:
            return None
        out = pd.DataFrame(index=times)
        out["open"] = ce["open"].values + pe["open"].values
        out["high"] = ce["high"].values + pe["high"].values
        out["low"] = ce["low"].values + pe["low"].values
        out["close"] = ce["close"].values + pe["close"].values
        out["missing_ce"] = ce["close"].isna().values
        out["missing_pe"] = pe["close"].isna().values
        return out.dropna(subset=["close"])

    fixed = straddle_series(atm)
    if fixed is None or len(fixed) == 0:
        return None
    fixed["spot"] = spot.reindex(fixed.index)
    fixed["strike"] = atm
    fixed.index.name = "time"
    fixed.to_parquet(CACHE_DIR / f"straddle_fixed_{date.date()}.parquet")

    # rolling ATM: recompute nearest strike each minute from available spot
    roll = pd.DataFrame(index=times)
    roll["spot"] = spot.reindex(times)
    roll["strike"] = (roll["spot"] / STRIKE_INTERVAL).round() * STRIKE_INTERVAL
    roll = roll.dropna(subset=["spot"])
    parts = []
    for k, grp in roll.groupby("strike"):
        s = straddle_series(int(k))
        if s is None:
            continue
        sub = s.reindex(grp.index)
        sub["strike"] = int(k)
        parts.append(sub)
    if parts:
        rolling = pd.concat(parts).sort_index()
        rolling.index.name = "time"
        rolling.to_parquet(CACHE_DIR / f"straddle_roll_{date.date()}.parquet")

    return {"date": date, "atm_strike": atm, "expiry": exp, "spot_source": spot_source,
            "open_ref": open_ref, "n_minutes": len(fixed)}


def run_builder(force=False):
    files = sorted(CACHE_DIR.glob("day_*.parquet"))
    meta_rows = []
    for i, p in enumerate(files):
        date = pd.Timestamp(p.stem[4:])
        if date.year not in YEARS:
            continue
        out = CACHE_DIR / f"straddle_fixed_{date.date()}.parquet"
        if out.exists() and not force:
            continue
        day_df = pd.read_parquet(p)
        try:
            meta = build_day(date, day_df)
            if meta:
                meta_rows.append(meta)
        except Exception:
            log.exception("straddle build failed %s", date)
        if (i + 1) % 100 == 0:
            log.info("straddle built %d/%d", i + 1, len(files))
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(OUTPUT_DIR / "straddle_build_meta.csv", index=False)
    log.info("done, %d days built", len(meta))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, filename=LOG_DIR / "04_straddle.log",
                        filemode="w")
    run_builder()
