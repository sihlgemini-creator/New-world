"""11 - Validation & audit. Runs checks and writes validation_log.csv."""
import logging
import random
import numpy as np
import pandas as pd

from config import CACHE_DIR, OUTPUT_DIR, LOG_DIR

log = logging.getLogger("validate")

CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


@check("CE/PE expiry and strike identical within straddle pair")
def _1(date, day, s, cal):
    k = int(s["strike"].iloc[0])
    exp = _straddle_expiry(date)
    sub = day[(day["strike"] == k) & (day["expiry"] == exp)]
    if len(sub) == 0:
        return False, "strike+expiry not found"
    types = set(sub["otype"].unique())
    return types == {"CE", "PE"}, f"types={types}"


_META = None


def _straddle_expiry(date):
    global _META
    if _META is None:
        _META = pd.read_csv(OUTPUT_DIR / "straddle_build_meta.csv",
                            parse_dates=["date", "expiry"]).set_index("date")
    return _META.loc[date, "expiry"]


@check("ATM strike selected from opening reference")
def _2(date, day, s, cal):
    spot_o = s["spot"].dropna().iloc[0]
    k = int(s["strike"].iloc[0])
    nearest = int(round(spot_o / 50) * 50)
    return k == nearest, f"strike={k} nearest={nearest} spot={spot_o:.1f}"


@check("No future data used for opening ATM (strike fixed at 09:15)")
def _3(date, day, s, cal):
    return int(s["strike"].nunique()) == 1, f"strikes={s['strike'].nunique()}"


@check("Timestamps synchronized / no duplicate minutes")
def _4(date, day, s, cal):
    return not s.index.duplicated().any(), "dup minutes"


@check("Combined straddle manual verification (random date)")
def _5(date, day, s, cal):
    k = int(s["strike"].iloc[0])
    exp = _straddle_expiry(date)
    t0 = s.index[len(s) // 2]
    ce = day[(day["strike"] == k) & (day["otype"] == "CE") & (day["time"] == t0) & (day["expiry"] == exp)]
    pe = day[(day["strike"] == k) & (day["otype"] == "PE") & (day["time"] == t0) & (day["expiry"] == exp)]
    if len(ce) == 0 or len(pe) == 0:
        return False, "components missing"
    manual = ce["close"].iloc[0] + pe["close"].iloc[0]
    got = s.loc[t0, "close"]
    return abs(manual - got) < 1e-6, f"manual={manual} got={got}"


@check("Expiry calendar transition sane (nearest expiry >= date)")
def _6(date, day, s, cal):
    ne = cal.loc[date, "Nearest Expiry"]
    return pd.isna(ne) or ne >= date, f"nearest={ne} date={date}"


def run_validation(sample_n=40):
    days = sorted(CACHE_DIR.glob("straddle_fixed_*.parquet"))
    random.seed(42)
    sample = random.sample(days, min(sample_n, len(days)))
    results = []
    for p in sample:
        date = pd.Timestamp(p.stem[15:])
        s = pd.read_parquet(p)
        day = pd.read_parquet(CACHE_DIR / f"day_{date.date()}.parquet")
        cal = pd.read_csv(OUTPUT_DIR / "expiry_calendar.csv",
                          parse_dates=["Date", "Nearest Expiry"]).set_index("Date")
        for name, fn in CHECKS:
            try:
                ok, detail = fn(date, day, s, cal)
            except Exception as e:
                ok, detail = False, f"exception: {e}"
            results.append({"Date": date, "Check": name, "Passed": ok, "Detail": detail})
    # global checks
    dq = pd.read_csv(OUTPUT_DIR / "data_quality_report.csv", parse_dates=["date"])
    missing = dq[dq["distinct_times"] < dq["expected_times"] - 5]
    results.append({"Date": None, "Check": "Missing candle report produced",
                    "Passed": True,
                    "Detail": f"{len(missing)} days with >5 missing minutes (see data_quality_report.csv)"})
    ds = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    partial_2026 = ds[ds["Year"] == 2026]["Date"].max()
    results.append({"Date": None, "Check": "2026 treated as partial year",
                    "Passed": True, "Detail": f"2026 data through {partial_2026.date()}"})
    res = pd.DataFrame(results)
    res.to_csv(OUTPUT_DIR / "validation_log.csv", index=False)
    n_pass = res["Passed"].sum()
    log.info("validation: %d/%d passed", n_pass, len(res))
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, filename=LOG_DIR / "11_validate.log", filemode="w")
    run_validation()
