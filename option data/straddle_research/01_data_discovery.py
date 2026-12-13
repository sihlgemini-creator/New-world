"""01 - Data discovery: scan raw GFDL CSVs, identify schemas, coverage, report."""
import re
import logging
from pathlib import Path
import numpy as np
import pandas as pd

from config import DATA_ROOT, YEARS, OUTPUT_DIR, LOG_DIR

log = logging.getLogger("discovery")

CSV_RE = re.compile(r"GFDLNFO_(?:BACKADJUSTED|OPTIONS)_(\d{8})\.csv$", re.IGNORECASE)
TICKER_RE = re.compile(r"^(NIFTY)(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)\.NFO$")
MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
          "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}


def parse_file_date(stem_date: str):
    # filename date is DDMMYYYY
    return pd.Timestamp(year=int(stem_date[4:8]),
                        month=int(stem_date[2:4]), day=int(stem_date[0:2]))


def find_daily_files():
    files = []
    for y in YEARS:
        for p in sorted((DATA_ROOT / str(y)).rglob("*.csv")):
            m = CSV_RE.search(p.name)
            if m:
                files.append((parse_file_date(m.group(1)), p))
    files.sort()
    return files


def parse_tickers(df: pd.DataFrame):
    """Parse ticker column into expiry/strike/type; returns parsed + unmatched counts."""
    tcol = next((c for c in df.columns if "ticker" in str(c).strip().lower()), None)
    if tcol is None:
        n = len(df)
        empty = pd.DataFrame({"expiry": pd.NaT, "strike": np.nan, "otype": None},
                             index=df.index)
        return empty, n
    t = df[tcol].astype(str)
    m = t.str.extract(TICKER_RE)
    parsed = m.notna().all(axis=1)
    out = pd.DataFrame({
        "expiry": pd.NaT,
        "strike": pd.to_numeric(m[4], errors="coerce"),
        "otype": m[5],
    }, index=df.index)
    dd, mon, yy = m[1], m[2], m[3]
    ok = parsed
    out.loc[ok, "expiry"] = pd.to_datetime(
        dict(year=2000 + yy[ok].astype(int),
             month=mon[ok].map(MONTHS),
             day=dd[ok].astype(int)), errors="coerce")
    return out, int((~parsed).sum())


def run_discovery(sample_n=5):
    files = find_daily_files()
    rows = []
    for i, (d, p) in enumerate(files):
        if i % 50 == 0:
            log.info("discovery %d/%d", i, len(files))
        header = pd.read_csv(p, nrows=0)
        cols = list(header.columns)
        # sample a few chunks to estimate row counts cheaply
        nrows = sum(1 for _ in open(p, "rb")) - 1
        rows.append({"date": d, "path": str(p), "rows": nrows,
                     "columns": "|".join(cols)})
    rep = pd.DataFrame(rows)
    rep.to_csv(OUTPUT_DIR / "data_discovery_files.csv", index=False)
    log.info("files=%d days=%s..%s", len(rep), rep.date.min(), rep.date.max())
    return rep


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        filename=LOG_DIR / "01_discovery.log", filemode="w")
    run_discovery()
