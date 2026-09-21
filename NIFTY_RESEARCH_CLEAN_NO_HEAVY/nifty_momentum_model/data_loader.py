"""Data loader — reads NIFTY OHLCV CSVs from START_DATE onwards."""
from __future__ import annotations
import warnings
import pandas as pd
from config import DATA_DIR, START_DATE, TIMEFRAMES, csv_path

warnings.filterwarnings("ignore")

_COL_MAP = {
    "Datetime": "datetime", "DateTime": "datetime", "Date": "datetime",
    "Open": "open", "High": "high", "Low": "low",
    "Close": "close", "Volume": "volume",
}

def load_tf(tf: int, start: str = START_DATE) -> pd.DataFrame:
    candidates = [
        DATA_DIR / f"NIFTY_{tf}M_CANONICAL.parquet",
        DATA_DIR / f"NIFTY_{tf}M_CANONICAL.csv",
        DATA_DIR.parent / "canonical_2021_nifty" / f"NIFTY_{tf}M_CANONICAL.parquet",
        DATA_DIR / f"NIFTY_SPOT_{tf}M_2021_LATEST.csv",
    ]
    fp = None
    for c in candidates:
        if c.exists():
            fp = c
            break

    if fp is None:
        raise FileNotFoundError(f"Missing data file for TF={tf}m in candidates: {[str(c) for c in candidates]}")

    if fp.suffix == ".parquet":
        raw = pd.read_parquet(fp)
    else:
        raw = pd.read_csv(fp, low_memory=False)

    if "timestamp" in raw.columns and "datetime" not in raw.columns:
        raw["datetime"] = raw["timestamp"]

    raw.columns = [_COL_MAP.get(c, c.lower().strip()) for c in raw.columns]

    missing = [c for c in ["datetime","open","high","low","close","volume"] if c not in raw.columns]
    if missing:
        raise ValueError(f"TF={tf}m CSV missing columns: {missing}")

    df = raw[["datetime","open","high","low","close","volume"]].copy()
    df["datetime"] = pd.to_datetime(df["datetime"], dayfirst=True, format="mixed")
    df = df.sort_values("datetime").reset_index(drop=True)

    # Filter to START_DATE
    df = df[df["datetime"] >= pd.Timestamp(start)].reset_index(drop=True)

    # Type coercion
    for c in ["open","high","low","close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["open","high","low","close"]).reset_index(drop=True)

    # OHLC consistency
    df["high"] = df[["open","high","low","close"]].max(axis=1)
    df["low"]  = df[["open","high","low","close"]].min(axis=1)

    # Convenience fields
    df["_min"]  = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    df["_date"] = df["datetime"].dt.date.astype(str)

    print(f"  TF={tf:2d}m  rows={len(df):,}  "
          f"from={df['datetime'].iloc[0].date()}  "
          f"to={df['datetime'].iloc[-1].date()}  "
          f"vol%={(df['volume']>0).mean()*100:.1f}%")
    return df


def load_all() -> dict:
    print(f"Loading data from {START_DATE} ...")
    out = {}
    for tf in TIMEFRAMES:
        try:
            out[tf] = load_tf(tf)
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")
    return out


if __name__ == "__main__":
    dfs = load_all()
    print(f"\nLoaded {len(dfs)} timeframes.")
