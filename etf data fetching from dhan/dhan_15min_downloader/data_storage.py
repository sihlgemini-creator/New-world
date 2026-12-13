"""CSV/Parquet persistence with deduplication."""

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "open_interest"]


def load_existing(csv_path: Path, parquet_path: Path) -> pd.DataFrame:
    """Load the stored dataset (parquet preferred, CSV as fallback)."""
    frame = None
    if parquet_path.exists():
        frame = pd.read_parquet(parquet_path)
        log.info("Loaded %d existing candles from %s", len(frame), parquet_path)
    elif csv_path.exists():
        frame = pd.read_csv(csv_path, parse_dates=["timestamp"])
        log.info("Loaded %d existing candles from %s", len(frame), csv_path)

    if frame is None or frame.empty:
        return pd.DataFrame(columns=COLUMNS)

    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    if getattr(frame["timestamp"].dt, "tz", None) is not None:
        frame["timestamp"] = frame["timestamp"].dt.tz_localize(None)
    for col in COLUMNS:
        if col not in frame.columns:
            frame[col] = 0
    return frame[COLUMNS].sort_values("timestamp").reset_index(drop=True)


def save(frame: pd.DataFrame, csv_path: Path, parquet_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    out = frame.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(csv_path, index=False)

    pq = frame.copy()
    pq["timestamp"] = pd.to_datetime(pq["timestamp"])
    pq.to_parquet(parquet_path, index=False, engine="pyarrow")
    log.info("Saved %d candles -> %s and %s", len(frame), csv_path, parquet_path)
