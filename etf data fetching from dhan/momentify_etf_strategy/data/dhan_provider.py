"""Load daily ETF OHLCV data produced by the Dhan fetcher."""

from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd


def load_ohlcv_long(data_dir: str | Path) -> pd.DataFrame:
    """Load all *_daily.parquet files into a long-format DataFrame.

    Columns returned:
        date, symbol, open, high, low, close, volume
    """
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*_daily.parquet"))
    if not files:
        raise FileNotFoundError(f"No *_daily.parquet files in {data_dir}")

    rows: list[pd.DataFrame] = []
    for f in files:
        symbol = f.stem.replace("_daily", "")
        df = pd.read_parquet(f)
        df = df.rename(columns={c: c.lower().strip() for c in df.columns})
        required = {"date", "open", "high", "low", "close", "volume"}
        if not required.issubset(df.columns):
            continue
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["symbol"] = symbol
        df = df[["date", "symbol", "open", "high", "low", "close", "volume"]]
        rows.append(df)

    ohlcv = pd.concat(rows, ignore_index=True)
    ohlcv = ohlcv.drop_duplicates(subset=["date", "symbol"]).sort_values(
        ["date", "symbol"]
    )
    return ohlcv.reset_index(drop=True)


def load_close_panel(data_dir: str | Path) -> pd.DataFrame:
    """Return a wide panel: index=date, columns=symbol, values=close."""
    ohlcv = load_ohlcv_long(data_dir)
    panel = ohlcv.pivot(index="date", columns="symbol", values="close")
    panel = panel.sort_index()
    return panel


def get_symbol_data(ohlcv: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Return OHLCV for a single symbol, sorted by date."""
    df = ohlcv[ohlcv["symbol"] == symbol].copy()
    return df.sort_values("date").reset_index(drop=True)
