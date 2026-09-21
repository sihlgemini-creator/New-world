"""Fetch NSE index data (primarily NIFTY 50).

The project does not have a local NIFTY price file.  This module fetches
NIFTY 50 daily OHLC from Yahoo Finance via yfinance as a pragmatic data source
for the market-trend filter.

The symbol used is ``^NSEI``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf


def fetch_nifty_ohlcv(
    start: str, end: str, cache_path: str | Path | None = None
) -> pd.DataFrame:
    """Fetch NIFTY 50 daily OHLCV from Yahoo Finance.

    Parameters
    ----------
    start : str
        Start date (YYYY-MM-DD).  A buffer before the strategy start is
        recommended so that the 200-day EMA is available on day one.
    end : str
        End date (YYYY-MM-DD).
    cache_path : optional
        Path to parquet cache.  If the file exists it is loaded; otherwise the
        data is fetched and saved.

    Returns
    -------
    pd.DataFrame
        Columns: date, open, high, low, close, volume
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            df = pd.read_parquet(cache_path)
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
            return df.sort_values("date").reset_index(drop=True)

    # yfinance end date is exclusive, so add one calendar day.
    end_dt = pd.to_datetime(end) + pd.Timedelta(days=1)
    ticker = yf.Ticker("^NSEI")
    hist = ticker.history(start=start, end=end_dt.strftime("%Y-%m-%d"))

    if hist.empty:
        raise RuntimeError("Could not fetch NIFTY data from Yahoo Finance.")

    hist = hist.reset_index()
    hist.columns = [c.lower().replace(" ", "_") for c in hist.columns]
    hist["date"] = pd.to_datetime(hist["date"]).dt.tz_localize(None).dt.normalize()
    hist = hist.rename(
        columns={
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
        }
    )
    df = hist[["date", "open", "high", "low", "close", "volume"]].copy()

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)

    return df.sort_values("date").reset_index(drop=True)


def get_nifty_close(nifty_ohlcv: pd.DataFrame) -> pd.Series:
    """Return date-indexed close series for NIFTY."""
    return nifty_ohlcv.set_index("date")["close"].sort_index()
