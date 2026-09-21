"""Build and maintain the historical ETF universe.

The ETF universe is derived from the symbols that actually have daily data in
`dhan_etf_daily_data/`.  Listing dates are inferred from the first observed
price in the downloaded history.  Delisting dates are inferred from the last
observed price.

This is a pragmatic proxy because the project does not currently have an
official NSE listing-date master file.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd


class ETFUniverse:
    """Container for ETF universe metadata."""

    def __init__(self, records: list[dict] | None = None):
        self.records: list[dict] = records or []
        self.df: pd.DataFrame = pd.DataFrame(self.records)

    @classmethod
    def from_data_dir(cls, data_dir: str | Path, security_map: dict | None = None) -> "ETFUniverse":
        """Build universe from parquet files found in `data_dir`."""
        data_dir = Path(data_dir)
        files = sorted(data_dir.glob("*_daily.parquet"))
        if not files:
            raise FileNotFoundError(f"No *_daily.parquet files in {data_dir}")

        records: list[dict] = []
        for f in files:
            symbol = f.stem.replace("_daily", "")
            df = pd.read_parquet(f)
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            df = df.drop_duplicates(subset=["date"]).sort_values("date")

            first_date = df["date"].min()
            last_date = df["date"].max()
            rows = len(df)

            meta = (security_map or {}).get(symbol, {})
            security_id = meta.get("id")

            records.append(
                {
                    "symbol": symbol,
                    "name": symbol,
                    "security_id": security_id,
                    "ISIN": None,
                    "listing_date": first_date.date().isoformat(),
                    "delisting_date": None,
                    "active_from": first_date.date().isoformat(),
                    "active_to": last_date.date().isoformat(),
                    "rows": rows,
                    "min_date": first_date.date().isoformat(),
                    "max_date": last_date.date().isoformat(),
                }
            )

        universe = cls(records)
        universe.df = pd.DataFrame(records)
        return universe

    def is_active(self, symbol: str, as_of: pd.Timestamp) -> bool:
        """Return True if `symbol` was active on `as_of` date."""
        row = self.df[self.df["symbol"] == symbol]
        if row.empty:
            return False
        active_from = pd.to_datetime(row.iloc[0]["active_from"])
        active_to = pd.to_datetime(row.iloc[0]["active_to"])
        return active_from <= as_of <= active_to

    def save(self, path: str | Path) -> None:
        """Persist universe to CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(path, index=False)

    @classmethod
    def load(cls, path: str | Path) -> "ETFUniverse":
        """Load universe from CSV."""
        path = Path(path)
        df = pd.read_csv(path)
        universe = cls(df.to_dict("records"))
        universe.df = df
        return universe


def build_universe(data_dir: str | Path, security_map_file: str | Path | None = None) -> ETFUniverse:
    """Convenience wrapper to build the universe."""
    security_map: dict = {}
    if security_map_file is not None:
        p = Path(security_map_file)
        if p.exists():
            security_map = json.loads(p.read_text(encoding="utf-8"))
    return ETFUniverse.from_data_dir(data_dir, security_map)
