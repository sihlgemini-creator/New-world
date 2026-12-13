"""Option-chain lookup from preprocessed parquet caches (no look-ahead).

Performance: each year dataframe is sorted by dt once on load; all exact-time
lookups locate the timestamp block with binary search (searchsorted) instead of
scanning the whole frame, so 1-minute granularity stays fast.
"""
from pathlib import Path

import numpy as np
import pandas as pd


class OptionStore:
    def __init__(self, cache_dir="data_cache"):
        self.cache_dir = Path(cache_dir)
        self._years = {}
        self._dups = {}
        self._conflicts = {}

    def _year(self, year):
        if year not in self._years:
            f = self.cache_dir / f"nifty_options_{year}.parquet"
            if not f.exists():
                self._years[year] = None
            else:
                df = pd.read_parquet(f)
                df["dt"] = df.dt.dt.floor("min")
                subset_cols = ["dt", "expiry", "strike", "opt_type"]
                dup = int(df.duplicated(subset=subset_cols).sum())
                self._dups[year] = dup
                if dup > 0:
                    dup_mask = df.duplicated(subset=subset_cols, keep=False)
                    conflicts = df[dup_mask].groupby(subset_cols)["open"].nunique()
                    self._conflicts[year] = int((conflicts > 1).sum())
                    df = df.drop_duplicates(subset=subset_cols, keep="first")
                else:
                    self._conflicts[year] = 0
                df = df.sort_values("dt", kind="mergesort").reset_index(drop=True)
                self._years[year] = df
        return self._years[year]

    def _block(self, year_df, ts):
        """Slice of rows with dt == ts (sorted df -> contiguous block)."""
        dts = year_df["dt"].values
        key = np.datetime64(pd.Timestamp(ts))
        lo = np.searchsorted(dts, key, side="left")
        hi = np.searchsorted(dts, key, side="right")
        return year_df.iloc[lo:hi]

    def quotes_at(self, ts, expiry, opt_type):
        """All NIFTY option quotes for (expiry, type) at the grid minute == ts."""
        df = self._year(ts.year)
        if df is None:
            return None
        block = self._block(df, ts)
        if not len(block):
            return None
        return block[(block.expiry == expiry) & (block.opt_type == opt_type)]

    def select(self, ts, expiry, opt_type, target, max_dev):
        """Pick contract whose candle OPEN at ts is closest to target.
        Tie -> lowest strike (documented deterministic rule).
        Returns (row, deviation) or (None, best_deviation_or_None)."""
        sub = self.quotes_at(ts, expiry, opt_type)
        if sub is None or len(sub) == 0:
            return None, None
        sub = sub.assign(dev=(sub.open - target).abs())
        sub = sub.sort_values(["dev", "strike"])
        best = sub.iloc[0]
        if best.dev > max_dev:
            return None, float(best.dev)
        return best, float(best.dev)

    def available_expiries(self, ts):
        """Sorted unique NIFTY option expiry dates quoted at timestamp ts."""
        df = self._year(ts.year)
        if df is None:
            return []
        block = self._block(df, ts)
        return sorted(block.expiry.dt.normalize().unique())

    def price(self, ts, expiry, opt_type, strike, field="open"):
        """Execution price (candle open by default) at the exact timestamp ts.
        Never substitutes a later candle. Returns None when unavailable."""
        df = self._year(ts.year)
        if df is None:
            return None
        block = self._block(df, ts)
        if not len(block):
            return None
        hit = block[(block.expiry == expiry) & (block.opt_type == opt_type) & (block.strike == strike)]
        if len(hit) == 0:
            return None
        return float(hit.iloc[0][field])

    def last_quote_before(self, ts, expiry, opt_type, strike, field="close"):
        """Most recent quote at or before ts for an exact contract.
        Walks timestamp blocks backwards via binary search. Returns the row or None."""
        df = self._year(ts.year)
        if df is None:
            return None
        dts = df["dt"].values
        key = np.datetime64(pd.Timestamp(ts))
        pos = np.searchsorted(dts, key, side="right")
        while pos > 0:
            block_start = np.searchsorted(dts, dts[pos - 1], side="left")
            block = df.iloc[block_start:pos]
            hit = block[(block.expiry == expiry) & (block.opt_type == opt_type) & (block.strike == strike)]
            if len(hit):
                return hit.iloc[-1]
            pos = block_start
        return None
