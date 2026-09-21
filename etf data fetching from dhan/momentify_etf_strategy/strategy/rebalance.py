"""Rebalance date logic."""

from __future__ import annotations

import pandas as pd

from momentify_etf_strategy.config import StrategyConfig


def get_rebalance_dates(
    dates: pd.DatetimeIndex,
    config: StrategyConfig,
) -> pd.DatetimeIndex:
    """Return the trading day used for each monthly rebalance.

    The strategy rebalances monthly on ``REBALANCE_DAY`` (or the next trading
    day if that calendar day is not a trading day / is a weekend / holiday).
    """
    if config.REBALANCE_FREQUENCY != "MONTHLY":
        return pd.DatetimeIndex([], tz=dates.tz)

    date_set = set(dates)
    rebalances: list[pd.Timestamp] = []

    for year in range(dates.min().year, dates.max().year + 1):
        for month in range(1, 13):
            candidate = pd.Timestamp(year=year, month=month, day=config.REBALANCE_DAY)
            if candidate < dates.min() or candidate > dates.max():
                continue
            # Walk forward until we find a trading day.
            while candidate not in date_set:
                candidate += pd.Timedelta(days=1)
                if candidate > dates.max():
                    break
            if candidate in date_set and candidate not in rebalances:
                rebalances.append(candidate)

    return pd.DatetimeIndex(rebalances).sort_values()
