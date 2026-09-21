"""Portfolio accounting helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from momentify_etf_strategy.config import StrategyConfig


@dataclass
class PortfolioState:
    """Mutable container for cash, positions and entry prices."""

    cash: float
    positions: dict[str, float] = field(default_factory=dict)
    entry_prices: dict[str, float] = field(default_factory=dict)

    def market_value(self, prices: pd.Series) -> float:
        """Return market value of open positions using today's close."""
        value = 0.0
        for symbol, qty in self.positions.items():
            price = prices.get(symbol)
            if price is None or pd.isna(price):
                continue
            value += qty * price
        return value

    def total_equity(self, prices: pd.Series) -> float:
        """Cash + market value of positions."""
        return self.cash + self.market_value(prices)


def equal_weight_allocations(
    selected: list[str],
    capital: float,
    config: StrategyConfig,
) -> dict[str, float]:
    """Allocate ``capital`` equally among ``selected`` symbols."""
    if not selected:
        return {}
    n = len(selected)
    target = config.PORTFOLIO_SIZE
    # If fewer than PORTFOLIO_SIZE selected, still equal weight among them.
    weight = 1.0 / max(n, target)
    allocation = capital * weight
    return {symbol: allocation for symbol in selected}
