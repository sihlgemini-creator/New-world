"""Portfolio accounting for the backtest engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class Trade:
    """One executed trade."""

    date: pd.Timestamp
    symbol: str
    side: str  # BUY or SELL
    qty: float
    price: float
    gross: float
    reason: str
    pnl_pct: float | None = None


@dataclass
class LedgerEntry:
    """Daily snapshot of portfolio state."""

    date: pd.Timestamp
    cash: float
    equity: float
    market_value: float
    position_count: int
    positions: dict[str, float]


class PortfolioAccount:
    """Tracks cash, positions, entry prices and trade history."""

    def __init__(self, initial_cash: float):
        self.cash = initial_cash
        self.positions: dict[str, float] = {}
        self.entry_prices: dict[str, float] = {}
        self.trades: list[Trade] = []
        self.ledger: list[LedgerEntry] = []

    # ------------------------------------------------------------------
    # Execution helpers
    # ------------------------------------------------------------------
    def buy(self, symbol: str, qty: float, price: float, date: pd.Timestamp, reason: str) -> None:
        """Buy ``qty`` shares of ``symbol`` at ``price``."""
        if qty <= 0 or price <= 0 or pd.isna(price):
            return
        cost = qty * price
        if cost > self.cash:
            # Reduce qty to available cash (no leverage / no partial skip).
            qty = self.cash / price if price > 0 else 0.0
            cost = qty * price
        if qty <= 0:
            return
        self.cash -= cost
        self.positions[symbol] = self.positions.get(symbol, 0.0) + qty
        self.entry_prices[symbol] = price
        self.trades.append(
            Trade(
                date=date,
                symbol=symbol,
                side="BUY",
                qty=qty,
                price=price,
                gross=cost,
                reason=reason,
            )
        )

    def sell(
        self,
        symbol: str,
        qty: float,
        price: float,
        date: pd.Timestamp,
        reason: str,
    ) -> None:
        """Sell ``qty`` shares of ``symbol`` at ``price``."""
        if qty <= 0 or price <= 0 or pd.isna(price):
            return
        held = self.positions.get(symbol, 0.0)
        if held <= 0:
            return
        qty = min(qty, held)
        proceeds = qty * price
        entry = self.entry_prices.get(symbol)
        pnl_pct = None
        if entry is not None and entry > 0:
            pnl_pct = (price - entry) / entry
        self.cash += proceeds
        remaining = held - qty
        if remaining <= 0:
            self.positions.pop(symbol, None)
            self.entry_prices.pop(symbol, None)
        else:
            self.positions[symbol] = remaining
        self.trades.append(
            Trade(
                date=date,
                symbol=symbol,
                side="SELL",
                qty=qty,
                price=price,
                gross=proceeds,
                reason=reason,
                pnl_pct=pnl_pct,
            )
        )

    def sell_all(
        self,
        symbol: str,
        price: float,
        date: pd.Timestamp,
        reason: str,
    ) -> None:
        """Sell entire position in ``symbol``."""
        held = self.positions.get(symbol, 0.0)
        if held > 0:
            self.sell(symbol, held, price, date, reason)

    def market_value(self, prices: pd.Series) -> float:
        """Sum of position values using today's close."""
        total = 0.0
        for symbol, qty in self.positions.items():
            p = prices.get(symbol)
            if p is None or pd.isna(p):
                continue
            total += qty * p
        return total

    def total_equity(self, prices: pd.Series) -> float:
        """Cash + market value."""
        return self.cash + self.market_value(prices)

    def record_ledger(self, date: pd.Timestamp, prices: pd.Series) -> None:
        """Append a daily ledger entry."""
        mv = self.market_value(prices)
        entry = LedgerEntry(
            date=date,
            cash=self.cash,
            equity=self.cash + mv,
            market_value=mv,
            position_count=len(self.positions),
            positions=self.positions.copy(),
        )
        self.ledger.append(entry)

    def trade_records(self) -> list[dict[str, Any]]:
        """Return trades as plain dicts."""
        return [
            {
                "date": t.date,
                "symbol": t.symbol,
                "side": t.side,
                "qty": t.qty,
                "price": t.price,
                "gross": t.gross,
                "pnl_pct": t.pnl_pct,
                "reason": t.reason,
            }
            for t in self.trades
        ]

    def ledger_records(self) -> list[dict[str, Any]]:
        """Return ledger as plain dicts."""
        return [
            {
                "date": e.date,
                "cash": e.cash,
                "market_value": e.market_value,
                "equity": e.equity,
                "position_count": e.position_count,
                "positions": e.positions,
            }
            for e in self.ledger
        ]
