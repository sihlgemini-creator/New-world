"""Persist daily portfolio ledger."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from momentify_etf_strategy.engine.accounting import PortfolioAccount


def save_portfolio_daily(account: PortfolioAccount, path: str | Path) -> pd.DataFrame:
    """Save daily cash / market value / equity to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = account.ledger_records()
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("date")
        df = df.drop(columns=["positions"], errors="ignore")
    df.to_csv(path, index=False)
    return df
