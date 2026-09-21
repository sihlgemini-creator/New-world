"""Persist trade history."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from momentify_etf_strategy.engine.accounting import PortfolioAccount


def save_trades(account: PortfolioAccount, path: str | Path) -> pd.DataFrame:
    """Save all executed trades to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = account.trade_records()
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("date")
    df.to_csv(path, index=False)
    return df
