"""Persist performance summary and Momentify comparison."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from momentify_etf_strategy.config import StrategyConfig


def save_performance_summary(
    metrics: dict[str, float],
    path: str | Path,
) -> pd.DataFrame:
    """Save Python performance metrics to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([metrics])
    df.to_csv(path, index=False)
    return df


def save_momentify_comparison(
    comparison: pd.DataFrame,
    path: str | Path,
) -> pd.DataFrame:
    """Save side-by-side Momentify vs Python comparison to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(path, index=False)
    return comparison
