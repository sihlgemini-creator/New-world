"""Compare Python backtest results to Momentify benchmark values."""

from __future__ import annotations

from typing import Any

import pandas as pd

from momentify_etf_strategy.config import StrategyConfig


def build_comparison_table(
    python_metrics: dict[str, Any],
    config: StrategyConfig,
) -> pd.DataFrame:
    """Return a side-by-side Python vs Momentify table."""
    bench = config.MOMENTIFY_BENCHMARK
    rows = []
    for metric in [
        "CAGR",
        "MAX_DRAWDOWN",
        "WIN_RATE",
        "SHARPE",
        "SORTINO",
        "NIFTY_CAGR",
        "TOTAL_RETURN",
        "TRADES",
    ]:
        py_val = python_metrics.get(metric)
        mom_val = bench.get(metric)
        diff = None
        if py_val is not None and mom_val is not None:
            try:
                diff = float(py_val) - float(mom_val)
            except (TypeError, ValueError):
                diff = None
        rows.append(
            {
                "Metric": metric,
                "Python": py_val,
                "Momentify": mom_val,
                "Difference": diff,
            }
        )
    return pd.DataFrame(rows)
