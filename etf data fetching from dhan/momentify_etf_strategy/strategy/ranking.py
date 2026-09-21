"""Ranking logic for the ETF rotation strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from momentify_etf_strategy.config import StrategyConfig
from momentify_etf_strategy.indicators.returns import calculate_return_percent


def calculate_ranking_score(
    close_panel: pd.DataFrame,
    config: StrategyConfig,
) -> pd.DataFrame:
    """Return a DataFrame of scores aligned with ``close_panel``.

    Score = PERIOD_1_WEIGHT * return(PERIOD_1) + PERIOD_2_WEIGHT * return(PERIOD_2).
    """
    p1 = calculate_return_percent(close_panel, config.PERIOD_1)
    p2 = calculate_return_percent(close_panel, config.PERIOD_2)
    score = config.PERIOD_1_WEIGHT * p1 + config.PERIOD_2_WEIGHT * p2
    return score


def rank_etfs(
    score: pd.Series,
    ascending: bool = False,
) -> pd.DataFrame:
    """Rank ETFs by score descending.

    Returns a DataFrame with columns ``symbol`` and ``rank``.
    """
    df = pd.DataFrame({"score": score}).reset_index()
    df = df[df["score"].notna()]
    df = df[np.isfinite(df["score"])]
    if df.empty:
        return pd.DataFrame(columns=["symbol", "score", "rank"])
    df = df.sort_values("score", ascending=ascending)
    df["rank"] = np.arange(1, len(df) + 1)
    return df[["symbol", "score", "rank"]]
