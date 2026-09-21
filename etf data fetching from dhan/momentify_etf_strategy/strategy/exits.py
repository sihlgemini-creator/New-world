"""Exit rule helpers."""

from __future__ import annotations

from momentify_etf_strategy.config import StrategyConfig


def should_exit_all(market_bullish: bool, config: StrategyConfig) -> bool:
    """Return True when market filter says EXIT_ALL."""
    if not config.MARKET_FILTER_ENABLED:
        return False
    if config.MARKET_FILTER_ACTION != "EXIT_ALL":
        return False
    return not market_bullish


def determine_rebalance_exits(
    current_positions: set[str],
    new_selection: list[str],
) -> list[str]:
    """Symbols to sell because they are not in the new selection."""
    return [s for s in current_positions if s not in new_selection]


def apply_exit_rank(
    ranked_df: "pd.DataFrame",
    config: StrategyConfig,
) -> "pd.DataFrame":
    """Keep only ETFs whose rank is within EXIT_RANK."""
    return ranked_df[ranked_df["rank"] <= config.EXIT_RANK].copy()
