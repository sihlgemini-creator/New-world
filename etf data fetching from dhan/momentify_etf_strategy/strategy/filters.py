"""Strategy filters."""

from __future__ import annotations

import pandas as pd

from momentify_etf_strategy.config import StrategyConfig
from momentify_etf_strategy.indicators.ema import calculate_ema


def apply_price_filter(close: pd.Series, config: StrategyConfig) -> pd.Series:
    """Return True where close is between MIN_PRICE and MAX_PRICE."""
    if not config.PRICE_FILTER_ENABLED:
        return pd.Series(True, index=close.index)
    return close.between(config.MIN_PRICE, config.MAX_PRICE)


def apply_retracement_filter(
    close: pd.Series,
    week_52_high: pd.Series,
    config: StrategyConfig,
) -> pd.Series:
    """Return True when close is within RETRACEMENT_PERCENT below 52w high.

    Config uses ``from_52w_high`` definition, so an ETF passes when
    ``close >= 52w_high * (1 - RETRACEMENT_PERCENT)``.
    """
    if not config.RETRACEMENT_FILTER_ENABLED:
        return pd.Series(True, index=close.index)
    threshold = week_52_high * (1.0 - config.RETRACEMENT_PERCENT)
    return close >= threshold


def apply_52_week_low_filter(
    close: pd.Series,
    week_52_low: pd.Series,
    config: StrategyConfig,
) -> pd.Series:
    """Return True when close satisfies the configured breakout condition.

    The config ``BREAKOUT_TYPE`` selects between 52W_HIGH and 52W_LOW logic.
    For 52W_HIGH: close >= 52_week_high (passed as ``week_52_low``).
    For 52W_LOW:  controlled by ``BREAKOUT_52W_LOW_DEFINITION``:
      - ``close_is_52w_low``            : close <= 52_week_low
      - ``close_below_52w_low``         : close < 52_week_low
      - ``close_near_52w_low``          : close <= 52_week_low * (1 + tolerance)
      - ``from_52w_low_within_pct``     : close <= 52_week_low * (1 + tolerance)
    """
    if not config.BREAKOUT_FILTER_ENABLED:
        return pd.Series(True, index=close.index)
    if getattr(config, "BREAKOUT_TYPE", "52_WEEK_LOW") == "52_WEEK_HIGH":
        return close >= week_52_low
    definition = getattr(config, "BREAKOUT_52W_LOW_DEFINITION", "close_is_52w_low")
    tolerance = getattr(config, "BREAKOUT_TOLERANCE", 0.0)
    if definition == "close_is_52w_low":
        return close <= week_52_low
    if definition == "close_below_52w_low":
        return close < week_52_low
    if definition in ("close_near_52w_low", "from_52w_low_within_pct"):
        return close <= week_52_low * (1.0 + tolerance)
    # Fallback: literal condition
    return close <= week_52_low


def apply_market_trend_filter(
    nifty_close: pd.Series,
    config: StrategyConfig,
) -> pd.Series:
    """Return True when the market is bullish.

    Config: NIFTY close > NIFTY EMA(200).
    """
    if not config.MARKET_FILTER_ENABLED:
        return pd.Series(True, index=nifty_close.index)
    ema = calculate_ema(nifty_close, config.MARKET_EMA_PERIOD)
    return nifty_close > ema
