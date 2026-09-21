"""Master configuration for the Momentify ETF strategy reproduction.

All settings are taken directly from the supplied Momentify strategy:
    Strategy Name : ETF_0023_260822_194417_95D7
    Trial Number: 23
    Fitness Score: 61.88
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class StrategyConfig:
    """Immutable container for the Momentify strategy configuration."""

    # ------------------------------------------------------------------
    # Date range
    # ------------------------------------------------------------------
    START_DATE: str = "2021-01-01"
    OFFICIAL_BACKTEST_START: str = "2021-01-01"
    END_DATE: str = "2026-08-22"

    # Warm-up period for 252-day lookback.  Data is loaded from this date
    # but portfolio performance is only measured from OFFICIAL_BACKTEST_START.
    WARMUP_START: str = "2020-01-01"

    # ------------------------------------------------------------------
    # Capital & investment
    # ------------------------------------------------------------------
    INITIAL_CAPITAL: float = 100_000.0
    INVESTMENT_TYPE: Literal["LUMPSUM", "SIP"] = "LUMPSUM"
    AUTO_REBALANCE: bool = False
    TOTAL_ALLOCATION: float = 1.00

    # ------------------------------------------------------------------
    # Universe
    # ------------------------------------------------------------------
    EXCHANGE: str = "NSE"
    ETF_UNIVERSE: str = "ALL_ETFS"
    ETF_GROUP_ENABLED: bool = True

    # ------------------------------------------------------------------
    # Portfolio
    # ------------------------------------------------------------------
    PORTFOLIO_SIZE: int = 3
    RANK_CRITERIA: Literal["RETURN_PERCENT"] = "RETURN_PERCENT"
    EXIT_RANK: int = 10

    # ------------------------------------------------------------------
    # Ranking periods
    # ------------------------------------------------------------------
    PERIOD_1: int = 252
    PERIOD_1_WEIGHT: float = 1.0
    PERIOD_2: int = 120
    PERIOD_2_WEIGHT: float = 1.0

    # How the two period returns are combined.
    # Supported: "weighted_sum", "weighted_average", "average_return",
    #            "normalized_weighted_score"
    RANKING_COMBINATION: str = "weighted_sum"

    # ------------------------------------------------------------------
    # Rebalance
    # ------------------------------------------------------------------
    REBALANCE_FREQUENCY: Literal["MONTHLY"] = "MONTHLY"
    REBALANCE_DAY: int = 10

    # Execution timing relative to the rebalance decision.
    # Supported:
    #   SAME_DAY_CLOSE
    #   NEXT_TRADING_DAY_OPEN
    #   NEXT_TRADING_DAY_CLOSE
    EXECUTION_MODE: str = "NEXT_TRADING_DAY_OPEN"

    # ------------------------------------------------------------------
    # Market trend filter
    # ------------------------------------------------------------------
    MARKET_FILTER_ENABLED: bool = True
    MARKET_CHART_TYPE: Literal["CANDLE", "OHLC", "CLOSE"] = "OHLC"
    MARKET_FILTER_ACTION: Literal["EXIT_ALL", "HEDGE", "NONE"] = "EXIT_ALL"
    MARKET_REFERENCE_TYPE: Literal["INDEX", "ETF"] = "INDEX"
    MARKET_INDEX: str = "NIFTY"
    MARKET_CONDITION: Literal["EMA", "SMA", "CLOSE"] = "EMA"
    MARKET_EMA_PERIOD: int = 200

    # Bullish condition tested by the market filter.
    MARKET_BULLISH_CONDITION: str = "close_above_ema"

    # ------------------------------------------------------------------
    # Retracement filter
    # ------------------------------------------------------------------
    RETRACEMENT_FILTER_ENABLED: bool = True
    RETRACEMENT_PERCENT: float = 0.15

    # Possible interpretations (configurable for validation):
    #   "from_52w_high"      : current close <= 52-week high * (1 - 0.15)
    #   "from_recent_high"   : current close <= recent N-day high * (1 - 0.15)
    #   "drawdown_current"   : current drawdown >= 15%
    RETRACEMENT_DEFINITION: str = "from_52w_high"

    # ------------------------------------------------------------------
    # Breakout filter
    # ------------------------------------------------------------------
    BREAKOUT_FILTER_ENABLED: bool = True
    BREAKOUT_TYPE: Literal["52_WEEK_HIGH", "52_WEEK_LOW"] = "52_WEEK_LOW"

    # For 52_WEEK_LOW, possible interpretations (configurable):
    #   "close_is_52w_low"            : close == 52-week low
    #   "close_near_52w_low"          : close within X% of 52-week low
    #   "close_below_52w_low"         : close < 52-week low (new low)
    #   "from_52w_low_within_pct"     : close <= 52-week low * (1 + tolerance)
    BREAKOUT_52W_LOW_DEFINITION: str = "close_is_52w_low"
    BREAKOUT_TOLERANCE: float = 0.0

    # ------------------------------------------------------------------
    # Price filter
    # ------------------------------------------------------------------
    PRICE_FILTER_ENABLED: bool = True
    MIN_PRICE: float = 50.0
    MAX_PRICE: float = 5000.0
    PRICE_FIELD: Literal["open", "high", "low", "close"] = "close"

    # ------------------------------------------------------------------
    # Volume / EMA / RS filters (all disabled per Momentify config)
    # ------------------------------------------------------------------
    VOLUME_FILTER_ENABLED: bool = False
    ETF_EMA_FILTER_ENABLED: bool = False
    RELATIVE_STRENGTH_ENABLED: bool = False
    RS_DENOMINATOR: str = "NIFTY_50"

    # ------------------------------------------------------------------
    # Exit / stop loss / target
    # ------------------------------------------------------------------
    EXIT_CONDITION: str | None = None
    STOP_LOSS_ENABLED: bool = False
    STOP_LOSS_PERCENT: float | None = None

    TARGET_ENABLED: bool = True
    TARGET_PERCENT: float = 0.20

    # How target execution is evaluated:
    #   "daily_high"      : high >= target_price on any day
    #   "daily_close"     : close >= target_price on any day
    #   "rebalance_only"  : target only evaluated at rebalance
    TARGET_EXECUTION_MODE: str = "daily_high"

    # Exit priority when multiple conditions trigger on the same day.
    EXIT_PRIORITY: list[str] = field(
        default_factory=lambda: ["TARGET", "MARKET_FILTER_EXIT", "REBALANCE_EXIT", "EXIT_RANK"]
    )

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------
    ALLOCATION_METHOD: Literal["EQUAL_WEIGHT"] = "EQUAL_WEIGHT"

    # ------------------------------------------------------------------
    # Transaction costs
    # ------------------------------------------------------------------
    TRANSACTION_COSTS_ENABLED: bool = False
    SLIPPAGE_BPS: float = 0.0
    BROKERAGE_PCT: float = 0.0
    STT_PCT: float = 0.0
    GST_PCT: float = 0.0
    EXCHANGE_CHARGES_PCT: float = 0.0
    SEBI_CHARGES_PCT: float = 0.0
    STAMP_DUTY_PCT: float = 0.0

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    DATA_DIR: str = "./dhan_etf_daily_data"
    OUTPUT_DIR: str = "./momentify_output"
    UNIVERSE_FILE: str = "./momentify_output/ETF_UNIVERSE.csv"
    STRATEGY_CONFIG_FILE: str = "./momentify_output/strategy_config.json"

    # ------------------------------------------------------------------
    # Reproducibility
    # ------------------------------------------------------------------
    RANDOM_SEED: int | None = None

    # ------------------------------------------------------------------
    # Validation benchmark
    # ------------------------------------------------------------------
    MOMENTIFY_BENCHMARK: dict = field(
        default_factory=lambda: {
            "CAGR": 16.21,
            "MAX_DRAWDOWN": -11.43,
            "WIN_RATE": 65.63,
            "SHARPE": 0.91,
            "SORTINO": 2.79,
            "NIFTY_CAGR": 10.20,
            "OUTPERFORMANCE": 6.01,
            "TOTAL_RETURN": 133.35,
            "TRADES": 32,
        }
    )


def get_config() -> StrategyConfig:
    """Return the master strategy configuration."""
    return StrategyConfig()
