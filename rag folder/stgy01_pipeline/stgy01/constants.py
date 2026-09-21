"""Single source of truth for every strategy threshold and market-hours constant.

Values here are AUTHORITATIVE. The source docx (NIFTY_Algo_Strategy_Draft_v1)
contains internal inconsistencies; the decisions taken are documented in README.md.
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

# Market hours (IST)
MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 15
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MINUTE = 30
MIS_SQUAREOFF_TIME = "15:15"

# Data freshness
STALENESS_SECONDS = 15

# S2 — Multi-timeframe confirmation
CONFIRMATION_CANDLES = 3  # current 10m candle + 2 more (30 minutes total)

# S3 — Option leg decider / spread compression
SPREAD_COMPRESSION_TARGET_POINTS = 10  # trigger when spread closes >= 10 points below initial
SPREAD_COMPRESSION_MAX_WAIT_MINUTES = 60
SHORT_LEG_DELTA = 0.50
LONG_LEG_DELTA = 0.25
SHORT_LEG_MAX_PREMIUM = 85.0
STRIKE_GAP_INITIAL_POINTS = 200
STRIKE_GAP_FALLBACK_POINTS = 250

# S4 — Premium & strike gap acceptance band
SPREAD_VALUE_MIN = 37.0
SPREAD_VALUE_MAX = 45.0

# S5 — Hawkeye intensity filter
STANDARD_INTENSITY_SCORE_MAX = 6
STANDARD_HAWKEYE_MIN = 3.9
STANDARD_NORMAL_MIN = 0.28
BULL_BEAR_INTENSITY_SCORES = (0, 1, 2, 3)
BULL_BEAR_HAWKEYE_MIN = 7.5
BULL_BEAR_HAWKEYE_MAX = 10.0

# S6 — Position sizing (Kelly / rolling win rate)
WIN_RATE_WINDOW = 15  # doc says 25 in one place; 15 is authoritative
SIZE_HIGH_WIN_RATE = 0.60  # strictly greater than -> qty 565
SIZE_HIGH_QTY = 565
SIZE_MID_WIN_RATE = 0.37  # win rate in [37%, 60%] -> qty 265
SIZE_MID_QTY = 265
SIZE_LOW_WIN_RATE = 0.35  # gap 35-37% unspecified -> conservative qty 125
SIZE_LOW_QTY = 125
SIZE_DEFAULT_QTY = 265  # no trade history -> default

# S7 — Exits
PROFIT_TARGET_PCT = 0.003  # +0.30% on credit spread value
HARD_STOP_PCT = -0.0035  # -0.35%

# S8 — Risk limits
BASE_CAPITAL = 400_000.0
DAILY_MAX_LOSS = 20_000.0
MAX_DRAWDOWN_PCT = 0.10
MAX_OPEN_POSITIONS = 1
MAX_CAPITAL_UTILIZATION_PCT = 0.50
