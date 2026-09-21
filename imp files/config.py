"""Runtime configuration for the live trading pipeline."""
from pathlib import Path

# ---------------------------------------------------------------------------
# Rolling Position Sizing Engine — Module 1
# ---------------------------------------------------------------------------

# DuckDB database location. The trade_history table is expected to exist here.
DUCKDB_PATH = Path(__file__).parent / "trading.duckdb"

# Number of latest completed trades used for the rolling win-rate calculation.
ROLLING_WINDOW = 15

# Win-rate thresholds that drive the quantity decision.
HIGH_WIN_RATE_THRESHOLD = 0.60
MEDIUM_WIN_RATE_THRESHOLD = 0.37

# Quantities returned for each confidence band.
HIGH_QUANTITY = 565
MEDIUM_QUANTITY = 265
LOW_QUANTITY = 125

# Quantity used when no completed trades are available yet.
DEFAULT_QUANTITY = 125

# ---------------------------------------------------------------------------
# trade_history column names — adjust these if your DuckDB schema differs.
# ---------------------------------------------------------------------------
TRADE_HISTORY_TABLE = "trade_history"
EXIT_TIME_COLUMN = "exit_time"
RESULT_COLUMN = "result"
STATUS_COLUMN = "status"

# Status value that identifies a completed (closed) trade.
COMPLETED_STATUS = "CLOSED"

# Status value that identifies an open/live trade.
OPEN_STATUS = "OPEN"

# Result values used in trade_history.
WIN_RESULT = "WIN"
LOSS_RESULT = "LOSS"

# Exit reasons stored by the Trade Lifecycle Monitoring Engine.
EXIT_REASON_TARGET = "TARGET"
EXIT_REASON_STOPLOSS = "STOPLOSS"
EXIT_REASON_TIME_EXIT = "TIME EXIT"
EXIT_REASON_MANUAL_EXIT = "MANUAL EXIT"


# ---------------------------------------------------------------------------
# Quantity Allocation Engine — Module 2
# ---------------------------------------------------------------------------

# Trade categories emitted by the Hawkes Validation Engine.
PASSIVE_CATEGORY = "PASSIVE"
PASSIVE_BULLBEAR_CATEGORY = "PASSIVE_BULLBEAR"

# Valid categories accepted by the allocation engine.
VALID_TRADE_CATEGORIES = {PASSIVE_CATEGORY, PASSIVE_BULLBEAR_CATEGORY}

# Allocation split for PASSIVE_BULLBEAR trades.
# Maps total quantity -> (passive_quantity, bullbear_quantity).
PASSIVE_BULLBEAR_ALLOCATION_MAP = {
    565: (325, 240),
    265: (65, 200),
    125: (25, 100),
}

# Default fallback: if an unsupported total quantity is received for a
# PASSIVE_BULLBEAR trade, allocate everything to Passive.
ALLOCATION_FALLBACK_TO_PASSIVE = True
