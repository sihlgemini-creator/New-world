"""Rolling Position Sizing Engine — Module 1.

Single responsibility: determine the quantity (565 / 265 / 125) for every
new approved trade based on the rolling win rate of previously completed
trades stored in DuckDB.

Integration flow
----------------
Hawkes Model Finished
        │
        ▼
Rolling Position Sizing Engine
        │
        ▼
quantity = get_position_size()   # returns 565, 265 or 125
        │
        ▼
Existing Order Execution Engine

This module knows nothing about Hawkes math. It only reads the trade_history
DuckDB table and returns a quantity.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

import duckdb
import pandas as pd

from config import (
    COMPLETED_STATUS,
    DEFAULT_QUANTITY,
    DUCKDB_PATH,
    EXIT_TIME_COLUMN,
    HIGH_QUANTITY,
    HIGH_WIN_RATE_THRESHOLD,
    LOW_QUANTITY,
    MEDIUM_QUANTITY,
    MEDIUM_WIN_RATE_THRESHOLD,
    RESULT_COLUMN,
    ROLLING_WINDOW,
    STATUS_COLUMN,
    TRADE_HISTORY_TABLE,
    WIN_RESULT,
)

log = logging.getLogger("RollingPositionSizing")

__all__ = ["get_position_size"]


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------
def _validate_config() -> None:
    """Validate every configurable value at module load time.

    Raises
    ------
    ValueError
        If any configuration value is missing, of the wrong type, or outside
        the acceptable range.
    """
    errors: list[str] = []

    if not isinstance(ROLLING_WINDOW, int) or ROLLING_WINDOW <= 0:
        errors.append(f"ROLLING_WINDOW must be a positive integer, got {ROLLING_WINDOW!r}")

    thresholds = (
        ("HIGH_WIN_RATE_THRESHOLD", HIGH_WIN_RATE_THRESHOLD),
        ("MEDIUM_WIN_RATE_THRESHOLD", MEDIUM_WIN_RATE_THRESHOLD),
    )
    for name, value in thresholds:
        if not isinstance(value, (int, float)) or not (0.0 <= float(value) <= 1.0):
            errors.append(f"{name} must be between 0.0 and 1.0, got {value!r}")

    if float(HIGH_WIN_RATE_THRESHOLD) <= float(MEDIUM_WIN_RATE_THRESHOLD):
        errors.append(
            "HIGH_WIN_RATE_THRESHOLD must be strictly greater than "
            f"MEDIUM_WIN_RATE_THRESHOLD (got {HIGH_WIN_RATE_THRESHOLD} <= {MEDIUM_WIN_RATE_THRESHOLD})"
        )

    quantities = (
        ("HIGH_QUANTITY", HIGH_QUANTITY),
        ("MEDIUM_QUANTITY", MEDIUM_QUANTITY),
        ("LOW_QUANTITY", LOW_QUANTITY),
        ("DEFAULT_QUANTITY", DEFAULT_QUANTITY),
    )
    for name, value in quantities:
        if not isinstance(value, int) or value <= 0:
            errors.append(f"{name} must be a positive integer, got {value!r}")

    db_path = Path(DUCKDB_PATH)
    if not isinstance(DUCKDB_PATH, (str, Path)):
        errors.append(f"DUCKDB_PATH must be a string or Path, got {type(DUCKDB_PATH).__name__}")
    elif db_path.exists() and db_path.is_dir():
        errors.append(f"DUCKDB_PATH must be a file path, got a directory: {db_path}")
    elif not db_path.parent.exists() or not db_path.parent.is_dir():
        errors.append(f"DUCKDB_PATH parent directory does not exist: {db_path.parent}")

    strings = (
        ("TRADE_HISTORY_TABLE", TRADE_HISTORY_TABLE),
        ("EXIT_TIME_COLUMN", EXIT_TIME_COLUMN),
        ("RESULT_COLUMN", RESULT_COLUMN),
        ("STATUS_COLUMN", STATUS_COLUMN),
        ("COMPLETED_STATUS", COMPLETED_STATUS),
        ("WIN_RESULT", WIN_RESULT),
    )
    for name, value in strings:
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{name} must be a non-empty string, got {value!r}")

    if errors:
        raise ValueError(
            "Invalid Rolling Position Sizing Engine configuration:\n- " + "\n- ".join(errors)
        )


_validate_config()


# ---------------------------------------------------------------------------
# Database connection management
# ---------------------------------------------------------------------------
@contextmanager
def _managed_connection() -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a short-lived DuckDB connection, yield it, then close it.

    DuckDB allows only one read-write connection to a database file at a time.
    Keeping connections short-lived avoids lock contention with writers in the
    same process or other modules that also need to access the database.
    """
    conn = duckdb.connect(str(DUCKDB_PATH))
    try:
        yield conn
    finally:
        try:
            conn.close()
        except Exception:
            log.exception("Error closing DuckDB connection")


def _rollback_if_active(conn: duckdb.DuckDBPyConnection) -> None:
    """Silently roll back any active transaction on a reusable connection."""
    try:
        conn.execute("ROLLBACK")
    except duckdb.Error:
        # Most likely no active transaction; safe to ignore.
        pass


# ---------------------------------------------------------------------------
# Internal data model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _RollingMetrics:
    """Snapshot metrics for the latest completed trades."""

    total: int
    wins: int
    losses: int
    win_rate: float

    def __post_init__(self) -> None:
        if self.total < 0:
            raise ValueError("total cannot be negative")
        if self.losses != self.total - self.wins:
            raise ValueError("losses must equal total - wins")
        if not (0.0 <= self.win_rate <= 1.0):
            raise ValueError("win_rate must be between 0.0 and 1.0")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _normalize_results(series: pd.Series) -> pd.Series:
    """Normalize trade result strings: strip whitespace and upper-case."""
    return series.astype(str).str.strip().str.upper()


def _is_win(series: pd.Series) -> pd.Series:
    """Return a boolean Series indicating which trades are wins."""
    return _normalize_results(series) == str(WIN_RESULT).strip().upper()


# ---------------------------------------------------------------------------
# Database access
# ---------------------------------------------------------------------------
def _fetch_latest_completed_trades(limit: int) -> pd.DataFrame:
    """Fetch the latest completed trades in a single snapshot-consistent read.

    Parameters
    ----------
    limit
        Maximum number of completed trades to read.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``EXIT_TIME_COLUMN`` and ``RESULT_COLUMN``,
        ordered by exit time descending.
    """
    query = f"""
        SELECT {EXIT_TIME_COLUMN}, {RESULT_COLUMN}
        FROM {TRADE_HISTORY_TABLE}
        WHERE {STATUS_COLUMN} = ?
        ORDER BY {EXIT_TIME_COLUMN} DESC
        LIMIT ?
    """

    with _managed_connection() as conn:
        # DuckDB defaults to auto-commit. An explicit transaction guarantees a
        # consistent snapshot: if another writer commits mid-read, this query still
        # sees the state as of BEGIN.
        _rollback_if_active(conn)
        conn.execute("BEGIN TRANSACTION")
        try:
            df = conn.execute(query, (COMPLETED_STATUS, limit)).fetchdf()
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except duckdb.Error:
                pass
            raise

    return df


# ---------------------------------------------------------------------------
# Business logic
# ---------------------------------------------------------------------------
def _compute_rolling_metrics(df: pd.DataFrame) -> _RollingMetrics:
    """Count wins/losses and compute the rolling win rate from a DataFrame.

    The DataFrame is expected to contain the latest completed trades ordered
    by exit time descending. All rows are considered.
    """
    total = len(df)
    if total == 0:
        return _RollingMetrics(total=0, wins=0, losses=0, win_rate=0.0)

    wins = int(_is_win(df[RESULT_COLUMN]).sum())
    losses = total - wins
    win_rate = float(wins) / float(total)
    return _RollingMetrics(total=total, wins=wins, losses=losses, win_rate=win_rate)


def calculate_rolling_win_rate(df: Optional[pd.DataFrame] = None) -> float:
    """Calculate the rolling win rate from the latest completed trades.

    Parameters
    ----------
    df
        Optional pre-fetched DataFrame of completed trades. When ``None``,
        the function reads from DuckDB once.

    Returns
    -------
    float
        Rolling win rate in the range [0.0, 1.0]. Returns 0.0 when no
        completed trades exist.
    """
    if df is None:
        df = _fetch_latest_completed_trades(ROLLING_WINDOW)

    metrics = _compute_rolling_metrics(df)
    return metrics.win_rate


def determine_position_size(win_rate: float) -> int:
    """Map a rolling win rate to a quantity using the configured thresholds.

    Rules (preserved exactly from production spec)
    -------
    win_rate > HIGH_WIN_RATE_THRESHOLD        -> HIGH_QUANTITY
    MEDIUM_WIN_RATE_THRESHOLD <= win_rate <= HIGH_WIN_RATE_THRESHOLD -> MEDIUM_QUANTITY
    win_rate < MEDIUM_WIN_RATE_THRESHOLD      -> LOW_QUANTITY
    """
    if win_rate > HIGH_WIN_RATE_THRESHOLD:
        decision = "HIGH CONFIDENCE"
        quantity = HIGH_QUANTITY
    elif win_rate >= MEDIUM_WIN_RATE_THRESHOLD:
        decision = "MEDIUM CONFIDENCE"
        quantity = MEDIUM_QUANTITY
    else:
        decision = "LOW CONFIDENCE"
        quantity = LOW_QUANTITY

    log.info("Selected Quantity : %s", quantity)
    log.info("Decision : %s", decision)
    return quantity


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def get_position_size() -> int:
    """Return the quantity to attach to the next approved trade.

    This function reads the latest completed trades from DuckDB exactly once,
    calculates the rolling win rate, and returns the configured quantity.

    If any database or unexpected error occurs, the exception is logged and
    ``DEFAULT_QUANTITY`` is returned so the live engine keeps running.

    Returns
    -------
    int
        One of ``HIGH_QUANTITY``, ``MEDIUM_QUANTITY``, ``LOW_QUANTITY``, or
        ``DEFAULT_QUANTITY`` when no completed trades exist.
    """
    start = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()

    log.info("Timestamp : %s", timestamp)
    log.info("Rolling Window : %s", ROLLING_WINDOW)

    try:
        df = _fetch_latest_completed_trades(ROLLING_WINDOW)
        metrics = _compute_rolling_metrics(df)

        log.info("Trades Considered : %s", metrics.total)
        log.info("Wins : %s", metrics.wins)
        log.info("Losses : %s", metrics.losses)
        log.info("Rolling Win Rate : %.4f", metrics.win_rate)

        if metrics.total == 0:
            quantity = DEFAULT_QUANTITY
            log.info("Selected Quantity : %s", quantity)
            log.info("Decision : DEFAULT (no completed trades)")
        else:
            quantity = determine_position_size(metrics.win_rate)

    except Exception as exc:
        log.exception("Rolling Position Sizing Engine failed, returning default quantity: %s", exc)
        quantity = DEFAULT_QUANTITY
        log.info("Selected Quantity : %s", quantity)
        log.info("Decision : DEFAULT (runtime error fallback)")

    elapsed = time.perf_counter() - start
    log.info("Processing Time : %.4fs", elapsed)
    log.info("Final Quantity : %s", quantity)

    return int(quantity)
