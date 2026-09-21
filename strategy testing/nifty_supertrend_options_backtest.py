#!/usr/bin/env python3
"""
nifty_supertrend_options_backtest.py

Event-driven, look-ahead-bias-free backtester for a NIFTY Supertrend-based
3-leg monthly-expiry option spread.

Strategy (unchanged):
  LONG signal  -> BUY ATM CE, SELL ATM PE, BUY ITM PE
  SHORT signal -> BUY ATM PE, SELL ATM CE, BUY ITM CE

Key correctness features:
  * Entry/exit at the OPEN of the NEXT candle after the signal is confirmed.
  * Monthly expiry is inferred from actual option-chain data on the entry date.
  * ATM and ITM strikes are selected only from NIFTY entry price, strike interval,
    configured offset, and actual listed contracts.  No liquidity logic.
  * All option prices are the latest observation <= decision timestamp.
  * Point-by-point P&L uses NIFTY 15m timestamps as master timeline; each option
    leg is valued with the latest snapshot <= that NIFTY timestamp.
  * SL detection uses intrabar spot High/Low for NIFTY-point SL and option
    High/Low for a conservative rupee SL estimate.
  * Historical NIFTY lot sizes are configurable and validated.

Data limitations are reported explicitly in the Validation and Summary sheets.
"""

from __future__ import annotations

import calendar
import glob
import json
import logging
import os
import re
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------


@dataclass
class BacktestConfig:
    """All configurable parameters for the backtest."""

    # Paths
    trades_excel: str = r"E:\strategy testing\trades for testing.xlsx"
    spot_csv: str = r"E:\strategy testing\NIFTY_SPOT_15M_2021_LATEST.csv"
    option_data_root: str = r"E:\option data"
    output_dir: str = r"E:\strategy testing"
    output_name: str = "nifty_supertrend_options_backtest"

    # Signal mapping in the Excel
    signal_sheet: str = "Sheet1"
    signal_type_long: str = "UP"      # maps to LONG
    signal_type_short: str = "DOWN"   # maps to SHORT

    # Strike selection
    strike_interval_default: int = 50
    itm_offset_min: int = 5
    itm_offset_max: int = 10
    itm_offset_default: int = 8

    # Execution
    entry_price_mode: str = "OPEN"    # OPEN | CLOSE | HIGH | LOW | MID | LTP
    exit_price_mode: str = "OPEN"
    sl_execution_mode: str = "ESTIMATED_SL_PRICE"   # ESTIMATED_SL_PRICE | NEXT_OPEN

    # Costs
    qty_lots: int = 1
    brokerage_per_trade_side: float = 20.0
    charges_per_trade_pct: float = 0.0

    # Historical lot size table (date_from -> lot_size)
    lot_size_table: Dict[date, int] = field(
        default_factory=lambda: {
            date(1900, 1, 1): 75,
            date(2023, 4, 1): 50,
        }
    )

    # Analysis
    point_step: int = 10
    point_max_move: int = 300
    sl_rupee_values: List[float] = field(
        default_factory=lambda: [500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000, 5000]
    )
    sl_point_values: List[int] = field(
        default_factory=lambda: [25, 50, 75, 100, 125, 150, 175, 200, 250, 300]
    )


# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("NiftySTOptionsBacktest")


# ---------------------------------------------------------------------------
# LOOK-AHEAD AUDIT LOG
# ---------------------------------------------------------------------------

_PRICE_AUDIT_LOG: List[Dict] = []


def clear_price_audit() -> None:
    """Reset the audit log before a backtest run."""
    global _PRICE_AUDIT_LOG
    _PRICE_AUDIT_LOG = []


def record_price_audit(
    trade_id: int,
    leg: str,
    decision_timestamp: datetime,
    used_timestamp: Optional[datetime],
    context: str,
) -> None:
    """Record every option price lookup for later look-ahead verification."""
    global _PRICE_AUDIT_LOG
    _PRICE_AUDIT_LOG.append({
        "trade_id": trade_id,
        "leg": leg,
        "decision_timestamp": decision_timestamp,
        "used_timestamp": used_timestamp,
        "context": context,
    })


def check_look_ahead_audit() -> List[Dict]:
    """Return all records where the used option timestamp is after the decision timestamp."""
    violations = []
    for rec in _PRICE_AUDIT_LOG:
        if rec["used_timestamp"] is not None and rec["used_timestamp"] > rec["decision_timestamp"]:
            violations.append(rec)
    return violations


# ---------------------------------------------------------------------------
# DATA LOADERS
# ---------------------------------------------------------------------------


def load_signals(excel_path: str, sheet_name: str = "Sheet1") -> pd.DataFrame:
    """Load the reference signal/trade Excel and normalise column names."""
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    df.columns = [c.strip().lower() for c in df.columns]
    for col in ["signal_change_dt", "entry_dt", "exit_dt", "max_high_dt", "min_low_dt"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def load_spot(spot_csv: str) -> pd.DataFrame:
    """Load NIFTY spot/futures 15-minute CSV and return a clean DataFrame."""
    df = pd.read_csv(spot_csv)
    df.columns = [c.strip().lower() for c in df.columns]

    if "datetime" in df.columns:
        dt = pd.to_datetime(df["datetime"], errors="coerce")
    elif "date" in df.columns and "time" in df.columns:
        dt = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str),
            format="%d-%m-%Y %H:%M",
            errors="coerce",
        )
    else:
        raise ValueError(f"Spot CSV must have 'datetime' or 'date'+'time': {spot_csv}")

    df = df.drop(columns=[c for c in ["datetime", "date", "time"] if c in df.columns], errors="ignore")
    df["datetime"] = dt
    df = df.dropna(subset=["datetime"])
    df = df.set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.between_time("09:00", "15:45")
    for col in ["open", "high", "low", "close"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.ffill()
    return df[["open", "high", "low", "close"]]


def _normalise_option_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common spelling/space variants to canonical column names."""
    mapping = {}
    for c in df.columns:
        key = str(c).strip().lower().replace(" ", "").replace("_", "")
        if "ticker" in key or "symbol" in key:
            mapping[c] = "Ticker"
        elif "date" in key and "time" not in key and "datetime" not in key:
            mapping[c] = "Date"
        elif "time" in key and "datetime" not in key:
            mapping[c] = "Time"
        elif "openinterest" in key or "oi" == key:
            mapping[c] = "OpenInterest"
        elif "open" in key:
            mapping[c] = "Open"
        elif "high" in key:
            mapping[c] = "High"
        elif "low" in key:
            mapping[c] = "Low"
        elif "close" in key:
            mapping[c] = "Close"
        elif "volume" in key:
            mapping[c] = "Volume"
    return df.rename(columns=mapping)


def find_option_csv(date_obj: date, option_root: str) -> Optional[str]:
    """Glob for an option CSV for the given date under option_data_root."""
    date_str = date_obj.strftime("%d%m%Y")
    pattern = os.path.join(option_root, "**", f"*{date_str}.csv")
    matches = glob.glob(pattern, recursive=True)
    matches = [m for m in matches if not m.endswith(".tmp.csv")]
    return min(matches, key=len) if matches else None


def _read_option_csv_chunked(path: str, ticker_filter: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    Read a possibly large option CSV in chunks to avoid OOM.
    Optionally filter to one ticker while reading to keep memory tiny.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            first = f.readline()
        has_header = "ticker" in first.lower() or "date" in first.lower() or "open" in first.lower()

        chunks = []
        if has_header:
            reader = pd.read_csv(path, engine="c", on_bad_lines="skip", chunksize=50000, low_memory=False)
        else:
            reader = pd.read_csv(path, header=None, engine="c", on_bad_lines="skip", chunksize=50000, low_memory=False)
            standard = ["Ticker", "Date", "Time", "Open", "High", "Low", "Close", "Volume", "OpenInterest"]

        for raw in reader:
            if not has_header:
                raw.columns = standard[: len(raw.columns)]
            df = _normalise_option_columns(raw)
            if "Ticker" not in df.columns:
                continue
            df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
            df = df[df["Ticker"].str.startswith("NIFTY")]
            if df.empty:
                continue
            df = df[df["Ticker"] != "TICKER"]
            if ticker_filter:
                df = df[df["Ticker"] == ticker_filter]
                if df.empty:
                    continue
            for col in ["Open", "High", "Low", "Close", "Volume", "OpenInterest"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            if "Date" in df.columns and "Time" in df.columns:
                df["timestamp"] = pd.to_datetime(
                    df["Date"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip(),
                    dayfirst=True,
                    errors="coerce",
                )
            else:
                df["timestamp"] = pd.NaT
            df = df.dropna(subset=["timestamp"])
            if not df.empty:
                chunks.append(df)
        if not chunks:
            return None
        return pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["Ticker", "timestamp"], keep="last")
    except Exception as e:
        logger.error(f"Failed to load option CSV {path}: {e}")
        return None


def load_option_day(
    date_obj: date,
    option_root: str,
    ticker_filter: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """
    Load one day's option chain CSV.
    ticker_filter=None loads all NIFTY tickers (used for strike/expiry discovery).
    ticker_filter='...' loads only that ticker (used for price series).
    """
    path = find_option_csv(date_obj, option_root)
    if not path:
        return None
    return _read_option_csv_chunked(path, ticker_filter=ticker_filter)


# ---------------------------------------------------------------------------
# EXPIRY / CALENDAR — DATA DRIVEN
# ---------------------------------------------------------------------------


MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

_EXPIRY_RE = re.compile(r"^NIFTY(\d{2})([A-Z]{3})(\d{2})")


def extract_expiry_date_from_ticker(ticker: str) -> Optional[date]:
    """Parse the expiry date embedded in a NIFTY option ticker."""
    m = _EXPIRY_RE.match(ticker)
    if not m:
        return None
    day = int(m.group(1))
    month = MONTH_MAP.get(m.group(2))
    year = 2000 + int(m.group(3))
    if month is None:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def get_all_expiries(option_chain: pd.DataFrame) -> List[date]:
    """Return sorted unique expiry dates present in the option chain."""
    if option_chain is None or option_chain.empty:
        return []
    expiries = option_chain["Ticker"].apply(extract_expiry_date_from_ticker).dropna().unique()
    return sorted(set(d for d in expiries if isinstance(d, date)))


def get_monthly_expiry(entry_date: date, option_chain: pd.DataFrame) -> Tuple[Optional[date], str]:
    """
    Determine the correct monthly expiry from actual option-chain data.
    The monthly expiry of a month is the last expiry date in that calendar month.
    """
    all_expiries = get_all_expiries(option_chain)
    if not all_expiries:
        return None, "no expiries found in option chain"

    month_end: Dict[Tuple[int, int], date] = {}
    for e in all_expiries:
        key = (e.year, e.month)
        if key not in month_end or e > month_end[key]:
            month_end[key] = e

    current_key = (entry_date.year, entry_date.month)
    current_monthly = month_end.get(current_key)

    if current_monthly and entry_date <= current_monthly:
        return current_monthly, f"current month monthly expiry {current_monthly}"

    ny, nm = (entry_date.year, entry_date.month + 1)
    if nm > 12:
        nm = 1
        ny += 1
    next_key = (ny, nm)
    next_monthly = month_end.get(next_key)
    if next_monthly:
        return next_monthly, f"rolled to next month monthly expiry {next_monthly}"

    future = [e for e in all_expiries if e >= entry_date]
    if future:
        return future[0], f"fallback to first available expiry {future[0]}"
    return None, "no suitable monthly expiry found"


# ---------------------------------------------------------------------------
# TICKER / STRIKE UTILITIES
# ---------------------------------------------------------------------------


_STRIKE_RE = re.compile(r"^NIFTY\d+[A-Z]{3}\d{2}(\d+)(CE|PE)\.NFO$")


def parse_nifty_option_ticker(ticker: str) -> Optional[Tuple[date, int, str]]:
    """Return (expiry_date, strike, option_type) for a NIFTY option ticker."""
    exp = extract_expiry_date_from_ticker(ticker)
    if exp is None:
        return None
    m = _STRIKE_RE.match(ticker)
    if not m:
        return None
    return exp, int(m.group(1)), m.group(2)


def get_available_strikes(option_chain: pd.DataFrame, expiry: date, opt_type: str) -> List[int]:
    """Return sorted unique strikes for a given expiry and option type."""
    prefix = expiry.strftime("%d%b%y").upper()
    mask = option_chain["Ticker"].str.startswith(f"NIFTY{prefix}") & option_chain["Ticker"].str.endswith(
        f"{opt_type}.NFO"
    )
    strikes = option_chain.loc[mask, "Ticker"].apply(
        lambda t: parse_nifty_option_ticker(t)[1] if parse_nifty_option_ticker(t) else None
    )
    return sorted({int(s) for s in strikes.dropna().unique()})


def detect_strike_interval(strikes: List[int]) -> int:
    """Infer the strike interval from a sorted strike list."""
    if len(strikes) < 2:
        return 50
    gaps = [strikes[i + 1] - strikes[i] for i in range(len(strikes) - 1) if strikes[i + 1] > strikes[i]]
    return int(np.median(gaps)) if gaps else 50


def get_atm_strike(nifty_price: float, available_strikes: List[int], strike_interval: int) -> Tuple[int, str]:
    """
    Round NIFTY price to the nearest available strike deterministically.
    Tie-break goes to the higher strike.
    """
    if available_strikes:
        atm = min(available_strikes, key=lambda s: (abs(s - nifty_price), -(s - nifty_price)))
        reason = f"nearest listed strike to NIFTY={nifty_price:.2f}"
    else:
        atm = int(round(nifty_price / strike_interval) * strike_interval)
        reason = f"rounded to interval {strike_interval}"
    return atm, reason


def get_protective_strike(
    direction: str,
    atm_strike: int,
    offset: int,
    available_strikes: List[int],
    strike_interval: int,
) -> Tuple[Optional[int], str]:
    """
    Select the ITM protective strike using the EXACT configured offset.
    No liquidity checks.  If the exact contract is missing, report MISSING_CONTRACT.
    """
    if direction == "LONG":
        target = atm_strike - offset * strike_interval
        opt_type = "PE"
    else:
        target = atm_strike + offset * strike_interval
        opt_type = "CE"

    if target in available_strikes:
        return target, f"ITM {opt_type} at offset {offset} strike {target}"

    return None, f"MISSING_CONTRACT: required ITM {opt_type} strike {target} not available"


# ---------------------------------------------------------------------------
# LOT SIZE
# ---------------------------------------------------------------------------


def validate_lot_size_table(config: BacktestConfig) -> None:
    """Ensure the lot-size table has a sensible default and is non-empty."""
    if not config.lot_size_table:
        raise ValueError("lot_size_table is empty")
    if date(1900, 1, 1) not in config.lot_size_table:
        raise ValueError("lot_size_table must have a default entry at 1900-01-01")


def get_lot_size(trade_date: date, config: BacktestConfig) -> int:
    """Return the applicable NIFTY lot size for a trade date."""
    applicable = config.lot_size_table.get(date(1900, 1, 1), 75)
    for d_from, size in sorted(config.lot_size_table.items()):
        if trade_date >= d_from:
            applicable = size
    return applicable


# ---------------------------------------------------------------------------
# EXECUTION PRICING
# ---------------------------------------------------------------------------


def get_exec_price(row: Optional[pd.Series], mode: str) -> Optional[float]:
    """Return the execution price from an option row given a mode."""
    if row is None or row.empty:
        return None
    mode = mode.upper()
    if mode == "OPEN":
        return float(row["Open"])
    if mode == "CLOSE" or mode == "LTP":
        return float(row["Close"])
    if mode == "HIGH":
        return float(row["High"])
    if mode == "LOW":
        return float(row["Low"])
    if mode == "MID":
        return (float(row["High"]) + float(row["Low"])) / 2.0
    return float(row["Open"])


# ---------------------------------------------------------------------------
# CENTRALISED PRICE LOOKUP
# ---------------------------------------------------------------------------


def get_latest_valid_observation(
    df: pd.DataFrame,
    timestamp: datetime,
) -> Tuple[Optional[pd.Series], Optional[datetime]]:
    """
    Return the latest option row whose timestamp is <= the requested timestamp,
    plus the actual timestamp used.  Never looks ahead.
    """
    if df is None or df.empty:
        return None, None
    if "timestamp" not in df.columns:
        return None, None
    sub = df[df["timestamp"] <= timestamp]
    if sub.empty:
        return None, None
    row = sub.iloc[-1]
    return row, row["timestamp"]


def get_first_observation_after(
    df: pd.DataFrame,
    timestamp: datetime,
) -> Tuple[Optional[pd.Series], Optional[datetime]]:
    """
    Return the first option row whose timestamp is strictly after the requested
    timestamp.  Used for NEXT_OPEN SL execution.
    """
    if df is None or df.empty:
        return None, None
    if "timestamp" not in df.columns:
        return None, None
    sub = df[df["timestamp"] > timestamp]
    if sub.empty:
        return None, None
    row = sub.iloc[0]
    return row, row["timestamp"]


# ---------------------------------------------------------------------------
# TRADE / LEG DATA CLASSES
# ---------------------------------------------------------------------------


@dataclass
class Leg:
    action: str          # BUY or SELL
    opt_type: str          # CE or PE
    strike: int
    expiry: date
    ticker: str
    qty_lots: int
    lot_size: int
    entry_price: float
    exit_price: float = np.nan

    @property
    def gross_pnl(self) -> float:
        if np.isnan(self.exit_price):
            return np.nan
        if self.action == "BUY":
            return (self.exit_price - self.entry_price) * self.qty_lots * self.lot_size
        return (self.entry_price - self.exit_price) * self.qty_lots * self.lot_size

    @property
    def entry_turnover(self) -> float:
        return self.entry_price * self.qty_lots * self.lot_size

    @property
    def exit_turnover(self) -> float:
        return self.exit_price * self.qty_lots * self.lot_size if not np.isnan(self.exit_price) else 0.0


@dataclass
class Trade:
    trade_id: int
    signal: str                         # LONG or SHORT
    signal_datetime: datetime
    entry_datetime: datetime
    exit_datetime: datetime
    entry_nifty: float
    exit_nifty: float
    expiry: date
    dte_at_entry: int
    itm_offset_used: int
    legs: List[Leg]
    leg_series: Dict[str, pd.DataFrame] = field(default_factory=dict)
    mfe_nifty: float = np.nan
    mae_nifty: float = np.nan
    mfe_option_close: float = np.nan
    mae_option_close: float = np.nan
    mfe_option_intrabar: float = np.nan
    mae_option_intrabar: float = np.nan
    gross_pnl: float = np.nan
    brokerage: float = 0.0
    charges: float = 0.0
    net_pnl: float = np.nan
    exit_reason: str = "SUPERTREND_REVERSAL"
    sl_hit: bool = False
    sl_trigger_timestamp: Optional[datetime] = None
    sl_trigger_nifty: float = np.nan
    holding_minutes: float = np.nan
    selection_reason: str = ""


# ---------------------------------------------------------------------------
# NEXT-CANDLE ENTRY / EXIT
# ---------------------------------------------------------------------------


def get_next_candle_open(spot_df: pd.DataFrame, signal_time: datetime) -> Tuple[datetime, float]:
    """
    Find the first spot candle that starts strictly after signal_time and
    return its timestamp and OPEN price.
    """
    future = spot_df.index[spot_df.index > signal_time]
    if len(future) == 0:
        return signal_time, float(spot_df["close"].iloc[-1])
    t = future[0]
    return t, float(spot_df["open"].loc[t])


# ---------------------------------------------------------------------------
# STRATEGY BUILDER
# ---------------------------------------------------------------------------


def build_strategy_legs(
    direction: str,
    entry_time: datetime,
    entry_nifty: float,
    option_chain: pd.DataFrame,
    config: BacktestConfig,
    trade_id: int,
) -> Tuple[Optional[List[Leg]], int, str, date]:
    """Build the three legs for a trade using the configured exact ITM offset."""
    expiry, expiry_reason = get_monthly_expiry(entry_time.date(), option_chain)
    if expiry is None:
        return None, config.itm_offset_default, f"Expiry error: {expiry_reason}", date(1900, 1, 1)

    if direction == "LONG":
        atm_type, short_type, prot_type = "CE", "PE", "PE"
    else:
        atm_type, short_type, prot_type = "PE", "CE", "CE"

    atm_strikes = get_available_strikes(option_chain, expiry, atm_type)
    prot_strikes = get_available_strikes(option_chain, expiry, prot_type)
    all_strikes = sorted(set(atm_strikes + prot_strikes))
    strike_interval = detect_strike_interval(all_strikes) if all_strikes else config.strike_interval_default

    atm_strike, atm_reason = get_atm_strike(entry_nifty, atm_strikes, strike_interval)

    prot_strike, prot_reason = get_protective_strike(
        direction=direction,
        atm_strike=atm_strike,
        offset=config.itm_offset_default,
        available_strikes=prot_strikes,
        strike_interval=strike_interval,
    )

    itm_offset_used = config.itm_offset_default

    selection_reason = (
        f"Expiry={expiry} ({expiry_reason}); Interval={strike_interval}; "
        f"ATM={atm_strike} ({atm_reason}); Protective={prot_strike} ({prot_reason}); "
        f"ITM_OFFSET_USED={itm_offset_used}"
    )

    if prot_strike is None:
        return None, itm_offset_used, selection_reason, expiry

    lot_size = get_lot_size(entry_time.date(), config)
    prefix = expiry.strftime("%d%b%y").upper()

    def make_leg(action: str, opt_type: str, strike: int, leg_name: str) -> Optional[Leg]:
        ticker = f"NIFTY{prefix}{strike}{opt_type}.NFO"
        if ticker not in option_chain["Ticker"].values:
            return None
        sub = option_chain[option_chain["Ticker"] == ticker]
        row, used_ts = get_latest_valid_observation(sub, entry_time)
        record_price_audit(
            trade_id=trade_id,
            leg=leg_name,
            decision_timestamp=entry_time,
            used_timestamp=used_ts,
            context=f"entry {action} {opt_type} strike {strike}",
        )
        if row is None:
            return None
        price = get_exec_price(row, config.entry_price_mode)
        if price is None or np.isnan(price):
            return None
        return Leg(
            action=action,
            opt_type=opt_type,
            strike=strike,
            expiry=expiry,
            ticker=ticker,
            qty_lots=config.qty_lots,
            lot_size=lot_size,
            entry_price=price,
        )

    if direction == "LONG":
        leg1 = make_leg("BUY", "CE", atm_strike, "CE")
        leg2 = make_leg("SELL", "PE", atm_strike, "SHORT_PE")
        leg3 = make_leg("BUY", "PE", prot_strike, "PROTECTIVE_PE")
    else:
        leg1 = make_leg("BUY", "PE", atm_strike, "PE")
        leg2 = make_leg("SELL", "CE", atm_strike, "SHORT_CE")
        leg3 = make_leg("BUY", "CE", prot_strike, "PROTECTIVE_CE")

    if any(l is None for l in (leg1, leg2, leg3)):
        return None, itm_offset_used, selection_reason + " | one or more legs missing", expiry

    return [leg1, leg2, leg3], itm_offset_used, selection_reason, expiry


# ---------------------------------------------------------------------------
# OPTION PRICE SERIES
# ---------------------------------------------------------------------------


def get_leg_price_series(
    ticker: str,
    start: datetime,
    end: datetime,
    option_root: str,
) -> pd.DataFrame:
    """Load option OHLCV rows for one ticker across [start, end]."""
    rows = []
    current = start.date()
    while current <= end.date():
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue
        df = load_option_day(current, option_root, ticker_filter=ticker)
        if df is not None and not df.empty:
            sub = df[["timestamp", "Open", "High", "Low", "Close", "Volume", "OpenInterest"]]
            if not sub.empty:
                rows.append(sub)
        current += timedelta(days=1)
    if not rows:
        return pd.DataFrame(columns=["timestamp", "Open", "High", "Low", "Close", "Volume", "OpenInterest"])
    df = pd.concat(rows, ignore_index=True)
    df = df.drop_duplicates(subset=["timestamp"], keep="last")
    df = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]
    return df.sort_values("timestamp").reset_index(drop=True)


# ---------------------------------------------------------------------------
# POINT-BY-POINT P&L
# ---------------------------------------------------------------------------


def _leg_role_name(leg: Leg, direction: str) -> str:
    """Return generic role names for the 3 legs."""
    if direction == "LONG":
        if leg.action == "BUY" and leg.opt_type == "CE":
            return "ce"
        if leg.action == "SELL" and leg.opt_type == "PE":
            return "short"
        if leg.action == "BUY" and leg.opt_type == "PE":
            return "protective"
    else:
        if leg.action == "BUY" and leg.opt_type == "PE":
            return "short_bought"
        if leg.action == "SELL" and leg.opt_type == "CE":
            return "short"
        if leg.action == "BUY" and leg.opt_type == "CE":
            return "protective"
    return "other"


def calculate_pointwise_pnl(
    trade: Trade,
    spot_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build point-by-point P&L using NIFTY 15m observation timestamps as master.
    For each NIFTY timestamp, each option leg is valued with the latest available
    snapshot <= that timestamp.  No future option observations are used.
    """
    if not trade.leg_series:
        return pd.DataFrame()

    # Master timeline: NIFTY spot timestamps within [entry, exit]
    mask = (spot_df.index >= trade.entry_datetime) & (spot_df.index <= trade.exit_datetime)
    master = spot_df.index[mask]
    if len(master) == 0:
        return pd.DataFrame()

    initial_premium = sum(leg.entry_price * leg.qty_lots * leg.lot_size for leg in trade.legs)

    rows = []
    for t in master:
        cur = float(spot_df.loc[t, "close"])
        high = float(spot_df.loc[t, "high"])
        low = float(spot_df.loc[t, "low"])
        if np.isnan(cur):
            continue

        if trade.signal == "LONG":
            nifty_move = cur - trade.entry_nifty
            adverse_intrabar = trade.entry_nifty - low
        else:
            nifty_move = trade.entry_nifty - cur
            adverse_intrabar = high - trade.entry_nifty

        row: Dict = {
            "trade_id": trade.trade_id,
            "signal": trade.signal,
            "sample_time": t,
            "entry_nifty": trade.entry_nifty,
            "current_nifty": cur,
            "nifty_move": nifty_move,
            "nifty_adverse_intrabar": adverse_intrabar,
            "dte": (trade.expiry - t.date()).days,
            "time_from_entry": (t - trade.entry_datetime).total_seconds() / 60.0,
        }

        strategy_close = 0.0
        strategy_worst = 0.0
        missing_leg = False
        for leg in trade.legs:
            df = trade.leg_series[leg.ticker]
            opt_row, used_ts = get_latest_valid_observation(df, t)
            record_price_audit(
                trade_id=trade.trade_id,
                leg=_leg_role_name(leg, trade.signal),
                decision_timestamp=t,
                used_timestamp=used_ts,
                context="pointwise valuation",
            )
            if opt_row is None:
                missing_leg = True
                continue

            close_price = float(opt_row["Close"])
            high_price = float(opt_row["High"])
            low_price = float(opt_row["Low"])
            qty = leg.qty_lots * leg.lot_size

            if leg.action == "BUY":
                close_pnl = (close_price - leg.entry_price) * qty
                worst_pnl = (low_price - leg.entry_price) * qty
            else:
                close_pnl = (leg.entry_price - close_price) * qty
                worst_pnl = (leg.entry_price - high_price) * qty

            role = _leg_role_name(leg, trade.signal)
            if role == "ce":
                row["ce_price"] = close_price
                row["ce_pnl"] = close_pnl
            elif role == "short":
                row["short_price"] = close_price
                row["short_pnl"] = close_pnl
            elif role in ("protective", "short_bought"):
                row["protective_price"] = close_price
                row["protective_pnl"] = close_pnl

            strategy_close += close_pnl
            strategy_worst += worst_pnl

        if missing_leg:
            row["strategy_pnl_close"] = np.nan
            row["strategy_intrabar_estimate"] = np.nan
            row["strategy_pnl_pct"] = np.nan
        else:
            row["strategy_pnl_close"] = strategy_close
            row["strategy_intrabar_estimate"] = strategy_worst
            row["strategy_pnl_pct"] = (strategy_close / initial_premium * 100) if initial_premium else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


# ---------------------------------------------------------------------------
# MFE / MAE
# ---------------------------------------------------------------------------


def calculate_mfe_mae(trade: Trade, spot_df: pd.DataFrame, pointwise: pd.DataFrame):
    """Compute NIFTY and option MFE/MAE using intrabar high/low for NIFTY."""
    if not spot_df.empty:
        window = spot_df[(spot_df.index >= trade.entry_datetime) & (spot_df.index <= trade.exit_datetime)]
        if not window.empty:
            entry = trade.entry_nifty
            if trade.signal == "LONG":
                trade.mfe_nifty = float(np.max(window["high"].values - entry))
                trade.mae_nifty = float(np.max(entry - window["low"].values))
            else:
                trade.mfe_nifty = float(np.max(entry - window["low"].values))
                trade.mae_nifty = float(np.max(window["high"].values - entry))

    if not pointwise.empty:
        trade.mfe_option_close = float(pointwise["strategy_pnl_close"].max())
        trade.mae_option_close = float(-pointwise["strategy_pnl_close"].min())
        trade.mfe_option_intrabar = float(pointwise["strategy_intrabar_estimate"].max())
        trade.mae_option_intrabar = float(-pointwise["strategy_intrabar_estimate"].min())


# ---------------------------------------------------------------------------
# STOP-LOSS SIMULATION
# ---------------------------------------------------------------------------


def _compute_pnl_from_prices(legs: List[Leg], prices: Dict[str, float]) -> float:
    """Compute combined strategy P&L given exit prices for each leg ticker."""
    total = 0.0
    for leg in legs:
        price = prices.get(leg.ticker)
        if price is None or np.isnan(price):
            return np.nan
        qty = leg.qty_lots * leg.lot_size
        if leg.action == "BUY":
            total += (price - leg.entry_price) * qty
        else:
            total += (leg.entry_price - price) * qty
    return total


def simulate_sl_exit(
    pointwise: pd.DataFrame,
    trade: Trade,
    config: BacktestConfig,
    sl_rupee: Optional[float] = None,
    sl_points: Optional[float] = None,
) -> Tuple[datetime, float, float, str, Optional[datetime], float]:
    """
    Walk pointwise rows and detect SL using intrabar estimates.
    Returns (exit_time, close_pnl, intrabar_pnl, reason, sl_trigger_timestamp,
             sl_trigger_nifty).
    """
    if pointwise.empty:
        return trade.exit_datetime, np.nan, np.nan, "MISSING_DATA", None, np.nan

    df = pointwise.sort_values("sample_time").reset_index(drop=True)
    for _, row in df.iterrows():
        t = row["sample_time"]
        if sl_rupee is not None and not np.isnan(row["strategy_intrabar_estimate"]) and row["strategy_intrabar_estimate"] <= -sl_rupee:
            close_pnl = float(row["strategy_pnl_close"])
            worst_pnl = float(row["strategy_intrabar_estimate"])
            trigger_ts = t
            trigger_nifty = np.nan

            if config.sl_execution_mode == "NEXT_OPEN":
                next_prices = {}
                for leg in trade.legs:
                    nxt, _ = get_first_observation_after(trade.leg_series[leg.ticker], t)
                    if nxt is not None:
                        next_prices[leg.ticker] = float(nxt["Open"])
                exit_pnl = _compute_pnl_from_prices(trade.legs, next_prices)
                if not np.isnan(exit_pnl):
                    close_pnl = exit_pnl

            return t, close_pnl, worst_pnl, "SL_RUPEE", trigger_ts, trigger_nifty

        if sl_points is not None and not np.isnan(row["nifty_adverse_intrabar"]) and row["nifty_adverse_intrabar"] >= sl_points:
            close_pnl = float(row["strategy_pnl_close"])
            worst_pnl = float(row["strategy_intrabar_estimate"])
            trigger_ts = t
            trigger_nifty = trade.entry_nifty - sl_points if trade.signal == "LONG" else trade.entry_nifty + sl_points

            if config.sl_execution_mode == "NEXT_OPEN":
                next_prices = {}
                for leg in trade.legs:
                    nxt, _ = get_first_observation_after(trade.leg_series[leg.ticker], t)
                    if nxt is not None:
                        next_prices[leg.ticker] = float(nxt["Open"])
                exit_pnl = _compute_pnl_from_prices(trade.legs, next_prices)
                if not np.isnan(exit_pnl):
                    close_pnl = exit_pnl

            return t, close_pnl, worst_pnl, "SL_POINTS", trigger_ts, trigger_nifty

    last = df.iloc[-1]
    return trade.exit_datetime, float(last["strategy_pnl_close"]), float(last["strategy_intrabar_estimate"]), "SUPERTREND_REVERSAL", None, np.nan


# ---------------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------------


def trade_metrics(trades: List[Trade]) -> Dict[str, float]:
    pnls = np.array([t.net_pnl for t in trades if not np.isnan(t.net_pnl)])
    if len(pnls) == 0:
        return {}
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(losses.sum()) if len(losses) else 0.0
    avg_win = float(wins.mean()) if len(wins) else np.nan
    avg_loss = float(losses.mean()) if len(losses) else np.nan
    pf = gross_profit / abs(gross_loss) if gross_loss != 0 else np.nan
    expectancy = float(pnls.mean()) if len(pnls) else np.nan
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cum)
    max_dd = float(np.min(cum - peak)) if len(cum) else 0.0
    sharpe = float(pnls.mean() / np.std(pnls) * np.sqrt(len(pnls))) if len(pnls) > 1 and np.std(pnls) > 0 else np.nan
    return {
        "total_trades": len(trades),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_%": len(wins) / len(pnls) * 100,
        "gross_pnl": gross_profit + gross_loss,
        "net_pnl": float(pnls.sum()),
        "avg_trade": float(pnls.mean()),
        "avg_profit": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": pf,
        "expectancy": expectancy,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
    }


# ---------------------------------------------------------------------------
# LOOK-AHEAD AUDIT
# ---------------------------------------------------------------------------


def run_look_ahead_audit(issues: Dict) -> None:
    """Verify every option price used was available at or before its decision timestamp."""
    violations = check_look_ahead_audit()
    issues["look_ahead_violations"] = len(violations)
    issues["look_ahead_details"] = violations
    if violations:
        logger.error(f"LOOK-AHEAD BIAS DETECTED: {len(violations)} violations")
        for v in violations[:5]:
            logger.error(f"  {v}")


# ---------------------------------------------------------------------------
# BACKTEST LOOP
# ---------------------------------------------------------------------------


def run_backtest(config: BacktestConfig) -> Tuple[List[Trade], pd.DataFrame, pd.DataFrame, Dict]:
    logger.info("Starting NIFTY Supertrend option backtest...")
    validate_lot_size_table(config)
    clear_price_audit()

    logger.info("Loading signals and spot data...")
    signals = load_signals(config.trades_excel, config.signal_sheet)
    spot_df = load_spot(config.spot_csv)

    trades: List[Trade] = []
    all_pointwise: List[pd.DataFrame] = []
    validation_rows: List[Dict] = []
    issues = {
        "invalid_signals": [],
        "missing_option_csv": [],
        "missing_contract": [],
        "missing_option_observations": [],
        "look_ahead_violations": 0,
        "entry_nifty_mismatch": [],
        "look_ahead_details": [],
    }

    for idx, row in signals.iterrows():
        trade_id = idx + 1
        raw_signal = str(row["signal_type"]).strip().upper()
        if raw_signal == config.signal_type_long:
            signal = "LONG"
        elif raw_signal == config.signal_type_short:
            signal = "SHORT"
        else:
            issues["invalid_signals"].append(trade_id)
            logger.warning(f"Trade {trade_id}: invalid signal '{raw_signal}'; skipping.")
            continue

        signal_dt = row["signal_change_dt"]
        entry_dt, entry_nifty = get_next_candle_open(spot_df, signal_dt)
        exit_signal_dt = row["exit_dt"]
        exit_dt, exit_nifty = get_next_candle_open(spot_df, exit_signal_dt)

        excel_entry = float(row.get("entry_close", entry_nifty))
        excel_exit = float(row.get("exit_close", exit_nifty))
        if abs(entry_nifty - excel_entry) > 5:
            issues["entry_nifty_mismatch"].append(trade_id)

        option_chain = load_option_day(entry_dt.date(), config.option_data_root)
        if option_chain is None or option_chain.empty:
            issues["missing_option_csv"].append(entry_dt.date().isoformat())
            logger.warning(f"Trade {trade_id}: no option CSV for {entry_dt.date()}; skipping.")
            continue

        legs, itm_offset_used, selection_reason, expiry = build_strategy_legs(
            direction=signal,
            entry_time=entry_dt,
            entry_nifty=entry_nifty,
            option_chain=option_chain,
            config=config,
            trade_id=trade_id,
        )

        if legs is None:
            issues["missing_contract"].append(trade_id)
            logger.warning(f"Trade {trade_id}: {selection_reason}; skipping.")
            continue

        dte = (expiry - entry_dt.date()).days

        # Load option series for all 3 legs once
        leg_series = {
            leg.ticker: get_leg_price_series(leg.ticker, entry_dt, exit_dt, config.option_data_root)
            for leg in legs
        }

        trade = Trade(
            trade_id=trade_id,
            signal=signal,
            signal_datetime=signal_dt,
            entry_datetime=entry_dt,
            exit_datetime=exit_dt,
            entry_nifty=entry_nifty,
            exit_nifty=exit_nifty,
            expiry=expiry,
            dte_at_entry=dte,
            itm_offset_used=itm_offset_used,
            legs=legs,
            leg_series=leg_series,
            selection_reason=selection_reason,
        )

        # Exit prices using latest option observation <= exit_dt
        for leg in trade.legs:
            row, used_ts = get_latest_valid_observation(leg_series[leg.ticker], exit_dt)
            record_price_audit(
                trade_id=trade_id,
                leg=_leg_role_name(leg, signal),
                decision_timestamp=exit_dt,
                used_timestamp=used_ts,
                context=f"exit {leg.action} {leg.opt_type} strike {leg.strike}",
            )
            price = get_exec_price(row, config.exit_price_mode) if row is not None else np.nan
            leg.exit_price = float(price) if price is not None else np.nan

        # Costs
        trade.gross_pnl = sum(leg.gross_pnl for leg in trade.legs)
        turnover = sum(leg.entry_turnover + leg.exit_turnover for leg in trade.legs)
        trade.brokerage = 2 * len(trade.legs) * config.brokerage_per_trade_side
        trade.charges = turnover * config.charges_per_trade_pct / 100.0
        trade.net_pnl = trade.gross_pnl - trade.brokerage - trade.charges
        trade.holding_minutes = (exit_dt - entry_dt).total_seconds() / 60.0

        # Point-by-point and MFE/MAE
        pointwise = calculate_pointwise_pnl(trade, spot_df)
        calculate_mfe_mae(trade, spot_df, pointwise)

        if not pointwise.empty:
            all_pointwise.append(pointwise)
        else:
            issues["missing_option_observations"].append(trade_id)

        trades.append(trade)

        # Validation row
        val_entry_option_ts = None
        for leg in legs:
            ts = leg_series[leg.ticker]["timestamp"].min() if not leg_series[leg.ticker].empty else None
            if ts is not None and (val_entry_option_ts is None or ts < val_entry_option_ts):
                val_entry_option_ts = ts

        validation_rows.append({
            "trade_id": trade_id,
            "signal": signal,
            "signal_datetime": signal_dt,
            "signal_candle_close": excel_entry,
            "entry_candle_timestamp": entry_dt,
            "entry_candle_open": entry_nifty,
            "exit_signal_datetime": exit_signal_dt,
            "exit_candle_timestamp": exit_dt,
            "exit_candle_open": exit_nifty,
            "expiry": expiry,
            "dte": dte,
            "atm_strike": legs[0].strike,
            "protective_strike": legs[2].strike,
            "itm_offset_used": itm_offset_used,
            "lot_size": legs[0].lot_size,
            "contract_found": True,
            "entry_option_earliest_ts": val_entry_option_ts,
            "selection_reason": selection_reason,
        })

        logger.info(
            f"Trade {trade_id} ({signal}): entry={entry_nifty:.2f}@{entry_dt}, expiry={expiry}, net={trade.net_pnl:.2f}"
        )

    pointwise_df = pd.concat(all_pointwise, ignore_index=True) if all_pointwise else pd.DataFrame()
    validation_df = pd.DataFrame(validation_rows)
    run_look_ahead_audit(issues)
    logger.info(f"Processed {len(trades)} trades with {len(pointwise_df)} synchronized pointwise observations.")
    return trades, pointwise_df, validation_df, issues


# ---------------------------------------------------------------------------
# EXPORT / REPORT BUILDERS
# ---------------------------------------------------------------------------


def trade_to_rows(trades: List[Trade]) -> pd.DataFrame:
    rows = []
    for t in trades:
        l1, l2, l3 = t.legs
        if t.signal == "LONG":
            ce_leg, short_leg, prot_leg = l1, l2, l3
        else:
            short_leg, ce_leg, prot_leg = l2, l1, l3
        rows.append({
            "trade_id": t.trade_id,
            "signal": t.signal,
            "signal_datetime": t.signal_datetime,
            "entry_datetime": t.entry_datetime,
            "entry_nifty": t.entry_nifty,
            "exit_datetime": t.exit_datetime,
            "exit_nifty": t.exit_nifty,
            "expiry": t.expiry,
            "dte_at_entry": t.dte_at_entry,
            "atm_strike": l1.strike,
            "itm_offset_used": t.itm_offset_used,
            "lot_size": l1.lot_size,
            "ce_strike": ce_leg.strike,
            "ce_type": ce_leg.opt_type,
            "ce_entry": ce_leg.entry_price,
            "ce_exit": ce_leg.exit_price,
            "ce_pnl": ce_leg.gross_pnl,
            "short_strike": short_leg.strike,
            "short_type": short_leg.opt_type,
            "short_entry": short_leg.entry_price,
            "short_exit": short_leg.exit_price,
            "short_pnl": short_leg.gross_pnl,
            "protective_strike": prot_leg.strike,
            "protective_type": prot_leg.opt_type,
            "protective_entry": prot_leg.entry_price,
            "protective_exit": prot_leg.exit_price,
            "protective_pnl": prot_leg.gross_pnl,
            "gross_pnl": t.gross_pnl,
            "brokerage": t.brokerage,
            "charges": t.charges,
            "net_pnl": t.net_pnl,
            "mfe_nifty": t.mfe_nifty,
            "mae_nifty": t.mae_nifty,
            "mfe_option_close": t.mfe_option_close,
            "mae_option_close": t.mae_option_close,
            "mfe_option_intrabar": t.mfe_option_intrabar,
            "mae_option_intrabar": t.mae_option_intrabar,
            "exit_reason": t.exit_reason,
            "sl_hit": t.sl_hit,
            "sl_trigger_timestamp": t.sl_trigger_timestamp,
            "sl_trigger_nifty": t.sl_trigger_nifty,
            "holding_minutes": t.holding_minutes,
            "selection_reason": t.selection_reason,
        })
    return pd.DataFrame(rows)


def build_point_pnl_table(pointwise: pd.DataFrame, step: int, max_move: int,
                          signal_filter: Optional[str] = None) -> pd.DataFrame:
    """Aggregate pointwise rows into NIFTY-move buckets."""
    if pointwise.empty:
        return pd.DataFrame()
    df = pointwise.copy()
    if signal_filter:
        df = df[df["signal"] == signal_filter]
    if df.empty:
        return pd.DataFrame()
    bins = list(range(-max_move, max_move + 1, step))
    if not bins:
        return pd.DataFrame()
    df["bucket"] = pd.cut(df["nifty_move"], bins=bins, include_lowest=True, right=False)
    agg = df.groupby("bucket")["strategy_pnl_close"]
    table = agg.agg(["mean", "median", "min", "max", "count"]).reset_index()
    table["win_%"] = agg.apply(lambda x: (x > 0).mean() * 100).values
    table["p25"] = agg.quantile(0.25).values
    table["p75"] = agg.quantile(0.75).values
    table["nifty_move"] = table["bucket"].apply(lambda b: b.left)
    table = table[["nifty_move", "mean", "median", "p25", "p75", "min", "max", "count", "win_%"]]
    table.columns = ["nifty_move", "avg_pnl", "median_pnl", "p25_pnl", "p75_pnl", "min_pnl", "max_pnl", "n_obs", "win_%"]
    return table.sort_values("nifty_move").reset_index(drop=True)


def _clone_trade_for_sl(t: Trade, exit_dt: datetime, close_pnl: float, reason: str,
                        trigger_ts: Optional[datetime], trigger_nifty: float) -> Trade:
    """Create a shallow copy of a trade with simulated SL exit."""
    t2 = Trade(
        trade_id=t.trade_id,
        signal=t.signal,
        signal_datetime=t.signal_datetime,
        entry_datetime=t.entry_datetime,
        exit_datetime=exit_dt,
        entry_nifty=t.entry_nifty,
        exit_nifty=t.exit_nifty,
        expiry=t.expiry,
        dte_at_entry=t.dte_at_entry,
        itm_offset_used=t.itm_offset_used,
        legs=t.legs,
        leg_series=t.leg_series,
        gross_pnl=close_pnl,
        brokerage=t.brokerage,
        charges=t.charges,
        net_pnl=close_pnl - t.brokerage - t.charges,
        exit_reason=reason,
        sl_hit=(reason in ("SL_RUPEE", "SL_POINTS")),
        sl_trigger_timestamp=trigger_ts,
        sl_trigger_nifty=trigger_nifty,
        holding_minutes=(exit_dt - t.entry_datetime).total_seconds() / 60.0,
    )
    return t2


def run_sl_analysis(trades: List[Trade], pointwise: pd.DataFrame, config: BacktestConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run rupee and point-based SL sweeps."""
    if not trades or pointwise.empty:
        return pd.DataFrame(), pd.DataFrame()

    pw_by_trade = {tid: df for tid, df in pointwise.groupby("trade_id")}

    rupee_rows = []
    for sl in config.sl_rupee_values:
        sim: List[Trade] = []
        for t in trades:
            pw = pw_by_trade.get(t.trade_id, pd.DataFrame())
            exit_dt, close_pnl, worst_pnl, reason, trigger_ts, trigger_nifty = simulate_sl_exit(
                pw, t, config, sl_rupee=sl
            )
            sim.append(_clone_trade_for_sl(t, exit_dt, close_pnl, reason, trigger_ts, trigger_nifty))
        m = trade_metrics(sim)
        hold_times = [t.holding_minutes for t in sim if not np.isnan(t.holding_minutes)]
        rupee_rows.append({
            "sl_rupee": sl,
            "total_trades": m.get("total_trades"),
            "win_rate_%": m.get("win_rate_%"),
            "total_net_pnl": m.get("net_pnl"),
            "avg_trade": m.get("avg_trade"),
            "avg_winner": m.get("avg_profit"),
            "avg_loser": m.get("avg_loss"),
            "profit_factor": m.get("profit_factor"),
            "expectancy": m.get("expectancy"),
            "max_drawdown": m.get("max_drawdown"),
            "sl_hit_%": sum(t.sl_hit for t in sim) / len(sim) * 100,
            "avg_holding_minutes": np.mean(hold_times) if hold_times else np.nan,
            "median_holding_minutes": np.median(hold_times) if hold_times else np.nan,
        })

    point_rows = []
    for pts in config.sl_point_values:
        sim: List[Trade] = []
        option_losses = []
        for t in trades:
            pw = pw_by_trade.get(t.trade_id, pd.DataFrame())
            exit_dt, close_pnl, worst_pnl, reason, trigger_ts, trigger_nifty = simulate_sl_exit(
                pw, t, config, sl_points=pts
            )
            if reason == "SL_POINTS":
                option_losses.append(close_pnl)
            sim.append(_clone_trade_for_sl(t, exit_dt, close_pnl, reason, trigger_ts, trigger_nifty))
        m = trade_metrics(sim)
        hold_times = [t.holding_minutes for t in sim if not np.isnan(t.holding_minutes)]
        point_rows.append({
            "sl_points": pts,
            "total_trades": m.get("total_trades"),
            "win_rate_%": m.get("win_rate_%"),
            "total_net_pnl": m.get("net_pnl"),
            "avg_trade": m.get("avg_trade"),
            "avg_winner": m.get("avg_profit"),
            "avg_loser": m.get("avg_loss"),
            "profit_factor": m.get("profit_factor"),
            "expectancy": m.get("expectancy"),
            "max_drawdown": m.get("max_drawdown"),
            "sl_hit_%": sum(t.sl_hit for t in sim) / len(sim) * 100,
            "avg_option_loss_at_sl": float(np.mean(option_losses)) if option_losses else np.nan,
            "avg_holding_minutes": np.mean(hold_times) if hold_times else np.nan,
            "median_holding_minutes": np.median(hold_times) if hold_times else np.nan,
        })

    return pd.DataFrame(rupee_rows), pd.DataFrame(point_rows)


def build_mfe_mae_df(trades: List[Trade]) -> pd.DataFrame:
    rows = []
    for t in trades:
        rows.append({
            "trade_id": t.trade_id,
            "signal": t.signal,
            "entry_nifty": t.entry_nifty,
            "exit_nifty": t.exit_nifty,
            "mfe_nifty": t.mfe_nifty,
            "mae_nifty": t.mae_nifty,
            "mfe_option_close": t.mfe_option_close,
            "mae_option_close": t.mae_option_close,
            "mfe_option_intrabar": t.mfe_option_intrabar,
            "mae_option_intrabar": t.mae_option_intrabar,
            "net_pnl": t.net_pnl,
        })
    return pd.DataFrame(rows)


def build_dte_analysis(pointwise: pd.DataFrame) -> pd.DataFrame:
    if pointwise.empty:
        return pd.DataFrame()
    df = pointwise.copy()
    df["dte_bucket"] = pd.cut(
        df["dte"], bins=[-1, 2, 5, 10, 20, 999], labels=["0-2", "3-5", "6-10", "11-20", "21+"]
    )
    agg = df.groupby("dte_bucket")["strategy_pnl_close"]
    table = agg.agg(["mean", "median", "min", "max", "count"]).reset_index()
    table["win_%"] = agg.apply(lambda x: (x > 0).mean() * 100).values
    return table


def _identify_robust_sl_range(df: pd.DataFrame, sl_col: str) -> Tuple[str, List[float]]:
    """
    Identify a contiguous SL range where expectancy > 0 and profit factor > 1,
    and flag possible overfitting if neighbouring SLs differ sharply.
    """
    if df.empty or "expectancy" not in df.columns:
        return "insufficient data", []

    df = df.copy().reset_index(drop=True)
    df["eligible"] = (df["expectancy"] > 0) & (df["profit_factor"] > 1.0)
    df["stable"] = False

    # Stability: change in expectancy between adjacent SLs is < 30% of local mean
    for i in range(1, len(df) - 1):
        prev_e = df.loc[i - 1, "expectancy"]
        curr_e = df.loc[i, "expectancy"]
        next_e = df.loc[i + 1, "expectancy"]
        if not np.isnan(prev_e) and not np.isnan(curr_e) and not np.isnan(next_e):
            local_mean = np.mean([abs(prev_e), abs(curr_e), abs(next_e)])
            if local_mean > 0:
                if abs(curr_e - prev_e) / local_mean < 0.30 and abs(curr_e - next_e) / local_mean < 0.30:
                    df.loc[i, "stable"] = True

    eligible = df[df["eligible"] & df["stable"]]
    if eligible.empty:
        eligible = df[df["eligible"]]
    if eligible.empty:
        return "no positive expectancy / PF>1 region", []

    # Find contiguous blocks of eligible SLs
    vals = eligible[sl_col].tolist()
    if not vals:
        return "no stable range", []

    # Simple range: min to max of eligible stable SLs
    robust = [float(eligible[sl_col].min()), float(eligible[sl_col].max())]
    return f"{robust[0]}-{robust[1]}", robust


def _flag_overfitting(df: pd.DataFrame, sl_col: str) -> pd.DataFrame:
    """Flag rows where adjacent expectancy changes are very large relative to local average."""
    df = df.copy().reset_index(drop=True)
    df["overfitting_flag"] = ""
    for i in range(1, len(df) - 1):
        prev_e = df.loc[i - 1, "expectancy"]
        curr_e = df.loc[i, "expectancy"]
        next_e = df.loc[i + 1, "expectancy"]
        if not np.isnan(prev_e) and not np.isnan(curr_e) and not np.isnan(next_e):
            local_mean = np.mean([abs(prev_e), abs(curr_e), abs(next_e)])
            if local_mean > 0:
                change = max(abs(curr_e - prev_e), abs(curr_e - next_e)) / local_mean
                if change > 0.50:
                    df.loc[i, "overfitting_flag"] = "POSSIBLE_OVERFITTING"
    return df


def build_summary_report(
    trades: List[Trade],
    pointwise: pd.DataFrame,
    sl_rupee_df: pd.DataFrame,
    sl_point_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    issues: Dict,
) -> pd.DataFrame:
    long_trades = [t for t in trades if t.signal == "LONG"]
    short_trades = [t for t in trades if t.signal == "SHORT"]
    metrics = trade_metrics(trades)

    exit_reasons = pd.Series([t.exit_reason for t in trades]).value_counts().to_dict()

    lines: List[Tuple[str, object]] = []
    lines.append(("SECTION", "SIGNAL STATISTICS"))
    lines.append(("total_signals", len(trades)))
    lines.append(("long_signals", len(long_trades)))
    lines.append(("short_signals", len(short_trades)))
    lines.append(("invalid_signals", len(issues["invalid_signals"])))
    lines.append(("long_win_rate_%", trade_metrics(long_trades).get("win_rate_%")))
    lines.append(("short_win_rate_%", trade_metrics(short_trades).get("win_rate_%")))

    lines.append(("SECTION", "OPTION STRATEGY STATISTICS"))
    for k, v in metrics.items():
        lines.append((k, v))

    lines.append(("SECTION", "EXIT REASON COUNTS"))
    for reason, count in exit_reasons.items():
        lines.append((f"exit_{reason}", count))

    lines.append(("SECTION", "NIFTY MFE/MAE"))
    if trades:
        lines.append(("avg_mfe_nifty", np.mean([t.mfe_nifty for t in trades if not np.isnan(t.mfe_nifty)])))
        lines.append(("median_mfe_nifty", np.median([t.mfe_nifty for t in trades if not np.isnan(t.mfe_nifty)])))
        lines.append(("avg_mae_nifty", np.mean([t.mae_nifty for t in trades if not np.isnan(t.mae_nifty)])))
        lines.append(("median_mae_nifty", np.median([t.mae_nifty for t in trades if not np.isnan(t.mae_nifty)])))
        lines.append(("p90_mae_nifty", np.percentile([t.mae_nifty for t in trades if not np.isnan(t.mae_nifty)], 90)))
        lines.append(("p95_mae_nifty", np.percentile([t.mae_nifty for t in trades if not np.isnan(t.mae_nifty)], 95)))
        lines.append(("max_mae_nifty", np.max([t.mae_nifty for t in trades if not np.isnan(t.mae_nifty)])))

    lines.append(("SECTION", "OPTION MFE/MAE"))
    if trades:
        lines.append(("avg_mfe_option_close", np.mean([t.mfe_option_close for t in trades if not np.isnan(t.mfe_option_close)])))
        lines.append(("avg_mae_option_close", np.mean([t.mae_option_close for t in trades if not np.isnan(t.mae_option_close)])))
        lines.append(("max_mae_option_close", np.max([t.mae_option_close for t in trades if not np.isnan(t.mae_option_close)])))
        lines.append(("avg_mae_option_intrabar", np.mean([t.mae_option_intrabar for t in trades if not np.isnan(t.mae_option_intrabar)])))
        lines.append(("max_mae_option_intrabar", np.max([t.mae_option_intrabar for t in trades if not np.isnan(t.mae_option_intrabar)])))

    lines.append(("SECTION", "SL RECOMMENDATION"))
    if not sl_rupee_df.empty:
        sl_rupee_df = _flag_overfitting(sl_rupee_df, "sl_rupee")
        robust_range, robust_vals = _identify_robust_sl_range(sl_rupee_df, "sl_rupee")
        lines.append(("rupee_sl_robust_range", robust_range))
        if robust_vals:
            lines.append(("rupee_sl_robust_low", robust_vals[0]))
            lines.append(("rupee_sl_robust_high", robust_vals[1]))
        # Show the full sorted-by-SL expectancy area
        best_idx = sl_rupee_df["expectancy"].idxmax()
        best = sl_rupee_df.loc[best_idx]
        lines.append(("best_rupee_sl", best["sl_rupee"]))
        lines.append(("best_rupee_expectancy", best["expectancy"]))
        lines.append(("best_rupee_sl_hit_%", best["sl_hit_%"]))

    if not sl_point_df.empty:
        sl_point_df = _flag_overfitting(sl_point_df, "sl_points")
        robust_range, robust_vals = _identify_robust_sl_range(sl_point_df, "sl_points")
        lines.append(("point_sl_robust_range", robust_range))
        if robust_vals:
            lines.append(("point_sl_robust_low", robust_vals[0]))
            lines.append(("point_sl_robust_high", robust_vals[1]))
        best_idx = sl_point_df["expectancy"].idxmax()
        best = sl_point_df.loc[best_idx]
        lines.append(("best_point_sl", best["sl_points"]))
        lines.append(("best_point_expectancy", best["expectancy"]))
        lines.append(("best_point_sl_hit_%", best["sl_hit_%"]))

    lines.append(("SECTION", "VALIDATION / DATA LIMITATIONS"))
    lines.append(("missing_option_csvs", len(set(issues["missing_option_csv"]))))
    lines.append(("missing_contract_trades", len(issues["missing_contract"])))
    lines.append(("missing_option_observations", len(issues["missing_option_observations"])))
    lines.append(("look_ahead_violations", issues["look_ahead_violations"]))
    lines.append(("entry_nifty_mismatches", len(issues["entry_nifty_mismatch"])))
    lines.append(("note", "No liquidity filters used. No bid/ask data; execution prices are OHLC approximations."))
    lines.append(("note2", "Intrabar option MFE/MAE is a CONSERVATIVE_ESTIMATE from individual leg High/Low at each synchronized observation."))
    lines.append(("note3", "Pointwise P&L uses NIFTY 15m timestamps as master; option snapshots are latest <= NIFTY timestamp."))

    df = pd.DataFrame(lines, columns=["metric", "value"])
    return df


# ---------------------------------------------------------------------------
# VISUALISATIONS
# ---------------------------------------------------------------------------


def save_charts(pointwise: pd.DataFrame, trades: List[Trade], sl_rupee_df: pd.DataFrame, sl_point_df: pd.DataFrame,
                output_dir: str, output_name: str):
    if pointwise.empty:
        return
    out_path = Path(output_dir) / f"{output_name}_charts.png"
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(3, 4, figsize=(22, 16))
    axes = axes.flatten()

    # 1. Equity curve
    ax = axes[0]
    trade_df = trade_to_rows(trades).sort_values("entry_datetime")
    trade_df["cum_pnl"] = trade_df["net_pnl"].cumsum()
    ax.plot(trade_df["entry_datetime"], trade_df["cum_pnl"], lw=2, color="darkblue")
    ax.set_title("Equity Curve")

    # 2. Drawdown
    ax = axes[1]
    cum = trade_df["cum_pnl"].values
    peak = np.maximum.accumulate(cum)
    dd = cum - peak
    ax.fill_between(trade_df["entry_datetime"], dd, color="red", alpha=0.4)
    ax.set_title("Drawdown Curve")

    # 3. NIFTY move vs P&L
    ax = axes[2]
    ax.scatter(pointwise["nifty_move"], pointwise["strategy_pnl_close"], alpha=0.25, s=8)
    fit = pointwise[["nifty_move", "strategy_pnl_close"]].dropna()
    if len(fit) > 3:
        z = np.polyfit(fit["nifty_move"], fit["strategy_pnl_close"], 2)
        p = np.poly1d(z)
        x_line = np.linspace(fit["nifty_move"].min(), fit["nifty_move"].max(), 200)
        ax.plot(x_line, p(x_line), color="red", lw=2)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title("NIFTY Move vs Strategy P&L")

    # 4. LONG move vs P&L
    ax = axes[3]
    long_pw = pointwise[pointwise["signal"] == "LONG"]
    if not long_pw.empty:
        ax.scatter(long_pw["nifty_move"], long_pw["strategy_pnl_close"], alpha=0.3, s=8, color="green")
        ax.set_title("LONG NIFTY Move vs P&L")

    # 5. SHORT move vs P&L
    ax = axes[4]
    short_pw = pointwise[pointwise["signal"] == "SHORT"]
    if not short_pw.empty:
        ax.scatter(short_pw["nifty_move"], short_pw["strategy_pnl_close"], alpha=0.3, s=8, color="red")
        ax.set_title("SHORT NIFTY Move vs P&L")

    # 6. MFE distribution
    ax = axes[5]
    mfe_vals = [t.mfe_option_close for t in trades if not np.isnan(t.mfe_option_close)]
    ax.hist(mfe_vals, bins=25, color="green", edgecolor="black", alpha=0.7)
    ax.set_title("MFE (Option Close) Distribution")

    # 7. MAE distribution
    ax = axes[6]
    mae_vals = [t.mae_option_close for t in trades if not np.isnan(t.mae_option_close)]
    ax.hist(mae_vals, bins=25, color="red", edgecolor="black", alpha=0.7)
    ax.set_title("MAE (Option Close) Distribution")

    # 8. Rupee SL comparison
    ax = axes[7]
    if not sl_rupee_df.empty:
        ax.plot(sl_rupee_df["sl_rupee"], sl_rupee_df["expectancy"], marker="o", label="Expectancy")
        ax2 = ax.twinx()
        ax2.plot(sl_rupee_df["sl_rupee"], sl_rupee_df["sl_hit_%"], color="red", marker="s", label="SL hit %")
        ax.set_title("Rupee SL Comparison")
        ax.set_xlabel("SL (₹)")

    # 9. P&L distribution
    ax = axes[8]
    net_vals = [t.net_pnl for t in trades if not np.isnan(t.net_pnl)]
    ax.hist(net_vals, bins=25, color="steelblue", edgecolor="black", alpha=0.7)
    ax.axvline(0, color="black", lw=1)
    ax.set_title("Net P&L Distribution")

    # 10. P&L by DTE
    ax = axes[9]
    pointwise["dte_bucket"] = pd.cut(
        pointwise["dte"], bins=[-1, 2, 5, 10, 20, 999], labels=["0-2", "3-5", "6-10", "11-20", "21+"]
    )
    dte_table = pointwise.groupby("dte_bucket")["strategy_pnl_close"].mean().reset_index()
    ax.bar(dte_table["dte_bucket"].astype(str), dte_table["strategy_pnl_close"])
    ax.set_title("Avg P&L by DTE")

    # 11. LONG vs SHORT
    ax = axes[10]
    long_net = [t.net_pnl for t in trades if t.signal == "LONG"]
    short_net = [t.net_pnl for t in trades if t.signal == "SHORT"]
    ax.boxplot([long_net, short_net])
    ax.set_xticklabels(["LONG", "SHORT"])
    ax.set_title("P&L by LONG vs SHORT")

    # 12. Adverse NIFTY movement vs option loss
    ax = axes[11]
    adverse = pointwise[pointwise["nifty_move"] < 0][["nifty_move", "strategy_pnl_close"]].dropna()
    if not adverse.empty:
        ax.scatter(adverse["nifty_move"], adverse["strategy_pnl_close"], alpha=0.3, s=8, color="red")
        ax.set_title("Adverse NIFTY Move vs Option Loss")

    # Extra: Point SL comparison (save as separate figure)
    if not sl_point_df.empty:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.plot(sl_point_df["sl_points"], sl_point_df["expectancy"], marker="o", color="purple")
        ax2.set_title("Point SL Comparison")
        ax2.set_xlabel("NIFTY Points SL")
        ax2.set_ylabel("Expectancy")
        fig2.savefig(Path(output_dir) / f"{output_name}_point_sl_chart.png", dpi=150)
        plt.close(fig2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved charts: {out_path}")


# ---------------------------------------------------------------------------
# FINAL AUTOMATED ASSERTIONS
# ---------------------------------------------------------------------------


def run_final_assertions(trades: List[Trade], issues: Dict, config: BacktestConfig) -> None:
    """Hard-fail the backtest if any correctness requirement is violated."""
    assert issues["look_ahead_violations"] == 0, (
        f"Look-ahead violations detected: {issues['look_ahead_violations']}. "
        f"Details: {issues.get('look_ahead_details', [])[:3]}"
    )

    for t in trades:
        assert t.itm_offset_used == config.itm_offset_default, (
            f"Trade {t.trade_id}: ITM offset was changed to {t.itm_offset_used}, expected {config.itm_offset_default}"
        )
        assert all(leg.expiry == t.expiry for leg in t.legs), (
            f"Trade {t.trade_id}: legs use different expiries"
        )

    # Entry/exit next-candle-open check uses the validation row logic indirectly
    # (signal time < entry time and exit signal time < exit time)
    for t in trades:
        assert t.entry_datetime > t.signal_datetime, (
            f"Trade {t.trade_id}: entry must be after signal candle close"
        )
        assert t.exit_datetime > t.signal_datetime, (
            f"Trade {t.trade_id}: exit must be after entry"
        )

    logger.info("All final correctness assertions passed.")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------


def main():
    config = BacktestConfig()

    trades, pointwise, validation_df, issues = run_backtest(config)
    if not trades:
        logger.error("No trades were processed. Check option CSV paths and data availability.")
        return

    # Build reports
    trade_log = trade_to_rows(trades)
    point_table = build_point_pnl_table(pointwise, config.point_step, config.point_max_move)
    long_table = build_point_pnl_table(pointwise, config.point_step, config.point_max_move, signal_filter="LONG")
    short_table = build_point_pnl_table(pointwise, config.point_step, config.point_max_move, signal_filter="SHORT")
    sl_rupee_df, sl_point_df = run_sl_analysis(trades, pointwise, config)
    mfe_mae_df = build_mfe_mae_df(trades)
    dte_df = build_dte_analysis(pointwise)
    summary_df = build_summary_report(trades, pointwise, sl_rupee_df, sl_point_df, validation_df, issues)

    # Reorder pointwise columns for readability
    cols = ["trade_id", "signal", "sample_time", "entry_nifty", "current_nifty", "nifty_move",
            "nifty_adverse_intrabar", "dte", "time_from_entry",
            "ce_price", "ce_pnl", "short_price", "short_pnl", "protective_price", "protective_pnl",
            "strategy_pnl_close", "strategy_intrabar_estimate", "strategy_pnl_pct"]
    pointwise_sheet = pointwise[[c for c in cols if c in pointwise.columns]]

    # Write Excel
    output_excel = Path(config.output_dir) / f"{config.output_name}.xlsx"
    with pd.ExcelWriter(output_excel, engine="xlsxwriter") as writer:
        trade_log.to_excel(writer, sheet_name="Trade_Log", index=False)
        pointwise_sheet.to_excel(writer, sheet_name="Point_By_Point", index=False)
        point_table.to_excel(writer, sheet_name="Point_PnL_Table", index=False)
        long_table.to_excel(writer, sheet_name="LONG_Point_PnL", index=False)
        short_table.to_excel(writer, sheet_name="SHORT_Point_PnL", index=False)
        sl_rupee_df.to_excel(writer, sheet_name="SL_Rupee", index=False)
        sl_point_df.to_excel(writer, sheet_name="SL_Points", index=False)
        mfe_mae_df.to_excel(writer, sheet_name="MFE_MAE", index=False)
        dte_df.to_excel(writer, sheet_name="DTE_Analysis", index=False)
        validation_df.to_excel(writer, sheet_name="Validation", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)

    logger.info(f"Saved Excel: {output_excel}")

    # JSON summary
    summary_json = Path(config.output_dir) / f"{config.output_name}_summary.json"
    with open(summary_json, "w") as f:
        json.dump(
            {
                "config": {
                    "entry_price_mode": config.entry_price_mode,
                    "exit_price_mode": config.exit_price_mode,
                    "sl_execution_mode": config.sl_execution_mode,
                    "itm_offset_default": config.itm_offset_default,
                    "itm_offset_min": config.itm_offset_min,
                    "itm_offset_max": config.itm_offset_max,
                    "point_step": config.point_step,
                    "lot_size_table": {str(k): v for k, v in config.lot_size_table.items()},
                },
                "summary": summary_df.to_dict(orient="records"),
                "issues": {k: v for k, v in issues.items()},
            },
            f,
            indent=2,
            default=str,
        )
    logger.info(f"Saved JSON summary: {summary_json}")

    save_charts(pointwise, trades, sl_rupee_df, sl_point_df, config.output_dir, config.output_name)

    # Final automated assertions
    run_final_assertions(trades, issues, config)
    logger.info("Backtest complete.")


if __name__ == "__main__":
    main()
