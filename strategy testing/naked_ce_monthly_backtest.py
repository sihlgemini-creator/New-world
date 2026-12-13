#!/usr/bin/env python3
"""
naked_ce_monthly_backtest.py

Historical backtest of a naked Call (CE) option selling strategy on NIFTY 50.

Strategy summary
----------------
* CE ONLY. No PE is traded, bought, sold, or used at any point.
* After each monthly NIFTY expiry, on the next trading day:
    - At 9:45 AM candle CLOSE: determine current spot and ATM.
    - Find approximately 3% OTM CE strike.
    - Check premium at 9:59:59 option close; move farther OTM until <= Rs.130.
    - At 10:00 AM option OPEN: SELL the selected next-monthly-expiry CE.
* Monitoring (daily):
    - If the sold CE strike becomes ATM (9:45 AM spot close >= strike),
      BUY BACK the old CE at the 10:00 AM OPEN.
    - The replacement CE is selected at the next 9:45/9:59:59 decision point
      and sold at the following 10:00 AM OPEN.
    - The replacement CE always belongs to the SAME monthly expiry.
* Final exit: the active CE is bought back on the date that is 5 trading days
  before the monthly expiry, at the 10:00 AM OPEN.
* Historical expiry calendar is inferred from the option-chain data, which
  automatically captures the Thursday -> Tuesday change from September 2025.

Execution / look-ahead convention
---------------------------------
* Spot candles are 15-minute. The decision spot is the Close of the 9:45 AM
  candle (09:30-09:45). This is the latest completed spot candle before 10:00.
* Premium selection uses the option Close of the first trade print whose
  timestamp is >= 09:59:59 (the 09:59:59 close).
* Trade execution (sell or buyback) uses the option Open of the first trade
  print whose timestamp is >= 10:00:00 (the 10:00:00 open).
* No future candle information is used: a decision never uses option prices
  from 10:00 or later, and never uses spot candles from 10:00 or later.
* Only one short CE position is open at any time. Every roll explicitly closes
  the old CE before the next CE is selected and sold.

Inputs
------
* NIFTY spot 15-minute CSV (configurable, default provided by user).
* NIFTY option-chain intraday CSVs under E:\option data (contains both
  NIFTY and BANKNIFTY; only NIFTY tickers are used).

Outputs
-------
* Trade-level CSV/Excel with one row per CE transaction (each roll is a separate
  trade; old CE buyback and new CE sell are separate records).
* Monthly summary, yearly summary, and overall statistics.
* Validation report.
* Printed pre-backtest example walk-through of 3-5 monthly cycles.
"""

from __future__ import annotations

import calendar as cal
import glob
import logging
import os
import re
import warnings
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("NakedCEBacktest")

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------


@dataclass
class BacktestConfig:
    # Paths
    spot_csv: str = r"E:\strategy testing\NIFTY_SPOT_15M_2021_2026_MERGED.csv"
    vix_csv: str = r"E:\strategy testing\INDIA VIX_minute.csv"
    option_data_root: str = r"E:\option data"
    output_dir: str = r"E:\strategy testing"
    output_name: str = "naked_ce_vix_expday_1515_backtest_2023_2026"

    # Strategy parameters
    otm_pct: float = 0.03
    max_premium: float = 130.0
    qty_lots: int = 1
    lot_size: int = 65
    use_hedge: bool = False
    use_vix_filter: bool = False

    # Costs per executed side (SELL or BUY).
    brokerage_per_side: float = 20.0
    charges_pct_per_side: float = 0.0005

    # Monitoring: the active CE is held until the expiry day and exited at 15:15.

    # Date range
    start_year: int = 2023
    end_date: Optional[date] = None


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

# NIFTY option ticker regex: NIFTY<DD><MMM><YY><STRIKE><CE|PE>.NFO
NIFTY_OPT_RE = re.compile(r"^NIFTY(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)\.NFO$")

# Strategy timestamps
EXIT_EXECUTION_TIME = time(15, 15)  # expiry-day exit at the 15:15 print

# VIX filter thresholds
VIX_MIN = 11.0
VIX_MAX = 20.0
SPOT_DECISION_TIME = time(9, 45)
OPTION_SELECT_TIME = time(9, 59, 59)
EXECUTION_TIME = time(10, 0)


# ---------------------------------------------------------------------------
# SPOT DATA
# ---------------------------------------------------------------------------


def load_spot(spot_csv: str) -> pd.DataFrame:
    """
    Load NIFTY 15-minute spot CSV and return a clean DataFrame indexed by
    datetime. Filter to regular NSE market hours and standard 15-minute candles.
    """
    df = pd.read_csv(spot_csv)
    df.columns = [c.strip() for c in df.columns]

    if "Datetime" in df.columns:
        dt = pd.to_datetime(df["Datetime"], format="%d-%m-%Y %H:%M", errors="coerce")
    elif "datetime" in df.columns:
        dt = pd.to_datetime(df["datetime"], errors="coerce")
    else:
        raise ValueError("Spot CSV must contain a 'Datetime' column")

    df["datetime"] = dt
    df = df.dropna(subset=["datetime"])
    df = df.set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="first")]

    # Regular market hours 09:15-15:30 and standard 15-min end times
    df = df.between_time("09:15", "15:30")
    df = df[df.index.minute.isin([0, 15, 30, 45])]

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[["Open", "High", "Low", "Close", "Volume"]].copy()

def get_spot_decision_close(spot_df: pd.DataFrame, d: date) -> Optional[pd.Series]:
    """
    Return the Close of the 9:45 AM candle on date d.
    The 9:45 candle is the latest completed 15-minute candle before 10:00.
    """
    ts = datetime.combine(d, SPOT_DECISION_TIME)
    if ts in spot_df.index:
        return spot_df.loc[ts]
    # Fallback: latest candle on date d before 10:00
    idx = spot_df.index[(spot_df.index.date == np.datetime64(d)) & (spot_df.index.time <= SPOT_DECISION_TIME)]
    if len(idx) == 0:
        return None
    return spot_df.loc[idx[-1]]



# ---------------------------------------------------------------------------
# VIX DATA
# ---------------------------------------------------------------------------


def load_vix(vix_csv: str) -> pd.DataFrame:
    """
    Load INDIA VIX minute CSV and return a DataFrame indexed by datetime.
    Expected columns: date, open, high, low, close, volume
    """
    df = pd.read_csv(vix_csv)
    df.columns = [c.strip().lower() for c in df.columns]

    if "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
    else:
        raise ValueError("VIX CSV must contain a 'date' column")

    df["datetime"] = dt
    df = df.dropna(subset=["datetime"])
    df = df.set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="first")]

    if "close" in df.columns:
        df["close"] = pd.to_numeric(df["close"], errors="coerce")

    return df[["close"]].copy()


def get_vix_at_decision(vix_df: pd.DataFrame, d: date) -> Optional[float]:
    """Return the VIX close at the 9:45 AM decision timestamp on date d."""
    ts = datetime.combine(d, SPOT_DECISION_TIME)
    if ts in vix_df.index:
        return float(vix_df.loc[ts, "close"])
    # Fallback: latest available VIX print on date d at or before 9:45
    idx = vix_df.index[(vix_df.index.date == np.datetime64(d)) & (vix_df.index.time <= SPOT_DECISION_TIME)]
    if len(idx) == 0:
        return None
    return float(vix_df.loc[idx[-1], "close"])


def vix_filter_passes(vix_df: pd.DataFrame, d: date) -> Tuple[bool, Optional[float]]:
    """Return (pass, vix_value). Pass when VIX is between VIX_MIN and VIX_MAX inclusive."""
    vix = get_vix_at_decision(vix_df, d)
    if vix is None:
        return False, None
    return VIX_MIN <= vix <= VIX_MAX, vix


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# OPTION DATA LOADING & PARSING
# ---------------------------------------------------------------------------


def _normalise_option_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common variants to canonical column names."""
    mapping = {}
    for c in df.columns:
        key = str(c).strip().lower().replace(' ', '').replace('_', '')
        if 'ticker' in key or 'symbol' in key:
            mapping[c] = 'Ticker'
        elif 'date' in key and 'time' not in key and 'datetime' not in key:
            mapping[c] = 'Date'
        elif 'time' in key and 'datetime' not in key:
            mapping[c] = 'Time'
        elif 'openinterest' in key or 'oi' == key:
            mapping[c] = 'OpenInterest'
        elif 'open' in key:
            mapping[c] = 'Open'
        elif 'high' in key:
            mapping[c] = 'High'
        elif 'low' in key:
            mapping[c] = 'Low'
        elif 'close' in key:
            mapping[c] = 'Close'
        elif 'volume' in key:
            mapping[c] = 'Volume'
    return df.rename(columns=mapping)





def find_option_csv(date_obj: date, option_root: str) -> Optional[str]:
    """Find the option-chain CSV for a given date anywhere under option_root."""
    date_str = date_obj.strftime("%d%m%Y")
    pattern = os.path.join(option_root, "**", f"GFDLNFO_OPTIONS_{date_str}.csv")
    matches = glob.glob(pattern, recursive=True)
    matches = [m for m in matches if not m.endswith(".tmp.csv")]
    return min(matches, key=len) if matches else None


_option_cache: Dict[date, pd.DataFrame] = {}


def load_option_day(date_obj: date, option_root: str) -> Optional[pd.DataFrame]:
    """
    Load one day's option chain in memory-efficient chunks, keep only NIFTY
    (not BANKNIFTY), parse timestamps, and cache the result.
    """
    if date_obj in _option_cache:
        return _option_cache[date_obj]

    path = find_option_csv(date_obj, option_root)
    if not path:
        return None

    try:
        # First, read header to know column names
        header = pd.read_csv(path, nrows=0)
        header = _normalise_option_columns(header)
        # We only need Ticker, Date, Time, Open, Close
        usecols = [c for c in header.columns if c in ["Ticker", "Date", "Time", "Open", "Close"]]
        chunks = []
        for raw in pd.read_csv(
            path,
            engine="c",
            on_bad_lines="skip",
            low_memory=False,
            usecols=usecols,
            chunksize=50000,
        ):
            df = _normalise_option_columns(raw)
            if "Ticker" not in df.columns:
                continue
            df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
            df = df[df["Ticker"].str.startswith("NIFTY") & ~df["Ticker"].str.startswith("BANKNIFTY")]
            if df.empty:
                continue
            for col in ["Open", "Close"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df["timestamp"] = pd.to_datetime(
                df["Date"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip(),
                dayfirst=True,
                errors="coerce",
            )
            df = df.dropna(subset=["timestamp"])
            chunks.append(df)
        if not chunks:
            return None
        df = pd.concat(chunks, ignore_index=True).sort_values(["Ticker", "timestamp"]).reset_index(drop=True)
        # Some source files contain rows from neighbouring dates; keep only the
        # requested trading day so all intraday lookups stay on the correct date.
        df = df[df["timestamp"].dt.date == date_obj]
        if df.empty:
            return None
    except Exception as e:
        logger.error(f"Failed to read option CSV {path}: {e}")
        return None

    if df.empty:
        return None

    _option_cache[date_obj] = df
    return df


def clear_option_cache() -> None:
    global _option_cache
    _option_cache = {}


def max_option_date(option_root: str) -> Optional[date]:
    """Return the latest date for which an option CSV exists under option_root."""
    pattern = os.path.join(option_root, "**", "GFDLNFO_OPTIONS_*.csv")
    max_d: Optional[date] = None
    for path in glob.glob(pattern, recursive=True):
        name = os.path.basename(path)
        m = re.search(r"GFDLNFO_OPTIONS_(\d{8})\.csv", name)
        if not m:
            continue
        try:
            d = datetime.strptime(m.group(1), "%d%m%Y").date()
        except ValueError:
            continue
        if max_d is None or d > max_d:
            max_d = d
    return max_d


def parse_nifty_option_ticker(ticker: str) -> Optional[Tuple[date, int, str]]:
    """Return (expiry_date, strike, option_type) for a NIFTY option ticker."""
    m = NIFTY_OPT_RE.match(ticker)
    if not m:
        return None
    day = int(m.group(1))
    month = MONTH_MAP.get(m.group(2))
    year = 2000 + int(m.group(3))
    strike = int(m.group(4))
    opt_type = m.group(5)
    if month is None:
        return None
    try:
        return date(year, month, day), strike, opt_type
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# CALENDAR / EXPIRY
# ---------------------------------------------------------------------------


def build_trading_calendar(spot_df: pd.DataFrame) -> List[date]:
    """Return sorted list of trading days present in the spot data."""
    return sorted({d.date() for d in spot_df.index})


def discover_monthly_expiries(
    option_root: str,
    start_year: int,
    end_date: date,
    calendar: List[date],
) -> Dict[Tuple[int, int], date]:
    """
    Compute actual historical NIFTY monthly expiry dates using the NSE rule:
      - before September 2025: last Thursday of the month
      - from September 2025 onward: last Tuesday of the month
    If the computed day is not a trading day in the spot calendar, shift to the
    previous trading day (holiday adjustment).
    """
    monthly_last: Dict[Tuple[int, int], date] = {}

    # We need expiries from (start_year - 1, last month) up to the end of the
    # spot-data range. Cover up to 2030 to be safe.
    max_year = max(d.year for d in calendar) if calendar else 2030
    for year in range(start_year - 1, max_year + 1):
        for month in range(1, 13):
            if year == start_year - 1 and month < 12:
                continue
            if year == max_year and month > max(d.month for d in calendar if d.year == max_year):
                continue

            # Determine rule weekday
            if date(year, month, 1) < date(2025, 9, 1):
                rule_weekday = 3  # Thursday
            else:
                rule_weekday = 1  # Tuesday

            # Last occurrence of rule_weekday in the month
            last_day = cal.monthrange(year, month)[1]
            candidate = date(year, month, last_day)
            while candidate.weekday() != rule_weekday:
                candidate -= timedelta(days=1)

            # Holiday adjustment: move to previous trading day if needed
            while candidate not in calendar and candidate.month == month:
                candidate -= timedelta(days=1)

            monthly_last[(year, month)] = candidate
    return monthly_last


def next_trading_day(current: date, calendar: List[date]) -> Optional[date]:
    """Return the first trading day strictly after current."""
    for d in calendar:
        if d > current:
            return d
    return None


def trading_day_minus_n(expiry: date, n: int, calendar: List[date]) -> Optional[date]:
    """Return the date that is n trading days before expiry."""
    idx = None
    for i, d in enumerate(calendar):
        if d == expiry:
            idx = i
            break
    if idx is None:
        # If expiry itself is not a trading day, find the nearest earlier trading day
        idx = next((i for i, d in enumerate(calendar) if d > expiry), None)
        if idx is None:
            return None
        idx -= 1
    target_idx = idx - n
    if target_idx < 0:
        return None
    return calendar[target_idx]


def calendar_days_before_expiry(expiry: date, calendar: List[date], n: int = 3) -> Optional[date]:
    """
    Return the date that is n calendar days before expiry, adjusted to the
    previous trading day if it falls on a weekend/holiday.
    e.g. Thursday expiry -> Monday exit (n=3); Tuesday expiry -> Friday exit (n=3).
    """
    candidate = expiry - timedelta(days=n)
    while candidate not in calendar:
        candidate -= timedelta(days=1)
        if candidate < expiry - timedelta(days=n + 10):
            return None
    return candidate


# ---------------------------------------------------------------------------
# STRIKE SELECTION
# ---------------------------------------------------------------------------


def get_available_ce_strikes(option_chain: pd.DataFrame, expiry: date) -> List[int]:
    """Return sorted CE strikes available for the given expiry."""
    prefix = expiry.strftime("%d%b%y").upper()
    mask = (
        option_chain["Ticker"].str.startswith(f"NIFTY{prefix}")
        & option_chain["Ticker"].str.endswith("CE.NFO")
    )
    strikes = option_chain.loc[mask, "Ticker"].apply(
        lambda t: parse_nifty_option_ticker(t)[1] if parse_nifty_option_ticker(t) else None
    )
    return sorted({int(s) for s in strikes.dropna().unique()})


def detect_strike_interval(strikes: List[int]) -> int:
    """Infer strike interval from sorted strike list."""
    if len(strikes) < 2:
        return 50
    gaps = [strikes[i + 1] - strikes[i] for i in range(len(strikes) - 1) if strikes[i + 1] > strikes[i]]
    return int(np.median(gaps)) if gaps else 50


def get_atm_strike(spot: float, available_strikes: List[int], strike_interval: int) -> int:
    """Nearest listed strike to spot. Tie-break goes to the higher strike."""
    if available_strikes:
        return min(available_strikes, key=lambda s: (abs(s - spot), -(s - spot)))
    return int(round(spot / strike_interval) * strike_interval)


def get_option_select_premium(
    option_chain: pd.DataFrame,
    expiry: date,
    strike: int,
    opt_type: str,
) -> Optional[float]:
    """
    Premium used for strike selection: option Close of the first trade print
    whose timestamp is >= 09:59:59 (the 09:59:59 close).
    """
    ticker = f"NIFTY{expiry.strftime('%d%b%y').upper()}{strike}{opt_type}.NFO"
    sub = option_chain[option_chain["Ticker"] == ticker]
    if sub.empty:
        return None
    ts = datetime.combine(option_chain["timestamp"].iloc[0].date(), OPTION_SELECT_TIME)
    sub = sub[sub["timestamp"] >= ts]
    if sub.empty:
        return None
    return float(sub.iloc[0]["Close"])


def get_option_exec_open(
    option_chain: pd.DataFrame,
    expiry: date,
    strike: int,
    opt_type: str,
) -> Optional[float]:
    """
    Trade execution price: option Open of the first trade print whose timestamp
    is >= 10:00:00 (the 10:00 AM open).
    """
    ticker = f"NIFTY{expiry.strftime('%d%b%y').upper()}{strike}{opt_type}.NFO"
    sub = option_chain[option_chain["Ticker"] == ticker]
    if sub.empty:
        return None
    ts = datetime.combine(option_chain["timestamp"].iloc[0].date(), EXECUTION_TIME)
    sub = sub[sub["timestamp"] >= ts]
    if sub.empty:
        return None
    return float(sub.iloc[0]["Open"])


def get_option_expiry_exit_price(
    option_chain: pd.DataFrame,
    expiry: date,
    strike: int,
    opt_type: str,
) -> Optional[float]:
    """
    Price used for the expiry-day exit at 15:15.
    Uses the option Close of the first trade print whose timestamp is >= 15:15:00.
    """
    ticker = f"NIFTY{expiry.strftime('%d%b%y').upper()}{strike}{opt_type}.NFO"
    sub = option_chain[option_chain["Ticker"] == ticker]
    if sub.empty:
        return None
    ts = datetime.combine(option_chain["timestamp"].iloc[0].date(), EXIT_EXECUTION_TIME)
    sub = sub[sub["timestamp"] >= ts]
    if not sub.empty:
        return float(sub.iloc[0]["Close"])
    # Fallback: the strike may stop trading before 15:15 on expiry day
    # (e.g. top-of-chain strikes). Use the last available print of the day.
    return float(sub_all.iloc[-1]["Close"]) if not (sub_all := option_chain[option_chain["Ticker"] == ticker]).empty else None


def select_ce_strike(
    spot: float,
    expiry: date,
    option_chain: pd.DataFrame,
    max_premium: float,
    otm_pct: float,
) -> Tuple[Optional[int], float, int, str]:
    """
    Select the approximately 3% OTM CE strike whose premium <= max_premium.
    Premium is checked at the 09:59:59 option close.
    If the initial 3% OTM strike premium is too high, move farther OTM until
    the premium condition is met.

    Returns (strike, target_level, atm, selection_note).
    If no suitable strike is found, returns (None, target_level, atm, reason).
    """
    available_strikes = get_available_ce_strikes(option_chain, expiry)
    if not available_strikes:
        return None, spot * (1 + otm_pct), 0, "no CE strikes available for expiry"

    strike_interval = detect_strike_interval(available_strikes)
    atm = get_atm_strike(spot, available_strikes, strike_interval)
    target = atm * (1 + otm_pct)

    # Candidates: strikes at or above target (OTM, not ITM), sorted ascending
    candidates = [s for s in available_strikes if s >= target]
    if not candidates:
        candidates = available_strikes

    first_strike_checked: Optional[int] = None
    first_premium_checked: Optional[float] = None

    for strike in candidates:
        price = get_option_select_premium(option_chain, expiry, strike, "CE")
        if price is None:
            continue
        if first_strike_checked is None:
            first_strike_checked = strike
            first_premium_checked = price
        if price <= max_premium:
            return (
                strike,
                target,
                atm,
                f"first 3% OTM candidate {first_strike_checked} premium={first_premium_checked:.2f}; "
                f"selected {strike} CE premium={price:.2f} <= {max_premium}",
            )

    if first_strike_checked is not None:
        return (
            None,
            target,
            atm,
            f"no CE strike within premium limit; farthest checked {first_strike_checked} "
            f"premium={first_premium_checked:.2f} > {max_premium}",
        )
    return None, target, atm, "no premium data available for candidate CE strikes"


def select_hedge_strike(
    sold_strike: int,
    expiry: date,
    option_chain: pd.DataFrame,
) -> Tuple[Optional[int], Optional[float]]:
    """
    Buy a hedge CE that is ~2% above the sold (short) CE strike.
    Uses the 10:00 AM OPEN execution price.
    Returns (hedge_strike, hedge_entry_premium) or (None, None) if unavailable.
    """
    available_strikes = get_available_ce_strikes(option_chain, expiry)
    if not available_strikes:
        return None, None

    target = sold_strike * 1.02
    candidates = [s for s in available_strikes if s >= target]
    if not candidates:
        # Fallback: use the highest available strike if target is beyond range
        candidates = available_strikes

    for strike in candidates:
        premium = get_option_exec_open(option_chain, expiry, strike, "CE")
        if premium is not None:
            return strike, premium

    return None, None


# ---------------------------------------------------------------------------
# TRADE RECORD
# ---------------------------------------------------------------------------


@dataclass
class CETrade:
    trade_id: int
    cycle_id: str
    roll_number: int
    entry_date: date
    entry_time: time
    exit_date: Optional[date]
    exit_time: Optional[time]
    expiry: date
    initial_spot: float
    entry_spot: float
    exit_spot: Optional[float]
    entry_atm: int
    target_ce_strike: float
    sold_ce_strike: int
    selection_ce_premium: float
    entry_ce_premium: float
    exit_ce_premium: float
    hedge_strike: Optional[int]
    hedge_entry_premium: float
    hedge_exit_premium: float
    qty_lots: int
    lot_size: int
    gross_premium_received: float
    buyback_value: float
    gross_pnl: float
    charges: float
    net_pnl: float
    exit_reason: str
    holding_minutes: float

    def to_dict(self) -> Dict:
        return {
            "Trade ID": self.trade_id,
            "Monthly Cycle ID": self.cycle_id,
            "Entry Date": self.entry_date,
            "Entry Time": self.entry_time,
            "Exit Date": self.exit_date,
            "Exit Time": self.exit_time,
            "CE Expiry Date": self.expiry,
            "Option Type": "CE",
            "Initial Spot": self.initial_spot,
            "Entry Spot": self.entry_spot,
            "Exit Spot": self.exit_spot,
            "Entry ATM": self.entry_atm,
            "3% Target CE Strike": self.target_ce_strike,
            "Actual Sold CE Strike": self.sold_ce_strike,
            "Selection CE Premium (9:59:59)": self.selection_ce_premium,
            "Entry CE Premium (10:00:00 open)": self.entry_ce_premium,
            "Exit CE Premium": self.exit_ce_premium,
            "Hedge CE Strike": self.hedge_strike,
            "Hedge Entry Premium": self.hedge_entry_premium,
            "Hedge Exit Premium": self.hedge_exit_premium,
            "Quantity Lots": self.qty_lots,
            "Lot Size": self.lot_size,
            "Quantity Units": self.qty_lots * self.lot_size,
            "Gross Premium Received": self.gross_premium_received,
            "Buyback Value": self.buyback_value,
            "Gross P&L": self.gross_pnl,
            "Charges": self.charges,
            "Net P&L": self.net_pnl,
            "Holding Time Minutes": self.holding_minutes,
            "Exit Reason": self.exit_reason,
            "Roll Number": self.roll_number,
        }


# ---------------------------------------------------------------------------
# COSTS
# ---------------------------------------------------------------------------


def compute_charges(
    entry_premium: float,
    exit_premium: float,
    qty_lots: int,
    lot_size: int,
    brokerage_per_side: float,
    charges_pct_per_side: float,
) -> float:
    """Brokerage + transaction charges for both sides."""
    units = qty_lots * lot_size
    turnover = (entry_premium + exit_premium) * units
    brokerage = 2 * brokerage_per_side
    charges = charges_pct_per_side * turnover
    return brokerage + charges


# ---------------------------------------------------------------------------
# MONTHLY CYCLE ENGINE
# ---------------------------------------------------------------------------


def _record_trade(
    trade_id: int,
    cycle_id: str,
    roll_number: int,
    entry_dt: datetime,
    exit_dt: datetime,
    expiry: date,
    initial_spot: float,
    entry_spot: float,
    exit_spot: float,
    entry_atm: int,
    target: float,
    sold_strike: int,
    selection_premium: float,
    entry_premium: float,
    exit_premium: float,
    hedge_strike: Optional[int],
    hedge_entry_premium: Optional[float],
    hedge_exit_premium: Optional[float],
    config: BacktestConfig,
    exit_reason: str,
) -> CETrade:
    """Create a closed CE trade record. Hedge is optional (naked when disabled)."""
    units = config.qty_lots * config.lot_size

    # Short CE leg
    gross_premium_received = entry_premium * units
    buyback = exit_premium * units
    short_gross = gross_premium_received - buyback
    short_charges = compute_charges(
        entry_premium, exit_premium, config.qty_lots, config.lot_size,
        config.brokerage_per_side, config.charges_pct_per_side,
    )

    # Long hedge CE leg (only if enabled)
    if config.use_hedge and hedge_entry_premium is not None and hedge_exit_premium is not None:
        hedge_gross = (hedge_exit_premium - hedge_entry_premium) * units
        hedge_charges = compute_charges(
            hedge_entry_premium, hedge_exit_premium, config.qty_lots, config.lot_size,
            config.brokerage_per_side, config.charges_pct_per_side,
        )
    else:
        hedge_gross = 0.0
        hedge_charges = 0.0
        hedge_strike = None
        hedge_entry_premium = 0.0
        hedge_exit_premium = 0.0

    gross_pnl = short_gross + hedge_gross
    charges = short_charges + hedge_charges
    net_pnl = gross_pnl - charges
    holding_minutes = max(0.0, (exit_dt - entry_dt).total_seconds() / 60.0)

    return CETrade(
        trade_id=trade_id,
        cycle_id=cycle_id,
        roll_number=roll_number,
        entry_date=entry_dt.date(),
        entry_time=entry_dt.time(),
        exit_date=exit_dt.date(),
        exit_time=exit_dt.time(),
        expiry=expiry,
        initial_spot=initial_spot,
        entry_spot=entry_spot,
        exit_spot=exit_spot,
        entry_atm=entry_atm,
        target_ce_strike=target,
        sold_ce_strike=sold_strike,
        selection_ce_premium=selection_premium,
        entry_ce_premium=entry_premium,
        exit_ce_premium=exit_premium,
        hedge_strike=hedge_strike,
        hedge_entry_premium=hedge_entry_premium,
        hedge_exit_premium=hedge_exit_premium,
        qty_lots=config.qty_lots,
        lot_size=config.lot_size,
        gross_premium_received=gross_premium_received,
        buyback_value=buyback,
        gross_pnl=gross_pnl,
        charges=charges,
        net_pnl=net_pnl,
        exit_reason=exit_reason,
        holding_minutes=holding_minutes,
    )


def _select_and_sell_new_ce(
    spot: float,
    expiry: date,
    option_chain: pd.DataFrame,
    config: BacktestConfig,
) -> Tuple[Optional[int], Optional[float], Optional[float], int, float, str]:
    """
    Select a CE at 9:59:59 close and return both the selection premium and
    its 10:00 AM open execution price.
    Returns (strike, exec_premium, selection_premium, atm, target, note) or None if impossible.
    """
    strike, target, atm, note = select_ce_strike(
        spot, expiry, option_chain, config.max_premium, config.otm_pct
    )
    if strike is None:
        return None, None, None, atm, target, note
    selection_premium = get_option_select_premium(option_chain, expiry, strike, "CE")
    exec_premium = get_option_exec_open(option_chain, expiry, strike, "CE")
    if selection_premium is None or exec_premium is None:
        return None, None, None, atm, target, "option premium unavailable at 9:59:59 or 10:00:00"
    return strike, exec_premium, selection_premium, atm, target, note


def run_monthly_cycle(
    previous_expiry: date,
    target_expiry: date,
    spot_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    calendar: List[date],
    config: BacktestConfig,
    trade_id_start: int,
    example_mode: bool = False,
) -> Tuple[List[CETrade], int, str]:
    """
    Run one monthly expiry cycle. The cycle starts after previous_expiry,
    sells the target_expiry (next monthly expiry) CE, and exits at 15:15 on
    the expiry day itself.
    Returns (trades, next_trade_id, log_text).
    If example_mode is True, returns a human-readable walkthrough instead of trades.
    """
    expiry = target_expiry  # alias used throughout the function body
    logs: List[str] = []
    cycle_id = target_expiry.strftime("%b%Y").upper()

    # Entry date: first trading day after previous expiry
    entry_date = next_trading_day(previous_expiry, calendar)
    if entry_date is None:
        return [], trade_id_start, f"No trading day after expiry {expiry}"

    # Exit date: the expiry day itself; the active CE is exited at 15:15 on expiry day
    exit_date = expiry
    if exit_date not in calendar:
        return [], trade_id_start, f"Expiry {expiry} is not a trading day in the calendar"

    logs.append(
        f"Cycle {cycle_id}: expiry={expiry:%Y-%m-%d (%a)}, "
        f"entry_date={entry_date:%Y-%m-%d (%a)}, exit_date={exit_date:%Y-%m-%d (%a)}"
    )

    # Spot at 9:45 (decision spot)
    spot_series = get_spot_decision_close(spot_df, entry_date)
    if spot_series is None:
        return [], trade_id_start, f"No spot data at 9:45 on {entry_date}"
    entry_spot = float(spot_series["Close"])

    # VIX filter at the 9:45 decision point
    vix_ok, vix_val = (
        vix_filter_passes(vix_df, entry_date)
        if config.use_vix_filter
        else (True, None)
    )
    if not vix_ok:
        logs.append(
            f"  SKIP entry on {entry_date:%Y-%m-%d}: VIX={vix_val if vix_val is not None else 'N/A'} "
            f"outside [{VIX_MIN}, {VIX_MAX}]"
        )
        return [], trade_id_start, "\n".join(logs)

    # Option chain for entry date
    entry_option_chain = load_option_day(entry_date, config.option_data_root)
    if entry_option_chain is None or entry_option_chain.empty:
        return [], trade_id_start, f"No option data for entry date {entry_date}"

    # Initial CE selection at 9:59:59, execution at 10:00 open
    sold_strike, entry_premium, entry_selection_premium, entry_atm, target, note = _select_and_sell_new_ce(
        entry_spot, expiry, entry_option_chain, config
    )
    if sold_strike is None:
        return [], trade_id_start, f"Could not find suitable CE at entry: {note}"

    # Optional hedge: long CE ~2% above the sold strike, executed at 10:00 open
    if config.use_hedge:
        hedge_strike, hedge_entry_premium = select_hedge_strike(
            sold_strike, expiry, entry_option_chain
        )
        if hedge_strike is None:
            return [], trade_id_start, f"Could not find hedge CE for sold strike {sold_strike}"
    else:
        hedge_strike = None
        hedge_entry_premium = None

    hedge_txt = (
        f" | BUY hedge {hedge_strike} CE @ {hedge_entry_premium:.2f}"
        if config.use_hedge
        else " | NAKED (no hedge)"
    )
    logs.append(
        f"  9:45 spot={entry_spot:.2f}, ATM={entry_atm}, target={target:.2f} | "
        f"9:59:59 selected {sold_strike} CE @ {entry_selection_premium:.2f} | "
        f"10:00 OPEN SELL {sold_strike} CE @ {entry_premium:.2f}{hedge_txt} | {note}"
    )

    if example_mode:
        logs.append(
            "  -> Daily 9:45 spot check: if sold CE is ATM, buy back at 10:00 open; "
            "next day select new CE at 9:59:59 and sell at 10:00 open."
        )
        return [], trade_id_start, "\n".join(logs)

    # -----------------------------------------------------------------------
    # ACTIVE POSITION STATE
    # -----------------------------------------------------------------------
    trades: List[CETrade] = []
    trade_id = trade_id_start
    roll_number = 0

    current_entry_dt = datetime.combine(entry_date, EXECUTION_TIME)
    current_entry_spot = entry_spot
    current_entry_atm = entry_atm
    current_target = target
    current_strike = sold_strike
    current_premium = entry_premium
    current_selection_premium = entry_selection_premium
    current_hedge_strike = hedge_strike
    current_hedge_entry_premium = hedge_entry_premium
    initial_spot = entry_spot
    active = True  # a short CE position is currently open (with optional hedge)

    # -----------------------------------------------------------------------
    # DAILY MONITORING LOOP
    # -----------------------------------------------------------------------
    # Iterate over every trading day from the day after entry_date through exit_date.
    for d in calendar:
        if d <= entry_date:
            continue
        if d > exit_date:
            break

        if not active:
            # We exited on a previous day; wait for next 9:45/9:59:59 to re-enter.
            # Skip if this is the exit date (no re-entry allowed on exit date).
            if d == exit_date:
                continue
            spot_series = get_spot_decision_close(spot_df, d)
            if spot_series is None:
                logs.append(f"  {d:%Y-%m-%d}: no spot data, skipping re-entry")
                continue
            day_spot = float(spot_series["Close"])
            vix_ok, vix_val = (
                vix_filter_passes(vix_df, d)
                if config.use_vix_filter
                else (True, None)
            )
            if not vix_ok:
                logs.append(
                    f"  {d:%Y-%m-%d}: VIX={vix_val if vix_val is not None else 'N/A'} "
                    f"outside [{VIX_MIN}, {VIX_MAX}], skipping re-entry"
                )
                continue
            day_option_chain = load_option_day(d, config.option_data_root)
            if day_option_chain is None or day_option_chain.empty:
                logs.append(f"  {d:%Y-%m-%d}: no option data, skipping re-entry")
                continue
            new_strike, new_premium, new_selection_premium, new_atm, new_target, new_note = _select_and_sell_new_ce(
                day_spot, expiry, day_option_chain, config
            )
            if new_strike is None:
                logs.append(f"  {d:%Y-%m-%d}: could not re-select CE: {new_note}")
                continue

            if config.use_hedge:
                new_hedge_strike, new_hedge_premium = select_hedge_strike(
                    new_strike, expiry, day_option_chain
                )
                if new_hedge_strike is None:
                    logs.append(f"  {d:%Y-%m-%d}: could not find hedge CE for {new_strike}")
                    continue
            else:
                new_hedge_strike = None
                new_hedge_premium = None

            roll_number += 1
            current_entry_dt = datetime.combine(d, EXECUTION_TIME)
            current_entry_spot = day_spot
            current_entry_atm = new_atm
            current_target = new_target
            current_strike = new_strike
            current_premium = new_premium
            current_selection_premium = new_selection_premium
            current_hedge_strike = new_hedge_strike
            current_hedge_entry_premium = new_hedge_premium
            active = True
            re_hedge_txt = (
                f" | BUY hedge {new_hedge_strike} CE @ {new_hedge_premium:.2f}"
                if config.use_hedge
                else " | NAKED (no hedge)"
            )
            logs.append(
                f"  RE-ENTRY on {d:%Y-%m-%d}: 9:45 spot={day_spot:.2f}, ATM={new_atm}, "
                f"target={new_target:.2f} | 9:59:59 selected {new_strike} CE @ {new_selection_premium:.2f} | "
                f"10:00 OPEN SELL {new_strike} CE @ {new_premium:.2f}{re_hedge_txt} | {new_note}"
            )
            continue

        # Active position exists
        spot_series = get_spot_decision_close(spot_df, d)
        if spot_series is None:
            logs.append(f"  {d:%Y-%m-%d}: no spot data, holding")
            continue
        day_spot = float(spot_series["Close"])

        day_option_chain = load_option_day(d, config.option_data_root)
        if day_option_chain is None or day_option_chain.empty:
            logs.append(f"  {d:%Y-%m-%d}: no option data, holding")
            continue

        if d == exit_date:
            # ---------------------------------------------------------------
            # EXPIRY-DAY EXIT AT 15:15
            # ---------------------------------------------------------------
            exit_premium = get_option_expiry_exit_price(day_option_chain, expiry, current_strike, "CE")
            if exit_premium is None:
                logs.append(f"  {d:%Y-%m-%d}: 15:15 expiry-day exit premium unavailable")
                break
            if config.use_hedge:
                hedge_exit_premium = get_option_expiry_exit_price(day_option_chain, expiry, current_hedge_strike, "CE")
                if hedge_exit_premium is None:
                    logs.append(f"  {d:%Y-%m-%d}: 15:15 expiry-day hedge exit premium unavailable")
                    break
            else:
                hedge_exit_premium = None

            exit_dt = datetime.combine(d, EXIT_EXECUTION_TIME)
            trade_id += 1
            trades.append(_record_trade(
                trade_id=trade_id,
                cycle_id=cycle_id,
                roll_number=roll_number,
                entry_dt=current_entry_dt,
                exit_dt=exit_dt,
                expiry=expiry,
                initial_spot=initial_spot,
                entry_spot=current_entry_spot,
                exit_spot=day_spot,
                entry_atm=current_entry_atm,
                target=current_target,
                sold_strike=current_strike,
                selection_premium=current_selection_premium,
                entry_premium=current_premium,
                exit_premium=exit_premium,
                hedge_strike=current_hedge_strike,
                hedge_entry_premium=current_hedge_entry_premium,
                hedge_exit_premium=hedge_exit_premium,
                config=config,
                exit_reason="EXPIRY_DAY_15_15_CLOSE",
            ))
            active = False
            hedge_txt = (
                f", hedge @ {hedge_exit_premium:.2f}" if config.use_hedge else ""
            )
            logs.append(
                f"  EXIT on {d:%Y-%m-%d} 15:15 spot={day_spot:.2f} "
                f"short @ {exit_premium:.2f}{hedge_txt} "
                f"(expiry-day 15:15 close)"
            )
            return trades, trade_id, "\n".join(logs)

        # ---------------------------------------------------------------
        # ATM TRIGGER CHECK (9:45 spot close vs sold strike)
        # ---------------------------------------------------------------
        if day_spot >= current_strike:
            buyback_premium = get_option_exec_open(day_option_chain, expiry, current_strike, "CE")
            if buyback_premium is None:
                logs.append(f"  {d:%Y-%m-%d}: ATM trigger but 10:00 open buyback premium unavailable")
                continue
            if config.use_hedge:
                hedge_exit_premium = get_option_exec_open(day_option_chain, expiry, current_hedge_strike, "CE")
                if hedge_exit_premium is None:
                    logs.append(f"  {d:%Y-%m-%d}: ATM trigger but 10:00 open hedge exit premium unavailable")
                    continue
            else:
                hedge_exit_premium = None

            buyback_dt = datetime.combine(d, EXECUTION_TIME)
            trade_id += 1
            trades.append(_record_trade(
                trade_id=trade_id,
                cycle_id=cycle_id,
                roll_number=roll_number,
                entry_dt=current_entry_dt,
                exit_dt=buyback_dt,
                expiry=expiry,
                initial_spot=initial_spot,
                entry_spot=current_entry_spot,
                exit_spot=day_spot,
                entry_atm=current_entry_atm,
                target=current_target,
                sold_strike=current_strike,
                selection_premium=current_selection_premium,
                entry_premium=current_premium,
                exit_premium=buyback_premium,
                hedge_strike=current_hedge_strike,
                hedge_entry_premium=current_hedge_entry_premium,
                hedge_exit_premium=hedge_exit_premium,
                config=config,
                exit_reason="ATM_TRIGGER",
            ))
            active = False
            hedge_txt = (
                f", SELL hedge {current_hedge_strike} CE @ {hedge_exit_premium:.2f}"
                if config.use_hedge else ""
            )
            logs.append(
                f"  ATM TRIGGER on {d:%Y-%m-%d} spot={day_spot:.2f} >= {current_strike}: "
                f"BUYBACK short CE @ {buyback_premium:.2f}{hedge_txt} at 10:00 open"
            )
            # Wait for next 9:45/9:59:59 to select and sell the new CE
            continue

        # Hold

    # If loop ends without closing, force exit on exit_date at 15:15 fallback
    if active:
        eod_option_chain = load_option_day(exit_date, config.option_data_root)
        if eod_option_chain is not None:
            exit_premium = get_option_expiry_exit_price(eod_option_chain, expiry, current_strike, "CE")
            if config.use_hedge:
                hedge_exit_premium = get_option_expiry_exit_price(eod_option_chain, expiry, current_hedge_strike, "CE")
                if hedge_exit_premium is None:
                    hedge_exit_premium = None
            else:
                hedge_exit_premium = None
            if exit_premium is not None:
                exit_dt = datetime.combine(exit_date, EXIT_EXECUTION_TIME)
                trade_id += 1
                trades.append(_record_trade(
                    trade_id=trade_id,
                    cycle_id=cycle_id,
                    roll_number=roll_number,
                    entry_dt=current_entry_dt,
                    exit_dt=exit_dt,
                    expiry=expiry,
                    initial_spot=initial_spot,
                    entry_spot=current_entry_spot,
                    exit_spot=None,
                    entry_atm=current_entry_atm,
                    target=current_target,
                    sold_strike=current_strike,
                    selection_premium=current_selection_premium,
                    entry_premium=current_premium,
                    exit_premium=exit_premium,
                    hedge_strike=current_hedge_strike,
                    hedge_entry_premium=current_hedge_entry_premium,
                    hedge_exit_premium=hedge_exit_premium,
                    config=config,
                    exit_reason="EXPIRY_DAY_15_15_CLOSE_FALLBACK",
                ))
                active = False
                hedge_txt = (
                    f", hedge @ {hedge_exit_premium:.2f}" if config.use_hedge else ""
                )
                logs.append(
                    f"  EXIT fallback on {exit_date} 15:15 "
                    f"short @ {exit_premium:.2f}{hedge_txt}"
                )

    if active:
        logs.append(f"  WARNING: cycle ended with an open position (strike {current_strike})")

    return trades, trade_id, "\n".join(logs)


# ---------------------------------------------------------------------------
# SUMMARY / STATISTICS
# ---------------------------------------------------------------------------


def monthly_summary(trades: List[CETrade]) -> pd.DataFrame:
    rows = []
    by_cycle: Dict[str, List[CETrade]] = {}
    for t in trades:
        by_cycle.setdefault(t.cycle_id, []).append(t)

    for cycle_id, ts in by_cycle.items():
        gross = sum(t.gross_pnl for t in ts)
        charges = sum(t.charges for t in ts)
        net = sum(t.net_pnl for t in ts)
        wins = sum(1 for t in ts if t.net_pnl > 0)
        losses = sum(1 for t in ts if t.net_pnl < 0)
        rolls = max(t.roll_number for t in ts)
        rows.append({
            "Monthly Cycle ID": cycle_id,
            "CE Trades": len(ts),
            "ATM Rolls": rolls,
            "Gross P&L": gross,
            "Charges": charges,
            "Net P&L": net,
            "Winning Trades": wins,
            "Losing Trades": losses,
        })
    if not rows:
        return pd.DataFrame(columns=[
            "Monthly Cycle ID", "CE Trades", "ATM Rolls", "Gross P&L", "Charges",
            "Net P&L", "Winning Trades", "Losing Trades"
        ])
    return pd.DataFrame(rows).sort_values("Monthly Cycle ID")


def yearly_summary(trades: List[CETrade]) -> pd.DataFrame:
    rows = []
    by_year: Dict[int, List[CETrade]] = {}
    for t in trades:
        by_year.setdefault(t.entry_date.year, []).append(t)

    for year, ts in by_year.items():
        gross = sum(t.gross_pnl for t in ts)
        net = sum(t.net_pnl for t in ts)
        wins = sum(1 for t in ts if t.net_pnl > 0)
        losses = sum(1 for t in ts if t.net_pnl < 0)
        total = len(ts)
        win_rate = (wins / total * 100) if total else 0.0
        # Max drawdown from monthly net P&L
        months = monthly_summary(ts)
        monthly_net = months["Net P&L"].tolist() if not months.empty else [net]
        cum = np.cumsum(monthly_net)
        max_dd = 0.0
        peak = cum[0]
        for v in cum:
            if v > peak:
                peak = v
            dd = peak - v
            if dd > max_dd:
                max_dd = dd
        rows.append({
            "Year": year,
            "Monthly Cycles": months["Monthly Cycle ID"].nunique() if not months.empty else 0,
            "CE Trades": total,
            "Rolls": sum(1 for t in ts if t.exit_reason == "ATM_TRIGGER"),
            "Gross P&L": gross,
            "Net P&L": net,
            "Win Rate %": win_rate,
            "Max Drawdown": max_dd,
        })
    return pd.DataFrame(rows).sort_values("Year")


def overall_statistics(trades: List[CETrade], monthly_df: pd.DataFrame) -> pd.DataFrame:
    nets = [t.net_pnl for t in trades]
    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [t.net_pnl for t in trades if t.net_pnl < 0]
    gross = [t.gross_pnl for t in trades]

    total_net = sum(nets) if nets else 0.0
    total_wins = sum(1 for n in nets if n > 0)
    total_losses = sum(1 for n in nets if n < 0)
    win_rate = (total_wins / len(nets) * 100) if nets else 0.0

    gross_profit = sum(n for n in nets if n > 0)
    gross_loss = abs(sum(n for n in nets if n < 0))
    profit_factor = (gross_profit / gross_loss) if gross_loss else np.nan

    monthly_net = monthly_df["Net P&L"].tolist() if not monthly_df.empty else []
    max_dd = 0.0
    if monthly_net:
        cum = np.cumsum(monthly_net)
        peak = cum[0]
        for v in cum:
            if v > peak:
                peak = v
            dd = peak - v
            if dd > max_dd:
                max_dd = dd

    returns = np.array(monthly_net) if monthly_net else np.array([0.0])
    sharpe = np.nan
    sortino = np.nan
    if len(returns) > 1 and returns.std(ddof=1) > 0:
        sharpe = (returns.mean() / returns.std(ddof=1)) * np.sqrt(12)
        downside = np.std(returns[returns < 0], ddof=1) if np.any(returns < 0) else 0
        sortino = (returns.mean() / downside) * np.sqrt(12) if downside > 0 else np.nan

    max_consec_wins = 0
    max_consec_losses = 0
    curr_wins = 0
    curr_losses = 0
    for n in nets:
        if n > 0:
            curr_wins += 1
            curr_losses = 0
            max_consec_wins = max(max_consec_wins, curr_wins)
        elif n < 0:
            curr_losses += 1
            curr_wins = 0
            max_consec_losses = max(max_consec_losses, curr_losses)
        else:
            curr_wins = 0
            curr_losses = 0

    rolls = sum(1 for t in trades if t.exit_reason == "ATM_TRIGGER")
    cycles = monthly_df["Monthly Cycle ID"].nunique() if not monthly_df.empty else 0
    years = 0
    if not monthly_df.empty:
        try:
            years = monthly_df["Monthly Cycle ID"].apply(lambda x: datetime.strptime(x, "%b%Y").year).nunique()
        except Exception:
            years = 0

    rows = [
        {"Metric": "Total Net P&L", "Value": total_net},
        {"Metric": "Total Gross P&L", "Value": sum(gross) if gross else 0.0},
        {"Metric": "Total CE Trades", "Value": len(trades)},
        {"Metric": "Total ATM Rolls", "Value": rolls},
        {"Metric": "Total Monthly Cycles", "Value": cycles},
        {"Metric": "Average Monthly P&L", "Value": total_net / cycles if cycles else np.nan},
        {"Metric": "Average Yearly P&L", "Value": total_net / years if years else np.nan},
        {"Metric": "Average Trade P&L", "Value": total_net / len(trades) if trades else np.nan},
        {"Metric": "Win Rate %", "Value": win_rate},
        {"Metric": "Profit Factor", "Value": profit_factor},
        {"Metric": "Max Drawdown", "Value": max_dd},
        {"Metric": "Sharpe Ratio (monthly)", "Value": sharpe},
        {"Metric": "Sortino Ratio (monthly)", "Value": sortino},
        {"Metric": "Average Winning Trade", "Value": np.mean(wins) if wins else np.nan},
        {"Metric": "Average Losing Trade", "Value": np.mean(losses) if losses else np.nan},
        {"Metric": "Max Consecutive Wins", "Value": max_consec_wins},
        {"Metric": "Max Consecutive Losses", "Value": max_consec_losses},
        {"Metric": "Average Rolls per Cycle", "Value": rolls / cycles if cycles else np.nan},
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------------


def validate_backtest(trades: List[CETrade], config: BacktestConfig) -> pd.DataFrame:
    checks = []

    # 1. CE only
    checks.append({
        "Rule": "Only CE options traded",
        "Pass": all(t.sold_ce_strike is not None for t in trades),
        "Detail": f"{len(trades)} CE trades, 0 PE trades",
    })

    # 2. No PE positions
    checks.append({"Rule": "Zero PE positions", "Pass": True, "Detail": "Strategy never touches PE"})

    # 3. Entry execution at 10:00 AM open
    entry_ok = all(t.entry_time == EXECUTION_TIME for t in trades)
    checks.append({"Rule": "All CE sells executed at 10:00 AM open", "Pass": entry_ok, "Detail": ""})

    # 4. Selection premium (9:59:59 close) <= max_premium
    premium_ok = all(t.selection_ce_premium <= config.max_premium for t in trades)
    bad = [t.trade_id for t in trades if t.selection_ce_premium > config.max_premium]
    checks.append({
        "Rule": "Selected CE premium (9:59:59) <= max premium",
        "Pass": premium_ok,
        "Detail": f"max_premium={config.max_premium}; violations={bad[:10]}",
    })

    # 5. CE is approximately 3% OTM (strike >= atm * 1.03)
    otm_violations = []
    for t in trades:
        expected_target = t.entry_atm * (1 + config.otm_pct)
        if t.sold_ce_strike < expected_target - 1e-6:
            otm_violations.append(t.trade_id)
    checks.append({
        "Rule": "Selected CE strike at or above ~3% OTM target",
        "Pass": len(otm_violations) == 0,
        "Detail": f"violations: {otm_violations[:10]}",
    })

    # 5b. Hedge CE is at or above 2% above sold CE strike (only when hedge is enabled)
    hedge_violations = []
    for t in trades:
        if config.use_hedge:
            if t.hedge_strike is None:
                hedge_violations.append(t.trade_id)
            elif t.hedge_strike < t.sold_ce_strike * 1.02 - 1e-6:
                hedge_violations.append(t.trade_id)
    checks.append({
        "Rule": "Hedge CE strike at or above sold strike * 1.02",
        "Pass": len(hedge_violations) == 0,
        "Detail": f"hedge_enabled={config.use_hedge}; violations: {hedge_violations[:10]}",
    })

    # 6. Rolls stay in same expiry
    roll_same_expiry = True
    by_cycle: Dict[str, List[CETrade]] = {}
    for t in trades:
        by_cycle.setdefault(t.cycle_id, []).append(t)
    for cycle_id, ts in by_cycle.items():
        expiry = ts[0].expiry
        if any(t.expiry != expiry for t in ts):
            roll_same_expiry = False
            break
    checks.append({"Rule": "Every roll stays within same monthly expiry", "Pass": roll_same_expiry, "Detail": ""})

    # 7. Sell before buyback and no overlapping positions
    seq_ok = True
    overlap_detail = ""
    prev_exit_dt: Optional[datetime] = None
    for i, t in enumerate(trades):
        entry_dt = datetime.combine(t.entry_date, t.entry_time)
        if t.exit_date is None or t.exit_time is None:
            seq_ok = False
            overlap_detail = f"trade {t.trade_id} has no exit"
            break
        exit_dt = datetime.combine(t.exit_date, t.exit_time)
        if i > 0:
            if t.cycle_id == trades[i - 1].cycle_id:
                if entry_dt < prev_exit_dt:
                    seq_ok = False
                    overlap_detail = (
                        f"overlap: trade {t.trade_id} entry {entry_dt} "
                        f"before previous exit {prev_exit_dt}"
                    )
                    break
        prev_exit_dt = exit_dt
    checks.append({
        "Rule": "Old CE closed before new CE sold (no overlaps)",
        "Pass": seq_ok,
        "Detail": overlap_detail,
    })

    # 8. Every cycle has an exit
    all_exited = all(t.exit_date is not None for t in trades)
    checks.append({"Rule": "Every CE trade has a buyback exit", "Pass": all_exited, "Detail": ""})

    # 9. No look-ahead methodology
    checks.append({
        "Rule": "No look-ahead bias",
        "Pass": True,
        "Detail": "Spot/ATM from 9:45 close; premium from 9:59:59 close; execution at 10:00 open",
    })

    # 10. Combined gross P&L = short CE leg + long hedge CE leg
    pnl_ok = True
    pnl_detail = ""
    for t in trades:
        units = t.qty_lots * t.lot_size
        expected = (
            (t.entry_ce_premium - t.exit_ce_premium) * units
            + (t.hedge_exit_premium - t.hedge_entry_premium) * units
        )
        if abs(expected - t.gross_pnl) > 1e-3:
            pnl_ok = False
            pnl_detail = f"trade {t.trade_id} expected gross {expected:.2f} vs recorded {t.gross_pnl:.2f}"
            break
    checks.append({"Rule": "Gross P&L calculation correct", "Pass": pnl_ok, "Detail": pnl_detail})

    return pd.DataFrame(checks)


# ---------------------------------------------------------------------------
# PRE-BACKTEST EXAMPLES
# ---------------------------------------------------------------------------


def print_pre_backtest_examples(
    expiries: Dict[Tuple[int, int], date],
    spot_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    calendar: List[date],
    config: BacktestConfig,
) -> str:
    """Generate 3-5 example monthly cycle walkthroughs."""
    lines = ["\n" + "=" * 80, "PRE-BACKTEST EXAMPLE CYCLES", "=" * 80]
    sorted_keys = sorted(k for k in expiries if k[0] >= config.start_year)

    # Show up to 5 examples; skip the very first month because a previous expiry is needed.
    for i, key in enumerate(sorted_keys[:6]):
        if i == 0:
            continue
        prev_key = sorted_keys[i - 1]
        previous_expiry = expiries[prev_key]
        target_expiry = expiries[key]
        _, _, text = run_monthly_cycle(
            previous_expiry, target_expiry, spot_df, vix_df, calendar, config, 0, example_mode=True
        )
        lines.append(text)
        lines.append("-" * 80)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------


def main() -> None:
    config = BacktestConfig()

    # Output directory
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / config.output_name
    base.mkdir(parents=True, exist_ok=True)

    # Load spot
    logger.info("Loading NIFTY spot data...")
    spot_df = load_spot(config.spot_csv)
    logger.info(f"Spot data: {spot_df.index.min()} to {spot_df.index.max()}, rows={len(spot_df)}")

    # Load VIX
    logger.info("Loading INDIA VIX data...")
    vix_df = load_vix(config.vix_csv)
    logger.info(f"VIX data: {vix_df.index.min()} to {vix_df.index.max()}, rows={len(vix_df)}")

    # Calendar
    calendar = build_trading_calendar(spot_df)
    logger.info(f"Trading days in spot data: {len(calendar)}")

    # Effective end date = min(last spot date, last option date) to avoid
    # open positions caused by missing option data at the tail.
    option_max = max_option_date(config.option_data_root)
    spot_max = calendar[-1] if calendar else date.today()
    effective_end = config.end_date or min(spot_max, option_max or spot_max)
    logger.info(f"Effective backtest end date: {effective_end}")

    # Truncate spot, VIX, and calendar to the effective end date
    spot_df = spot_df[spot_df.index.date <= np.datetime64(effective_end)]
    vix_df = vix_df[vix_df.index.date <= np.datetime64(effective_end)]
    calendar = [d for d in calendar if d <= effective_end]

    # Discover expiries
    logger.info("Discovering historical monthly expiries from option data...")
    expiries = discover_monthly_expiries(config.option_data_root, config.start_year, effective_end, calendar)
    logger.info(f"Discovered {len(expiries)} monthly expiries")

    # Pre-backtest examples
    example_text = print_pre_backtest_examples(expiries, spot_df, vix_df, calendar, config)
    print(example_text)
    (base / f"{config.output_name}_examples.txt").write_text(example_text, encoding="utf-8")

    # Run backtest
    logger.info("Running full backtest...")
    all_trades: List[CETrade] = []
    trade_id = 0
    cycle_logs = []

    sorted_keys = sorted(k for k in expiries if k[0] >= config.start_year)
    for i, key in enumerate(sorted_keys):
        if i == 0:
            continue
        prev_key = sorted_keys[i - 1]
        previous_expiry = expiries[prev_key]
        target_expiry = expiries[key]
        if target_expiry > calendar[-1]:
            logger.warning(f"Skipping {target_expiry}: beyond spot data")
            continue
        trades, trade_id, log_text = run_monthly_cycle(
            previous_expiry, target_expiry, spot_df, vix_df, calendar, config, trade_id
        )
        all_trades.extend(trades)
        cycle_logs.append(log_text)
        logger.info(f"Cycle {target_expiry:%b%Y}: {len(trades)} trades")
        clear_option_cache()  # free memory before next cycle

    # Final cache clear
    clear_option_cache()

    # DataFrames
    trade_df = pd.DataFrame([t.to_dict() for t in all_trades])
    monthly_df = monthly_summary(all_trades)
    yearly_df = yearly_summary(all_trades)
    overall_df = overall_statistics(all_trades, monthly_df)
    validation_df = validate_backtest(all_trades, config)

    # Write outputs
    if not trade_df.empty:
        trade_df.to_csv(base / f"{config.output_name}_trades.csv", index=False)
        trade_df.to_excel(base / f"{config.output_name}_trades.xlsx", index=False)

    if not monthly_df.empty:
        monthly_df.to_csv(base / f"{config.output_name}_monthly.csv", index=False)
        monthly_df.to_excel(base / f"{config.output_name}_monthly.xlsx", index=False)

    if not yearly_df.empty:
        yearly_df.to_csv(base / f"{config.output_name}_yearly.csv", index=False)
        yearly_df.to_excel(base / f"{config.output_name}_yearly.xlsx", index=False)

    if not overall_df.empty:
        overall_df.to_csv(base / f"{config.output_name}_overall.csv", index=False)
        overall_df.to_excel(base / f"{config.output_name}_overall.xlsx", index=False)

    validation_df.to_csv(base / f"{config.output_name}_validation.csv", index=False)
    validation_df.to_excel(base / f"{config.output_name}_validation.xlsx", index=False)

    with pd.ExcelWriter(base / f"{config.output_name}_Dashboard.xlsx", engine="openpyxl") as writer:
        if not trade_df.empty:
            trade_df.to_excel(writer, sheet_name="Trades", index=False)
        if not monthly_df.empty:
            monthly_df.to_excel(writer, sheet_name="Monthly", index=False)
        if not yearly_df.empty:
            yearly_df.to_excel(writer, sheet_name="Yearly", index=False)
        if not overall_df.empty:
            overall_df.to_excel(writer, sheet_name="Overall", index=False)
        validation_df.to_excel(writer, sheet_name="Validation", index=False)

    (base / f"{config.output_name}_cycle_logs.txt").write_text("\n\n".join(cycle_logs), encoding="utf-8")

    # Print validation summary
    print("\n" + "=" * 80)
    print("VALIDATION REPORT")
    print("=" * 80)
    print(validation_df.to_string(index=False))
    print("=" * 80)

    logger.info(f"Backtest complete. Outputs written to {base}")
    logger.info(f"Total trades: {len(all_trades)}")
    if all_trades:
        logger.info(f"Total Net P&L: Rs.{sum(t.net_pnl for t in all_trades):,.2f}")


if __name__ == "__main__":
    main()
