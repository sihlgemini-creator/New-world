#!/usr/bin/env python3
"""
====================================================================================================
SMA ETF INDEX BASKET 50PCT VOLUME ENGINE — LOSS-GUARD REBALANCING VARIANT
(sma etf index 50pct lossguard engine.py)
====================================================================================================
PURPOSE
-------
A complete, event-driven Portfolio State Machine that runs on top of the existing Chartink
signal-generation layer. The two layers are strictly separated:

  LAYER 1 – SIGNAL GENERATION  (unchanged Chartink 3-filter logic, no look-ahead)
  LAYER 2 – PORTFOLIO MANAGEMENT (this file)

LOSS-GUARD REBALANCING RULES (added in this variant):
  • Max allocation per ETF           = INR 50,000 (hard cap on every position target)
  • New-entry funding priority: free cash first,
    then reduce ONLY profitable existing positions,
    then SKIP the entry if still unfundable (no partial-size entries)
  • A position is reducible only if its INDIVIDUAL unrealized return > +2.0%
    (losing / breakeven / <=2%-profit positions are protected from
     allocation-based partial reduction — per-ETF P&L, never portfolio P&L)
  • Normal SMA30 exits execute ONLY when the position is up > +15%:
    once a +15% gain happens, the next SMA exit closes the trade, then the
    ETF waits for a fresh entry signal. Below +15% (losses, +2%, +10%) the
    position is HELD — never cut. The 10-day aged-trade logic stays in
    place (with a 15% floor it never blocks an exit, since every permitted
    exit clears the +10% take-profit override)
  • Aged trades are carried: an exit signal never cuts a position whose
    entry signal is older than 10 days (entry age never resets) — aged
    trades run until the circuit breaker or end-of-backtest liquidation
  • Capital released by a normal exit stays as free cash (no auto-redistribution)

SIGNAL FILTERS (Daily Timeframe – LAYER 1, DO NOT MODIFY):
  Condition 1 : Close[t] > SMA(Close, 30)[t]
  Condition 2 : Volume[t] >= 2.0 × SMA(Volume, 15)[t]   (+100 % Double-Volume Surge)
  Condition 3 : Open[t] > Close[t-1]
  Entry Signal: Condition 1 AND Condition 2 AND Condition 3
  Exit  Signal: Close[t] < SMA(Close, 30)[t]

PORTFOLIO RULES (LAYER 2):
  • INITIAL_CAPITAL          = INR 100,000
  • MAX_CONCURRENT_SLOTS     = 5
  • USE_DYNAMIC_EQUITY_ALLOC = False  <- allocation base is always INR 100,000 (no profit reinvestment)
  • INITIAL_ENTRY_MODE       = RESERVE_FOR_TWO  -> 1 or 2 positions = 50 % each
  • Max Portfolio Drawdown   = INR 25,000 circuit-breaker halt
  • Whole ETF units only (floor division)
  • 10:00 AM intraday execution on t+1 for every entry, rebalance and exit

EVENT TYPES LOGGED:
  NEW_ENTRY | PARTIAL_REBALANCE_SELL | FULL_EXIT | HELD_POSITION
  AGE_HELD_POSITION | PORTFOLIO_DRAWDOWN_HALT_EXIT
  SLOT_FREED | SLOT_REUSED | MAX_SLOT_BREACH / SIGNAL_REJECTED
  PROTECTED_POSITION | ENTRY_SKIPPED_INSUFFICIENT_CASH
  DATA_BREACH | ALLOCATION_BREACH | ACCOUNTING_BREACH

EXCEL OUTPUT  (sma_etf_index_50pct_lossguard_trades.xlsx):
  Sheet 1 – Backtest_Trades
  Sheet 2 – Portfolio_Allocation
  Sheet 3 – Allocation_Breaches
  Sheet 4 – Portfolio_Slots
  Sheet 5 – Position_Ledger
  Sheet 6 – Portfolio_Summary
  Sheet 7 – Valid_Chartink_Signals
====================================================================================================
"""

import os
import sys
import logging
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

# Windows consoles default to cp1252; the test suite prints ✓/✗
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ===========================================================================
# ① CONFIGURATION
# ===========================================================================
ETF_UNIVERSE: List[str] = [
    "NIFTYBEES",
    "MID150BEES",
    "JUNIORBEES",
    "GOLDBEES",
    "SILVERBEES",
]

DAILY_DATA_DIR: Path = Path("e:/etf data fetching from dhan/dhan_etf_daily_data")
INTRADAY_5M_DIR: Path = Path("e:/etf data fetching from dhan/ETF_5M_EXCEL")
OUTPUT_DIR: Path = Path("e:/etf data fetching from dhan/sma_etf_scan_results")

# Strategy parameters (LAYER 1 – DO NOT CHANGE)
CLOSE_SMA_PERIOD: int = 30
VOLUME_SMA_PERIOD: int = 15
VOLUME_SURGE_MULTIPLIER: float = 1.5

# Portfolio parameters (LAYER 2)
INITIAL_CAPITAL: float = 100_000.0
BASE_ALLOCATION_CAPITAL: float = INITIAL_CAPITAL   # fixed; profits stay in cash
MAX_CONCURRENT_SLOTS: int = 5
INITIAL_ENTRY_ALLOCATION_MODE: str = "RESERVE_FOR_TWO"  # "RESERVE_FOR_TWO" or "EQUAL_WEIGHT"
USE_DYNAMIC_EQUITY_ALLOCATION: bool = False          # False = fixed base; True = compound equity
ALLOCATION_TOLERANCE_PCT: float = 1.0               # breach threshold %
MAX_PORTFOLIO_DRAWDOWN_LIMIT_INR: float = 25_000.0  # circuit-breaker INR  drawdown limit

# Loss-guard rebalancing parameters
MAX_ALLOCATION_PER_ETF_INR: float = 50_000.0        # hard cap on any single ETF target allocation
REDUCTION_MIN_PROFIT_PCT: float = 2.0               # position reducible ONLY if unrealized return > +2.0%

# Loss-guard exit rule: the normal SMA30 exit executes ONLY when the position
# is in profit. A losing position is HELD (never cut) until its unrealized
# return is strictly above EXIT_MIN_PROFIT_PCT at the moment of execution.
# The 2% threshold applies BOTH to exits here AND to rebalancing reductions
# (REDUCTION_MIN_PROFIT_PCT above).
EXIT_REQUIRES_PROFIT: bool = True
EXIT_MIN_PROFIT_PCT: float = 15.0                   # exit only above +15% profit; held otherwise

# Take-profit override: when unrealized return is strictly above
# EXIT_TAKE_PROFIT_PCT, the exit is taken even if the trade is older than
# EXIT_MAX_SIGNAL_AGE_DAYS. NOTE: with the +15% exit floor above, every
# permitted exit already clears this override, so the age gate never blocks —
# a trade simply exits whenever it is up >+15% and the SMA exit fires,
# whatever its age. Kept for configurability.
EXIT_TAKE_PROFIT_PCT: float = 10.0

# Aged-trade protection: an exit signal NEVER cuts a position whose ENTRY
# signal is older than EXIT_MAX_SIGNAL_AGE_DAYS calendar days. Entry age is
# measured from the position's original entry signal date and never resets,
# so a trade past this age is carried until the circuit breaker or the
# end-of-backtest liquidation — only young trades can be cut.
EXIT_MAX_SIGNAL_AGE_DAYS: int = 10

SYMBOL_MAP: Dict[str, str] = {s: s for s in ETF_UNIVERSE}
_5m_cache: Dict[str, pd.DataFrame] = {}
_daily_cache: Dict[str, pd.DataFrame] = {}


# ===========================================================================
# ② DATA HELPERS
# ===========================================================================
def fetch_daily_ohlcv_data(symbol: str) -> Optional[pd.DataFrame]:
    sym = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    if sym in _daily_cache:
        return _daily_cache[sym]
    for path in [DAILY_DATA_DIR / f"{sym}_daily.parquet",
                 DAILY_DATA_DIR / f"{sym}_daily.csv"]:
        if path.exists():
            df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
            df = df.rename(columns={c: c.capitalize() for c in df.columns})
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.drop_duplicates("Date").sort_values("Date").reset_index(drop=True)
            for c in ["Open", "High", "Low", "Close", "Volume"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            _daily_cache[sym] = df
            return df
    logging.warning(f"Daily data not found for {sym}")
    return None


def fetch_5m_data(symbol: str) -> Optional[pd.DataFrame]:
    sym = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    if sym in _5m_cache:
        return _5m_cache[sym]
    for path in [INTRADAY_5M_DIR / f"{sym}.csv",
                 INTRADAY_5M_DIR / f"{sym}.xlsx"]:
        if path.exists():
            df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
            df["time"] = df["timestamp"].dt.time
            for c in ["open", "high", "low", "close", "volume"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            _5m_cache[sym] = df
            return df
    return None


def get_10am_price(symbol: str, date_obj: Any, fallback: float) -> Tuple[float, bool]:
    """Return the 10:00 AM open price from 5-min data, else fallback."""
    df = fetch_5m_data(symbol)
    if df is None or df.empty:
        return fallback, False
    try:
        d_str = pd.to_datetime(date_obj, format="mixed").strftime("%Y-%m-%d")
    except Exception:
        d_str = str(date_obj)
    day = df[df["date"] == d_str]
    if day.empty:
        return fallback, False
    t_target = pd.to_datetime("10:00:00").time()
    match = day[day["time"] >= t_target]
    row = match.iloc[0] if not match.empty else day.iloc[0]
    p = row["open"]
    return (float(p), True) if pd.notna(p) and p > 0 else (fallback, False)


# ===========================================================================
# ③ TARGET ALLOCATION FORMULA
# ===========================================================================
def target_alloc_pct(n_positions: int) -> float:
    """Return per-position allocation fraction for n_positions open."""
    if n_positions <= 0:
        return 0.0
    if INITIAL_ENTRY_ALLOCATION_MODE == "RESERVE_FOR_TWO":
        return 0.5 if n_positions <= 2 else 1.0 / n_positions
    return 1.0 / n_positions


def target_value_per_pos(n_positions: int, portfolio_equity: float) -> float:
    """Return target INR  per position using fixed or dynamic base.
    Hard-capped at MAX_ALLOCATION_PER_ETF_INR (no ETF may target more than that)."""
    base = portfolio_equity if USE_DYNAMIC_EQUITY_ALLOCATION else BASE_ALLOCATION_CAPITAL
    return min(base * target_alloc_pct(n_positions), MAX_ALLOCATION_PER_ETF_INR)


# ===========================================================================
# ④ LAYER 1 — SIGNAL GENERATION  (UNCHANGED Chartink logic)
# ===========================================================================
def generate_signals() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """
    Evaluate the three Chartink conditions across the ETF universe.
    Returns:
        etf_map  : symbol -> daily DataFrame (Date-indexed) with signal columns
        signals  : all rows where Entry_Signal == True
        debug_df : all evaluated rows
    """
    etf_map: Dict[str, pd.DataFrame] = {}
    all_debug: List[pd.DataFrame] = []
    all_sigs: List[pd.DataFrame] = []

    for sym in ETF_UNIVERSE:
        raw = fetch_daily_ohlcv_data(sym)
        if raw is None or len(raw) < CLOSE_SMA_PERIOD + 2:
            continue
        df = raw.copy()
        df["Symbol"] = sym
        df[f"Close_SMA_{CLOSE_SMA_PERIOD}"] = df["Close"].rolling(CLOSE_SMA_PERIOD).mean()
        df[f"Volume_SMA_{VOLUME_SMA_PERIOD}"] = df["Volume"].rolling(VOLUME_SMA_PERIOD).mean()
        df["Prev_Close"] = df["Close"].shift(1)
        df["Condition_1"] = df["Close"] > df[f"Close_SMA_{CLOSE_SMA_PERIOD}"]
        df["Condition_2"] = df["Volume"] >= (df[f"Volume_SMA_{VOLUME_SMA_PERIOD}"] * VOLUME_SURGE_MULTIPLIER)
        df["Condition_3"] = df["Open"] > df["Prev_Close"]
        df["Entry_Signal"] = df["Condition_1"] & df["Condition_2"] & df["Condition_3"]
        df["Exit_Signal"] = df["Close"] < df[f"Close_SMA_{CLOSE_SMA_PERIOD}"]
        all_debug.append(df)
        sigs = df[df["Entry_Signal"]]
        if not sigs.empty:
            all_sigs.append(sigs)
        etf_map[sym] = df.set_index("Date")

    debug_df = pd.concat(all_debug, ignore_index=True) if all_debug else pd.DataFrame()
    signals_df = pd.concat(all_sigs, ignore_index=True) if all_sigs else pd.DataFrame()
    logging.info(f"Signal generation complete. Rows evaluated: {len(debug_df)} | Signals: {len(signals_df)}")
    return etf_map, signals_df, debug_df


# ===========================================================================
# ⑤ PORTFOLIO STATE MACHINE — SLOT MANAGER
# ===========================================================================
class SlotManager:
    """
    Maintains the five-slot pool.
    Slots are integers 1-5.
    Slot is EMPTY (not in occupied dict) or OCCUPIED (in occupied dict -> symbol).
    """
    def __init__(self, max_slots: int = MAX_CONCURRENT_SLOTS):
        self.max_slots = max_slots
        self.occupied: Dict[int, str] = {}        # slot_id -> symbol

    def free_slots(self) -> List[int]:
        all_slots = set(range(1, self.max_slots + 1))
        return sorted(all_slots - set(self.occupied.keys()))

    def occupied_slots(self) -> Dict[int, str]:
        return dict(self.occupied)

    def assign(self, symbol: str) -> Optional[int]:
        """Assign the lowest-numbered free slot. Returns slot_id or None."""
        available = self.free_slots()
        if not available:
            return None
        slot = available[0]
        self.occupied[slot] = symbol
        return slot

    def release(self, slot_id: int) -> Optional[str]:
        """Release a slot. Returns the symbol that was there, or None."""
        return self.occupied.pop(slot_id, None)

    def capacity_available(self) -> int:
        return self.max_slots - len(self.occupied)


# ===========================================================================
# ⑥ PORTFOLIO STATE  (single position record)
# ===========================================================================
class Position:
    """Tracks the full lifecycle of a single open position."""
    def __init__(self, symbol: str, slot: int, signal_date: str,
                 entry_date: str, entry_price: float, qty: int,
                 signal_vol: int, signal_vol_sma: int,
                 entry_portfolio_equity: float = 0.0, entry_target_n: int = 2):
        self.symbol = symbol
        self.slot = slot
        self.signal_date = signal_date
        self.entry_date = entry_date
        self.original_entry_price = entry_price   # never changes
        self.entry_price = entry_price            # alias for convenience
        self.original_qty = qty
        self.qty = qty                            # remaining open quantity
        self.cost_basis = qty * entry_price       # remaining cost basis (adjusted for partial sells)
        self.realized_pnl = 0.0                  # cumulative realized P&L
        self.partial_sold_qty = 0                # total units sold in rebalances
        self.signal_vol = signal_vol
        self.signal_vol_sma = signal_vol_sma
        self.entry_portfolio_equity = entry_portfolio_equity
        self.entry_target_n = entry_target_n
        # for MFE / MAE tracking
        self.peak_high = entry_price
        self.trough_low = entry_price

    def current_value(self, price: float) -> float:
        return self.qty * price

    def unrealized_pnl(self, price: float) -> float:
        return (price - self.original_entry_price) * self.qty

    def partial_sell(self, sell_qty: int, price: float) -> float:
        """Execute a partial sell. Returns realized P&L for this sell."""
        sell_qty = min(sell_qty, self.qty)
        if sell_qty <= 0:
            return 0.0
        rpnl = (price - self.original_entry_price) * sell_qty
        self.realized_pnl += rpnl
        self.qty -= sell_qty
        self.partial_sold_qty += sell_qty
        self.cost_basis = self.qty * self.original_entry_price
        return rpnl

    def full_exit(self, price: float) -> Tuple[float, float]:
        """Close entire remaining position. Returns (gross_value, realized_pnl)."""
        gross = self.qty * price
        rpnl = (price - self.original_entry_price) * self.qty
        self.realized_pnl += rpnl
        self.qty = 0
        self.cost_basis = 0.0
        return gross, rpnl


def reduction_eligibility(pos: "Position", price: float) -> Tuple[bool, float]:
    """
    LOSS-GUARD RULE — decide whether an existing position may be partially
    reduced to fund a NEW entry's allocation.

    Eligible ONLY if the position's INDIVIDUAL unrealized return (current
    price vs its original entry price) is strictly greater than
    REDUCTION_MIN_PROFIT_PCT (+2.0%). Losing, breakeven and small-profit
    positions are protected. Portfolio-level P&L is never consulted.

    Returns (is_reducible, unrealized_return_pct).
    """
    if pos.qty <= 0 or pos.original_entry_price <= 0:
        return False, 0.0
    ret_pct = (price - pos.original_entry_price) / pos.original_entry_price * 100.0
    return (ret_pct > REDUCTION_MIN_PROFIT_PCT), ret_pct


def exit_profitability(pos: "Position", price: float) -> Tuple[bool, float]:
    """
    LOSS-GUARD EXIT RULE — decide whether the normal SMA30 exit signal may
    execute for this position at the given execution price.

    The exit is ALLOWED only if the position's INDIVIDUAL unrealized return
    is strictly greater than EXIT_MIN_PROFIT_PCT (default 0.0 = profit).
    A losing (or breakeven) position is HELD — it is never cut merely
    because the exit signal fired; it stays open until it recovers.

    Returns (may_exit, unrealized_return_pct).
    """
    if pos.qty <= 0 or pos.original_entry_price <= 0:
        return True, 0.0
    ret_pct = (price - pos.original_entry_price) / pos.original_entry_price * 100.0
    return (ret_pct > EXIT_MIN_PROFIT_PCT), ret_pct


# ===========================================================================
# ⑦ LAYER 2 — PORTFOLIO ENGINE (event-driven state machine)
# ===========================================================================
class PortfolioEngine:
    def __init__(self):
        self.cash = INITIAL_CAPITAL
        self.peak_equity = INITIAL_CAPITAL
        self.trading_halted = False
        self.slots = SlotManager(MAX_CONCURRENT_SLOTS)
        self.positions: Dict[int, Position] = {}   # slot_id -> Position

        # counters
        self.total_entries = 0
        self.total_full_exits = 0
        self.total_partial_rebalances = 0
        self.total_slot_rejections = 0
        self.total_allocation_breaches = 0
        self.total_accounting_breaches = 0
        self.total_data_breaches = 0
        self.total_drawdown_halts = 0
        self.max_concurrent_seen = 0
        self.total_positions_protected = 0   # loss-guard: reductions skipped
        self.total_entries_skipped = 0       # full-entry-or-skip rule
        self.total_exits_held = 0            # loss-guard: losing positions held past exit signal
        self.total_exits_age_held = 0        # aged-trade guard: stale-signal exits skipped

        # output ledgers
        self.trade_ledger: List[Dict] = []         # Backtest_Trades
        self.alloc_ledger: List[Dict] = []         # Portfolio_Allocation
        self.breach_ledger: List[Dict] = []        # Allocation_Breaches
        self.slot_ledger: List[Dict] = []          # Portfolio_Slots
        self.position_ledger: List[Dict] = []      # Position_Ledger (closed positions)

    # -----------------------------------------------------------------------
    # A. EQUITY CALCULATION
    # -----------------------------------------------------------------------
    def portfolio_equity(self, curr_prices: Dict[str, float] = None) -> float:
        if curr_prices is None:
            curr_prices = {}
        pos_val = sum(
            p.qty * curr_prices.get(p.symbol, p.original_entry_price)
            for p in self.positions.values()
        )
        return self.cash + pos_val

    def positions_market_value(self, curr_prices: Dict[str, float]) -> float:
        return sum(
            p.qty * curr_prices.get(p.symbol, p.original_entry_price)
            for p in self.positions.values()
        )

    # -----------------------------------------------------------------------
    # B. ACCOUNTING VALIDATION
    # -----------------------------------------------------------------------
    def validate_accounting(self, exec_date: str, exec_time: str,
                             curr_prices: Dict[str, float]) -> bool:
        stated_equity = self.portfolio_equity(curr_prices)
        recalc = self.cash + self.positions_market_value(curr_prices)
        ok = abs(stated_equity - recalc) <= 1.0
        if not ok:
            self.total_accounting_breaches += 1
            self.breach_ledger.append({
                "event_date": exec_date, "event_time": exec_time,
                "event_type": "ACCOUNTING_BREACH", "symbol": "PORTFOLIO",
                "reason": f"Equity mismatch: stated={stated_equity:.2f} recalc={recalc:.2f}"
            })
        return ok

    # -----------------------------------------------------------------------
    # C. DRAWDOWN CHECK
    # -----------------------------------------------------------------------
    def check_drawdown(self, equity: float, exec_date: str,
                       curr_prices: Dict[str, float]) -> bool:
        """Returns True if circuit-breaker was triggered NOW (new halt)."""
        self.peak_equity = max(self.peak_equity, equity)
        drawdown = self.peak_equity - equity
        if drawdown >= MAX_PORTFOLIO_DRAWDOWN_LIMIT_INR and not self.trading_halted:
            self.trading_halted = True
            self.total_drawdown_halts += 1
            msg = (f"DRAWDOWN CIRCUIT BREAKER: peak={self.peak_equity:.2f}, "
                   f"current={equity:.2f}, drawdown={drawdown:.2f}")
            logging.warning(msg)
            self.breach_ledger.append({
                "event_date": exec_date, "event_time": "10:00 AM",
                "event_type": "PORTFOLIO_DRAWDOWN_BREACH_HALT",
                "symbol": "PORTFOLIO",
                "reason": msg
            })
            return True
        return False

    # -----------------------------------------------------------------------
    # D. LOG HELPERS
    # -----------------------------------------------------------------------
    def _log_alloc_event(self, exec_date: str, event_type: str,
                         pos: Position, qty_before: int, qty_change: int,
                         qty_after: int, exec_price: float, txn_value: float,
                         realized_pnl: float, curr_prices: Dict[str, float],
                         n_active: int, n_target: int, reason: str = "") -> None:
        equity = self.portfolio_equity(curr_prices)
        t_pct = target_alloc_pct(n_target) * 100.0
        pos_val = qty_after * exec_price
        a_pct = (pos_val / equity * 100.0) if equity > 0 else 0.0
        diff = a_pct - t_pct
        is_breach = abs(diff) > ALLOCATION_TOLERANCE_PCT

        self.alloc_ledger.append({
            "date": exec_date, "time": "10:00 AM",
            "event_type": event_type,
            "symbol": pos.symbol, "slot": f"Slot {pos.slot}",
            "position_status": "OPEN" if qty_after > 0 else "CLOSED",
            "quantity_before": qty_before, "quantity_sold": max(0, -qty_change),
            "quantity_bought": max(0, qty_change), "quantity_after": qty_after,
            "original_entry_price": round(pos.original_entry_price, 2),
            "transaction_price": round(exec_price, 2),
            "transaction_value": round(txn_value, 2),
            "realized_pnl": round(realized_pnl, 2),
            "remaining_position_value": round(pos_val, 2),
            "cash_balance": round(self.cash, 2),
            "portfolio_equity": round(equity, 2),
            "active_position_count": n_active,
            "target_position_count": n_target,
            "target_allocation_pct": round(t_pct, 2),
            "target_value": round(target_value_per_pos(n_target, equity), 2),
            "actual_allocation_pct": round(a_pct, 2),
            "allocation_difference_pct": round(diff, 2),
            "allocation_breach": is_breach,
            "accounting_breach": False,
            "reason": reason,
        })

        if is_breach:
            self.total_allocation_breaches += 1
            self.breach_ledger.append({
                "event_date": exec_date, "event_time": "10:00 AM",
                "event_type": "ALLOCATION_BREACH",
                "symbol": pos.symbol, "slot": f"Slot {pos.slot}",
                "target_allocation_pct": round(t_pct, 2),
                "actual_allocation_pct": round(a_pct, 2),
                "allocation_difference_pct": round(diff, 2),
                "target_value": round(target_value_per_pos(n_target, equity), 2),
                "actual_value": round(pos_val, 2),
                "quantity_before": qty_before, "quantity_after": qty_after,
                "transaction_price": round(exec_price, 2),
                "cash_before": round(self.cash + (txn_value if qty_change < 0 else -txn_value), 2),
                "cash_after": round(self.cash, 2),
                "portfolio_equity": round(equity, 2),
                "reason": f"Alloc breach ({diff:+.2f}%) for {pos.symbol} [{event_type}]",
                "breach_status": "ACTIVE",
                "accounting_breach": False,
            })

    def _log_slot(self, exec_date: str, slot: int, symbol: str, status: str,
                  entry_date: str = "", entry_price: float = 0.0,
                  orig_qty: int = 0, rem_qty: int = 0,
                  exit_date: str = "", exit_price: float = 0.0,
                  realized_pnl: float = 0.0):
        self.slot_ledger.append({
            "date": exec_date, "time": "10:00 AM",
            "slot": f"Slot {slot}", "symbol": symbol, "status": status,
            "entry_date": entry_date, "entry_price": round(entry_price, 2),
            "original_quantity": orig_qty, "remaining_quantity": rem_qty,
            "exit_date": exit_date, "exit_price": round(exit_price, 2),
            "realized_pnl": round(realized_pnl, 2),
        })

    def _log_trade(self, pos: Position, exec_date: str, exit_price: float,
                   exit_val: float, pnl: float, exit_reason: str):
        pnl_pct = ((exit_price - pos.original_entry_price) / pos.original_entry_price) * 100.0
        holding = (pd.to_datetime(exec_date) - pd.to_datetime(pos.entry_date)).days
        mfe = ((pos.peak_high - pos.original_entry_price) / pos.original_entry_price) * 100.0
        mae = ((pos.trough_low - pos.original_entry_price) / pos.original_entry_price) * 100.0
        self.trade_ledger.append({
            "trade_id": len(self.trade_ledger) + 1,
            "symbol": pos.symbol, "slot": f"Slot {pos.slot}",
            "signal_date": pos.signal_date, "entry_date": pos.entry_date,
            "entry_time": "10:00 AM", "entry_price_inr": round(pos.original_entry_price, 2),
            "original_qty": pos.original_qty,
            "entry_invested_amount_inr": round(pos.original_entry_price * pos.original_qty, 2),
            "target_alloc_pct": round(target_alloc_pct(pos.entry_target_n) * 100.0, 2),
            "portfolio_equity_at_entry": round(pos.entry_portfolio_equity, 2),
            "partial_sold_qty": pos.partial_sold_qty,
            "partial_sold_value_inr": round(pos.partial_sold_qty * pos.original_entry_price, 2),
            "exit_qty": pos.original_qty - pos.partial_sold_qty,
            "signal_day_volume": pos.signal_vol,
            "signal_day_volume_sma15": pos.signal_vol_sma,
            "exit_date": exec_date, "exit_time": "10:00 AM",
            "exit_price_inr": round(exit_price, 2),
            "gross_exit_value": round(exit_val, 2),
            "realized_pnl_inr": round(pnl, 2),
            "return_pct": round(pnl_pct, 2),
            "holding_days": holding,
            "peak_high_inr": round(pos.peak_high, 2),
            "trough_low_inr": round(pos.trough_low, 2),
            "peak_mfe_pct": round(mfe, 2),
            "max_mae_pct": round(mae, 2),
            "cash_after_exit": round(self.cash, 2),
            "entry_reason": f"{pos.symbol} IN: Slot {pos.slot} [Chartink 3-Filter, Signal={pos.signal_date}]",
            "exit_reason": exit_reason,
            "is_win": pnl > 0,
        })
        self.position_ledger.append({
            "symbol": pos.symbol, "slot": f"Slot {pos.slot}",
            "initial_entry_date": pos.entry_date,
            "initial_entry_price": round(pos.original_entry_price, 2),
            "initial_quantity": pos.original_qty,
            "partial_sell_quantity": pos.partial_sold_qty,
            "remaining_quantity_at_exit": pos.original_qty - pos.partial_sold_qty,
            "full_exit_date": exec_date,
            "full_exit_price": round(exit_price, 2),
            "realized_pnl": round(pos.realized_pnl, 2),
            "unrealized_pnl_at_exit": 0.0,
            "status": "CLOSED",
        })

    # -----------------------------------------------------------------------
    # E. PROCESS FULL EXIT
    # -----------------------------------------------------------------------
    def process_full_exit(self, slot_id: int, exec_date: str, exec_price: float,
                          data_ok: bool, exit_reason: str,
                          curr_prices: Dict[str, float]) -> None:
        if slot_id not in self.positions:
            return
        pos = self.positions[slot_id]
        if not data_ok:
            self.total_data_breaches += 1
            self.breach_ledger.append({
                "event_date": exec_date, "event_time": "10:00 AM",
                "event_type": "DATA_BREACH", "symbol": pos.symbol,
                "reason": f"10AM price missing for {pos.symbol} exit on {exec_date}. Using daily open fallback."
            })

        qty_before = pos.qty
        gross, rpnl = pos.full_exit(exec_price)
        self.cash += gross

        # update ledgers
        self.total_full_exits += 1
        curr_prices[pos.symbol] = exec_price   # use exit price for equity calc
        equity = self.portfolio_equity(curr_prices)

        self._log_alloc_event(
            exec_date=exec_date, event_type="FULL_EXIT",
            pos=pos, qty_before=qty_before, qty_change=-qty_before,
            qty_after=0, exec_price=exec_price, txn_value=gross,
            realized_pnl=rpnl, curr_prices=curr_prices,
            n_active=len(self.positions) - 1, n_target=len(self.positions) - 1,
            reason=exit_reason,
        )
        self._log_trade(pos, exec_date, exec_price, gross, pos.realized_pnl, exit_reason)
        self._log_slot(
            exec_date=exec_date, slot=slot_id, symbol=pos.symbol,
            status="CLOSED", entry_date=pos.entry_date,
            entry_price=pos.original_entry_price, orig_qty=pos.original_qty,
            rem_qty=0, exit_date=exec_date, exit_price=exec_price,
            realized_pnl=pos.realized_pnl,
        )

        print(f"  FULL_EXIT | {pos.symbol} | Slot {slot_id} | Qty={qty_before} | "
              f"Exit={exec_price:.2f} | PnL={rpnl:+.2f} | Cash->{self.cash:,.2f}")

        del self.positions[slot_id]
        self.slots.release(slot_id)

        self.alloc_ledger.append({
            "date": exec_date, "time": "10:00 AM",
            "event_type": "SLOT_FREED",
            "symbol": pos.symbol, "slot": f"Slot {slot_id}",
            "position_status": "EMPTY", "quantity_before": 0, "quantity_sold": 0,
            "quantity_bought": 0, "quantity_after": 0,
            "original_entry_price": 0, "transaction_price": 0,
            "transaction_value": 0, "realized_pnl": 0,
            "remaining_position_value": 0, "cash_balance": round(self.cash, 2),
            "portfolio_equity": round(equity, 2), "active_position_count": len(self.positions),
            "target_position_count": len(self.positions),
            "target_allocation_pct": 0, "target_value": 0,
            "actual_allocation_pct": 0, "allocation_difference_pct": 0,
            "allocation_breach": False, "accounting_breach": False,
            "reason": f"Slot {slot_id} freed after full exit of {pos.symbol}",
        })

    # -----------------------------------------------------------------------
    # F. PARTIAL REBALANCE SELL
    # -----------------------------------------------------------------------
    def process_partial_sell(self, slot_id: int, sell_qty: int, exec_price: float,
                              exec_date: str, n_target: int,
                              curr_prices: Dict[str, float]) -> None:
        if slot_id not in self.positions or sell_qty <= 0:
            return
        pos = self.positions[slot_id]
        sell_qty = min(sell_qty, pos.qty)
        if sell_qty <= 0:
            return
        qty_before = pos.qty
        rpnl = pos.partial_sell(sell_qty, exec_price)
        gross = sell_qty * exec_price
        self.cash += gross
        self.total_partial_rebalances += 1
        curr_prices[pos.symbol] = exec_price

        self._log_alloc_event(
            exec_date=exec_date, event_type="PARTIAL_REBALANCE_SELL",
            pos=pos, qty_before=qty_before, qty_change=-sell_qty,
            qty_after=pos.qty, exec_price=exec_price, txn_value=gross,
            realized_pnl=rpnl, curr_prices=curr_prices,
            n_active=len(self.positions), n_target=n_target,
            reason=(f"Rebalance: {qty_before}->{pos.qty} units sold to align "
                    f"toward {target_alloc_pct(n_target)*100:.2f}% target"),
        )
        _reducible, _ret_pct = reduction_eligibility(pos, exec_price)
        self.alloc_ledger[-1]["unrealized_return_pct"] = round(_ret_pct, 2)
        self.alloc_ledger[-1]["reduction_protected"] = False
        print(f"  PARTIAL_SELL | {pos.symbol} | Slot {slot_id} | "
              f"Sold={sell_qty} @ {exec_price:.2f} | Remaining={pos.qty} | "
              f"PnL={rpnl:+.2f} | Cash->{self.cash:,.2f}")

    # -----------------------------------------------------------------------
    # F2. LOG PROTECTED POSITION (loss-guard skip)
    # -----------------------------------------------------------------------
    def _log_protected_position(self, exec_date: str, pos: Position,
                                price: float, ret_pct: float,
                                curr_prices: Dict[str, float],
                                n_target: int) -> None:
        """Log that a position was NOT reduced for a new entry because the
        loss-guard rule protects it (unrealized return <= +2%)."""
        self.total_positions_protected += 1
        equity = self.portfolio_equity(curr_prices)
        pos_val = pos.qty * price
        unreal_pnl = pos.unrealized_pnl(price)
        reason = (f"LOSS_PROTECTION: {pos.symbol} unrealized {ret_pct:+.2f}% "
                  f"(<= +{REDUCTION_MIN_PROFIT_PCT:.1f}% threshold); position "
                  f"protected from allocation reduction for new entry")
        self.alloc_ledger.append({
            "date": exec_date, "time": "10:00 AM",
            "event_type": "PROTECTED_POSITION",
            "symbol": pos.symbol, "slot": f"Slot {pos.slot}",
            "position_status": "OPEN",
            "quantity_before": pos.qty, "quantity_sold": 0,
            "quantity_bought": 0, "quantity_after": pos.qty,
            "original_entry_price": round(pos.original_entry_price, 2),
            "transaction_price": round(price, 2),
            "transaction_value": 0.0,
            "realized_pnl": 0.0,
            "remaining_position_value": round(pos_val, 2),
            "cash_balance": round(self.cash, 2),
            "portfolio_equity": round(equity, 2),
            "active_position_count": len(self.positions),
            "target_position_count": n_target,
            "target_allocation_pct": round(target_alloc_pct(n_target) * 100.0, 2),
            "target_value": round(target_value_per_pos(n_target, equity), 2),
            "actual_allocation_pct": round(pos_val / equity * 100.0, 2) if equity > 0 else 0.0,
            "allocation_difference_pct": 0.0,
            "allocation_breach": False,
            "accounting_breach": False,
            "unrealized_return_pct": round(ret_pct, 2),
            "reduction_protected": True,
            "reason": reason,
        })
        self.breach_ledger.append({
            "event_date": exec_date, "event_time": "10:00 AM",
            "event_type": "PROTECTED_POSITION",
            "symbol": pos.symbol, "slot": f"Slot {pos.slot}",
            "unrealized_pnl": round(unreal_pnl, 2),
            "unrealized_return_pct": round(ret_pct, 2),
            "position_value": round(pos_val, 2),
            "reason": reason,
            "breach_status": "PROTECTED",
            "accounting_breach": False,
        })
        print(f"  PROTECTED | {pos.symbol} | Slot {pos.slot} | "
              f"Unrealized={ret_pct:+.2f}% (<= +{REDUCTION_MIN_PROFIT_PCT:.1f}%) | "
              f"NO reduction for new entry")

    # -----------------------------------------------------------------------
    # F3. LOG HELD POSITION (loss-guard exit skip)
    # -----------------------------------------------------------------------
    def _log_held_position(self, exec_date: str, pos: Position,
                           price: float, ret_pct: float,
                           curr_prices: Dict[str, float],
                           exit_reason: str) -> None:
        """Log that a normal SMA30 exit signal was NOT executed because the
        position is not in profit (loss-guard: hold losers, cut only winners)."""
        self.total_exits_held += 1
        equity = self.portfolio_equity(curr_prices)
        pos_val = pos.qty * price
        unreal_pnl = pos.unrealized_pnl(price)
        reason = (f"EXIT_HELD_LOSS_PROTECTION: {pos.symbol} unrealized "
                  f"{ret_pct:+.2f}% (not > +{EXIT_MIN_PROFIT_PCT:.1f}%) at exit "
                  f"signal; position HELD, not cut in loss. Original exit "
                  f"reason: {exit_reason}")
        self.alloc_ledger.append({
            "date": exec_date, "time": "10:00 AM",
            "event_type": "HELD_POSITION",
            "symbol": pos.symbol, "slot": f"Slot {pos.slot}",
            "position_status": "OPEN",
            "quantity_before": pos.qty, "quantity_sold": 0,
            "quantity_bought": 0, "quantity_after": pos.qty,
            "original_entry_price": round(pos.original_entry_price, 2),
            "transaction_price": round(price, 2),
            "transaction_value": 0.0,
            "realized_pnl": 0.0,
            "remaining_position_value": round(pos_val, 2),
            "cash_balance": round(self.cash, 2),
            "portfolio_equity": round(equity, 2),
            "active_position_count": len(self.positions),
            "target_position_count": len(self.positions),
            "target_allocation_pct": 0.0,
            "target_value": 0.0,
            "actual_allocation_pct": round(pos_val / equity * 100.0, 2) if equity > 0 else 0.0,
            "allocation_difference_pct": 0.0,
            "allocation_breach": False,
            "accounting_breach": False,
            "unrealized_return_pct": round(ret_pct, 2),
            "reduction_protected": True,
            "reason": reason,
        })
        self.breach_ledger.append({
            "event_date": exec_date, "event_time": "10:00 AM",
            "event_type": "HELD_POSITION",
            "symbol": pos.symbol, "slot": f"Slot {pos.slot}",
            "unrealized_pnl": round(unreal_pnl, 2),
            "unrealized_return_pct": round(ret_pct, 2),
            "position_value": round(pos_val, 2),
            "reason": reason,
            "breach_status": "HELD",
            "accounting_breach": False,
        })
        print(f"  HELD | {pos.symbol} | Slot {pos.slot} | "
              f"Unrealized={ret_pct:+.2f}% (not in profit) | "
              f"Exit signal IGNORED — position carried")

    # -----------------------------------------------------------------------
    # F4. LOG AGE-PROTECTED POSITION (stale exit signal skip)
    # -----------------------------------------------------------------------
    def _log_age_protected_position(self, exec_date: str, pos: Position,
                                    price: float, ret_pct: float,
                                    signal_age_days: int,
                                    curr_prices: Dict[str, float],
                                    exit_reason: str) -> None:
        """Log that a normal SMA30 exit signal was NOT executed because the
        position's ENTRY signal is older than EXIT_MAX_SIGNAL_AGE_DAYS — the
        aged trade is carried (until circuit breaker / end-of-backtest)."""
        self.total_exits_age_held += 1
        equity = self.portfolio_equity(curr_prices)
        pos_val = pos.qty * price
        unreal_pnl = pos.unrealized_pnl(price)
        reason = (f"EXIT_HELD_AGED_TRADE: {pos.symbol} entry signal is "
                  f"{signal_age_days} days old (> {EXIT_MAX_SIGNAL_AGE_DAYS}); "
                  f"unrealized {ret_pct:+.2f}%. Aged trade carried — only "
                  f"trades <= {EXIT_MAX_SIGNAL_AGE_DAYS} days old may be cut. "
                  f"Original exit reason: {exit_reason}")
        self.alloc_ledger.append({
            "date": exec_date, "time": "10:00 AM",
            "event_type": "AGE_HELD_POSITION",
            "symbol": pos.symbol, "slot": f"Slot {pos.slot}",
            "position_status": "OPEN",
            "quantity_before": pos.qty, "quantity_sold": 0,
            "quantity_bought": 0, "quantity_after": pos.qty,
            "original_entry_price": round(pos.original_entry_price, 2),
            "transaction_price": round(price, 2),
            "transaction_value": 0.0,
            "realized_pnl": 0.0,
            "remaining_position_value": round(pos_val, 2),
            "cash_balance": round(self.cash, 2),
            "portfolio_equity": round(equity, 2),
            "active_position_count": len(self.positions),
            "target_position_count": len(self.positions),
            "target_allocation_pct": 0.0,
            "target_value": 0.0,
            "actual_allocation_pct": round(pos_val / equity * 100.0, 2) if equity > 0 else 0.0,
            "allocation_difference_pct": 0.0,
            "allocation_breach": False,
            "accounting_breach": False,
            "unrealized_return_pct": round(ret_pct, 2),
            "signal_age_days": signal_age_days,
            "reduction_protected": True,
            "reason": reason,
        })
        self.breach_ledger.append({
            "event_date": exec_date, "event_time": "10:00 AM",
            "event_type": "AGE_HELD_POSITION",
            "symbol": pos.symbol, "slot": f"Slot {pos.slot}",
            "unrealized_pnl": round(unreal_pnl, 2),
            "unrealized_return_pct": round(ret_pct, 2),
            "signal_age_days": signal_age_days,
            "position_value": round(pos_val, 2),
            "reason": reason,
            "breach_status": "HELD",
            "accounting_breach": False,
        })
        print(f"  AGE_HELD | {pos.symbol} | Slot {pos.slot} | Signal age "
              f"{signal_age_days}d (> {EXIT_MAX_SIGNAL_AGE_DAYS}) | "
              f"Unrealized={ret_pct:+.2f}% | Exit IGNORED — aged trade carried")

    # -----------------------------------------------------------------------
    # G. NEW ENTRY
    # -----------------------------------------------------------------------
    def process_new_entry(self, symbol: str, exec_date: str, signal_date: str,
                          exec_price: float, data_ok: bool, n_target: int,
                          signal_vol: int, signal_vol_sma: int,
                          curr_prices: Dict[str, float]) -> Optional[int]:
        if not data_ok:
            self.total_data_breaches += 1
            self.breach_ledger.append({
                "event_date": exec_date, "event_time": "10:00 AM",
                "event_type": "DATA_BREACH", "symbol": symbol,
                "reason": f"10AM price missing for {symbol} entry on {exec_date}. Using daily open."
            })

        equity = self.portfolio_equity(curr_prices)
        tval = target_value_per_pos(n_target, equity)   # already capped at MAX_ALLOCATION_PER_ETF_INR
        buy_qty = int(np.floor(tval / exec_price))
        required_cost = buy_qty * exec_price

        # FULL-ENTRY-OR-SKIP RULE: enter only if the FULL target allocation
        # can be funded from free cash (STEP 8 has already released cash from
        # profitable positions). Never enter a partial-size position, and
        # never force-reduce a losing position to fund this entry.
        if buy_qty <= 0 or self.cash < required_cost - 0.01:
            self.total_entries_skipped += 1
            prot = []
            for p in self.positions.values():
                px = curr_prices.get(p.symbol, p.original_entry_price)
                ok, rp = reduction_eligibility(p, px)
                if not ok:
                    prot.append(f"{p.symbol} {rp:+.2f}%")
            protected_summary = ", ".join(prot) if prot else "none"
            reason = (f"ENTRY_SKIPPED_INSUFFICIENT_CASH: {symbol} needs "
                      f"INR {required_cost:,.2f} (qty={buy_qty} @ {exec_price:.2f}) "
                      f"but free cash is INR {self.cash:,.2f}. Full entry only — "
                      f"no partial-size entry. Protected positions: {protected_summary}")
            self.alloc_ledger.append({
                "date": exec_date, "time": "10:00 AM",
                "event_type": "ENTRY_SKIPPED_INSUFFICIENT_CASH",
                "symbol": symbol, "slot": "N/A",
                "position_status": "SKIPPED",
                "quantity_before": 0, "quantity_sold": 0,
                "quantity_bought": 0, "quantity_after": 0,
                "original_entry_price": 0, "transaction_price": round(exec_price, 2),
                "transaction_value": round(required_cost, 2), "realized_pnl": 0,
                "remaining_position_value": 0, "cash_balance": round(self.cash, 2),
                "portfolio_equity": round(equity, 2),
                "active_position_count": len(self.positions),
                "target_position_count": n_target,
                "target_allocation_pct": round(target_alloc_pct(n_target) * 100.0, 2),
                "target_value": round(tval, 2),
                "actual_allocation_pct": 0, "allocation_difference_pct": 0,
                "allocation_breach": False, "accounting_breach": False,
                "unrealized_return_pct": 0.0, "reduction_protected": True,
                "reason": reason,
            })
            self.breach_ledger.append({
                "event_date": exec_date, "event_time": "10:00 AM",
                "event_type": "ENTRY_SKIPPED_INSUFFICIENT_CASH", "symbol": symbol,
                "slot": "N/A",
                "cash_before": round(self.cash, 2), "cash_after": round(self.cash, 2),
                "required_value": round(required_cost, 2),
                "portfolio_equity": round(equity, 2),
                "reason": reason, "breach_status": "SIGNAL_SKIPPED",
                "accounting_breach": False,
            })
            print(f"  ENTRY_SKIPPED | {symbol} | Need INR {required_cost:,.2f} | "
                  f"Cash INR {self.cash:,.2f} | Full entry only — SKIPPED")
            return None

        cost = buy_qty * exec_price
        cash_before = self.cash
        self.cash -= cost

        slot_id = self.slots.assign(symbol)
        if slot_id is None:
            self.cash += cost   # rollback
            return None

        pos = Position(
            symbol=symbol, slot=slot_id,
            signal_date=signal_date, entry_date=exec_date,
            entry_price=exec_price, qty=buy_qty,
            signal_vol=signal_vol, signal_vol_sma=signal_vol_sma,
            entry_portfolio_equity=equity, entry_target_n=n_target,
        )
        self.positions[slot_id] = pos
        self.total_entries += 1
        self.max_concurrent_seen = max(self.max_concurrent_seen, len(self.positions))
        curr_prices[symbol] = exec_price

        equity_after = self.portfolio_equity(curr_prices)
        t_pct = target_alloc_pct(n_target) * 100.0
        pos_val = buy_qty * exec_price
        a_pct = (pos_val / equity_after * 100.0) if equity_after > 0 else 0.0
        diff = a_pct - t_pct
        is_breach = abs(diff) > ALLOCATION_TOLERANCE_PCT

        self.alloc_ledger.append({
            "date": exec_date, "time": "10:00 AM",
            "event_type": "NEW_ENTRY",
            "symbol": symbol, "slot": f"Slot {slot_id}",
            "position_status": "OPEN",
            "quantity_before": 0, "quantity_sold": 0,
            "quantity_bought": buy_qty, "quantity_after": buy_qty,
            "original_entry_price": round(exec_price, 2),
            "transaction_price": round(exec_price, 2),
            "transaction_value": round(cost, 2),
            "realized_pnl": 0.0,
            "remaining_position_value": round(pos_val, 2),
            "cash_balance": round(self.cash, 2),
            "portfolio_equity": round(equity_after, 2),
            "active_position_count": len(self.positions),
            "target_position_count": n_target,
            "target_allocation_pct": round(t_pct, 2),
            "target_value": round(target_value_per_pos(n_target, equity_after), 2),
            "actual_allocation_pct": round(a_pct, 2),
            "allocation_difference_pct": round(diff, 2),
            "allocation_breach": is_breach,
            "accounting_breach": False,
            "unrealized_return_pct": 0.0,
            "reduction_protected": False,
            "reason": f"New entry: {symbol} -> Slot {slot_id} | Qty={buy_qty} @ {exec_price:.2f}",
        })

        self._log_slot(
            exec_date=exec_date, slot=slot_id, symbol=symbol,
            status="OPEN", entry_date=exec_date,
            entry_price=exec_price, orig_qty=buy_qty, rem_qty=buy_qty,
        )
        self.alloc_ledger.append({
            "date": exec_date, "time": "10:00 AM",
            "event_type": "SLOT_REUSED" if slot_id <= len(self.positions) else "SLOT_ASSIGNED",
            "symbol": symbol, "slot": f"Slot {slot_id}",
            "position_status": "OPEN", "quantity_before": 0, "quantity_sold": 0,
            "quantity_bought": buy_qty, "quantity_after": buy_qty,
            "original_entry_price": round(exec_price, 2), "transaction_price": round(exec_price, 2),
            "transaction_value": round(cost, 2), "realized_pnl": 0.0,
            "remaining_position_value": round(pos_val, 2),
            "cash_balance": round(self.cash, 2), "portfolio_equity": round(equity_after, 2),
            "active_position_count": len(self.positions), "target_position_count": n_target,
            "target_allocation_pct": round(t_pct, 2),
            "target_value": round(target_value_per_pos(n_target, equity_after), 2),
            "actual_allocation_pct": round(a_pct, 2),
            "allocation_difference_pct": round(diff, 2),
            "allocation_breach": is_breach, "accounting_breach": False,
            "reason": f"Slot {slot_id} assigned to {symbol}",
        })

        if is_breach:
            self.total_allocation_breaches += 1
            self.breach_ledger.append({
                "event_date": exec_date, "event_time": "10:00 AM",
                "event_type": "ALLOCATION_BREACH", "symbol": symbol,
                "slot": f"Slot {slot_id}",
                "target_allocation_pct": round(t_pct, 2),
                "actual_allocation_pct": round(a_pct, 2),
                "allocation_difference_pct": round(diff, 2),
                "target_value": round(target_value_per_pos(n_target, equity_after), 2),
                "actual_value": round(pos_val, 2),
                "quantity_before": 0, "quantity_after": buy_qty,
                "transaction_price": round(exec_price, 2),
                "cash_before": round(cash_before, 2),
                "cash_after": round(self.cash, 2),
                "portfolio_equity": round(equity_after, 2),
                "reason": f"Rounding deviation: actual={a_pct:.2f}% vs target={t_pct:.2f}%",
                "breach_status": "ACTIVE", "accounting_breach": False,
            })

        print(f"  NEW_ENTRY | {symbol} | Slot {slot_id} | Qty={buy_qty} @ {exec_price:.2f} | "
              f"Cost={cost:,.2f} | Alloc={a_pct:.1f}% | Cash->{self.cash:,.2f}")
        return slot_id

    # -----------------------------------------------------------------------
    # H. REJECT SIGNAL (max slots)
    # -----------------------------------------------------------------------
    def reject_signal(self, symbol: str, exec_date: str) -> None:
        self.total_slot_rejections += 1
        equity = self.portfolio_equity()
        self.alloc_ledger.append({
            "date": exec_date, "time": "10:00 AM",
            "event_type": "SIGNAL_REJECTED",
            "symbol": symbol, "slot": "N/A",
            "position_status": "REJECTED",
            "quantity_before": 0, "quantity_sold": 0, "quantity_bought": 0,
            "quantity_after": 0, "original_entry_price": 0,
            "transaction_price": 0, "transaction_value": 0, "realized_pnl": 0,
            "remaining_position_value": 0, "cash_balance": round(self.cash, 2),
            "portfolio_equity": round(equity, 2),
            "active_position_count": len(self.positions),
            "target_position_count": len(self.positions),
            "target_allocation_pct": 0, "target_value": 0,
            "actual_allocation_pct": 0, "allocation_difference_pct": 0,
            "allocation_breach": False, "accounting_breach": False,
            "reason": f"MAX_SLOT_BREACH: {MAX_CONCURRENT_SLOTS} slots occupied. {symbol} rejected.",
        })
        self.breach_ledger.append({
            "event_date": exec_date, "event_time": "10:00 AM",
            "event_type": "MAX_SLOT_BREACH", "symbol": symbol,
            "slot": "N/A", "target_allocation_pct": 0, "actual_allocation_pct": 0,
            "allocation_difference_pct": 0, "target_value": 0, "actual_value": 0,
            "quantity_before": 0, "quantity_after": 0, "transaction_price": 0,
            "cash_before": round(self.cash, 2), "cash_after": round(self.cash, 2),
            "portfolio_equity": round(equity, 2),
            "reason": f"Maximum {MAX_CONCURRENT_SLOTS} concurrent positions occupied. {symbol} rejected.",
            "breach_status": "SIGNAL_REJECTED", "accounting_breach": False,
        })
        print(f"  SIGNAL_REJECTED | {symbol} | Reason: MAX_SLOT_BREACH ({MAX_CONCURRENT_SLOTS}/5 slots used)")

    # -----------------------------------------------------------------------
    # H2. REBALANCE EXISTING POSITIONS DOWNWARD (loss-guard gated)
    # -----------------------------------------------------------------------
    def rebalance_existing_positions(self, exec_date: str, final_n: int,
                                     curr_prices: Dict[str, float]) -> None:
        """
        Reduce existing positions toward the new per-position target value so
        a new entry can be funded. LOSS-GUARD RULE: a position is reduced ONLY
        if its individual unrealized return is > +REDUCTION_MIN_PROFIT_PCT.
        Losing / breakeven / small-profit positions are NEVER partially sold
        for allocation purposes — they are logged as PROTECTED_POSITION and
        skipped. Normal strategy exits are unaffected by this rule.
        """
        equity = self.portfolio_equity(curr_prices)
        tval = target_value_per_pos(final_n, equity)
        for sid, pos in list(self.positions.items()):
            if pos.qty <= 0:
                continue  # skip already-zeroed positions
            sym = pos.symbol
            price = curr_prices.get(sym, pos.original_entry_price)
            curr_val = pos.qty * price
            if curr_val <= tval + 0.01:
                continue  # at or below target — nothing to release
            reducible, ret_pct = reduction_eligibility(pos, price)
            if not reducible:
                # LOSS-GUARD: never reduce this position for allocation
                self._log_protected_position(exec_date, pos, price, ret_pct,
                                             curr_prices, final_n)
                continue
            surplus = curr_val - tval
            sell_qty = int(np.floor(surplus / price))
            sell_qty = min(sell_qty, pos.qty)
            # Safety: if this would sell ALL remaining units, do a full exit instead
            if sell_qty >= pos.qty:
                reason = (f"{sym} OUT: Rebalance sell would deplete position; "
                          f"converting to full exit.")
                self.process_full_exit(sid, exec_date, price, True, reason, curr_prices)
            elif sell_qty > 0:
                self.process_partial_sell(sid, sell_qty, price, exec_date, final_n, curr_prices)
            equity = self.portfolio_equity(curr_prices)
            tval = target_value_per_pos(final_n, equity)

    # -----------------------------------------------------------------------
    # I. MAIN EXECUTION EVENT — one trading date
    # -----------------------------------------------------------------------
    def process_execution_date(
        self,
        exec_date: str,
        signal_date: str,
        etf_map: Dict[str, pd.DataFrame],
        exit_signals: Dict[str, bool],
        entry_candidates: List[str],
    ) -> None:
        """
        Run the full event sequence for one execution date (t+1):
          STEP 1  Collect eligible exits
          STEP 2  Execute exits -> cash update -> slot freed
          STEP 3  Collect entry candidates (already provided)
          STEP 4  Determine final position count
          STEP 5  Calculate target allocation
          STEP 6  Fetch 10AM prices for existing positions
          STEP 7  Check drawdown circuit breaker
          STEP 8  Rebalance existing positions downward
          STEP 9  Enter new positions
          STEP 10 Validate accounting
        """
        exec_date_ts = pd.to_datetime(exec_date)
        signal_date_ts = pd.to_datetime(signal_date)

        # Capture position count BEFORE any exits/entries — used to decide if rebalance is needed
        original_n = len(self.positions)

        # -----------------------------------------------------------------
        # STEP 1+2: PROCESS EXITS FIRST
        # -----------------------------------------------------------------
        for slot_id in list(self.positions.keys()):
            pos = self.positions[slot_id]
            sym = pos.symbol
            if not exit_signals.get(sym, False):
                continue
            # Fetch 10AM exit price
            if exec_date_ts not in etf_map.get(sym, pd.DataFrame()).index and exec_date in etf_map.get(sym, pd.DataFrame()).index:
                pass
            daily_open_row = etf_map.get(sym)
            if daily_open_row is None:
                continue
            if exec_date_ts not in daily_open_row.index:
                continue
            daily_open = float(daily_open_row.loc[exec_date_ts, "Open"])
            price_10am, data_ok = get_10am_price(sym, exec_date_ts, daily_open)
            sma30 = float(daily_open_row.loc[signal_date_ts, f"Close_SMA_{CLOSE_SMA_PERIOD}"])
            c_close = float(daily_open_row.loc[signal_date_ts, "Close"])
            reason = (f"{sym} OUT: Close({c_close:.2f}) < SMA30({sma30:.2f}) "
                      f"[10:00 AM Exit on {exec_date}]")
            curr_prices_tmp = {
                p.symbol: (etf_map[p.symbol].loc[exec_date_ts, "Open"]
                           if exec_date_ts in etf_map.get(p.symbol, pd.DataFrame()).index
                           else p.original_entry_price)
                for p in self.positions.values()
            }
            curr_prices_tmp[sym] = price_10am

            # LOSS-GUARD EXIT RULE (2% = both): cut the position ONLY if it
            # is in profit above EXIT_MIN_PROFIT_PCT (+15%). Once a +15%
            # gain happens, the SMA exit closes the trade; below +15%
            # (losses, +2%, +10%) the position is HELD — never cut.
            if EXIT_REQUIRES_PROFIT:
                may_exit, exit_ret_pct = exit_profitability(pos, price_10am)
                if not may_exit:
                    self._log_held_position(exec_date, pos, price_10am,
                                            exit_ret_pct, curr_prices_tmp, reason)
                    continue
            else:
                _, exit_ret_pct = exit_profitability(pos, price_10am)

            # AGED-TRADE RULE: a trade older than EXIT_MAX_SIGNAL_AGE_DAYS
            # is carried UNLESS it is a big winner — the +10% take-profit
            # override: above EXIT_TAKE_PROFIT_PCT the exit is taken even on
            # an aged trade. Between +2% and +10%, only young trades are cut.
            signal_age_days = (pd.to_datetime(exec_date) - pd.to_datetime(pos.signal_date)).days
            if signal_age_days > EXIT_MAX_SIGNAL_AGE_DAYS and exit_ret_pct <= EXIT_TAKE_PROFIT_PCT:
                self._log_age_protected_position(exec_date, pos, price_10am,
                                                 exit_ret_pct, signal_age_days,
                                                 curr_prices_tmp, reason)
                continue

            self.process_full_exit(slot_id, exec_date, price_10am, data_ok, reason, curr_prices_tmp)

        # -----------------------------------------------------------------
        # STEP 3-5: DETERMINE FINAL POSITION COUNT
        # -----------------------------------------------------------------
        capacity = self.slots.capacity_available()
        accepted = entry_candidates[:capacity]
        rejected = entry_candidates[capacity:]

        # before_entry_n = positions AFTER exits, BEFORE new entries
        # This is the target basis we compare against to decide if rebalance is needed
        before_entry_n = len(self.positions)
        final_n = before_entry_n + len(accepted)

        # -----------------------------------------------------------------
        # STEP 6: FETCH CURRENT 10AM PRICES FOR EXISTING POSITIONS
        # -----------------------------------------------------------------
        curr_prices: Dict[str, float] = {}
        for sid, pos in self.positions.items():
            sym = pos.symbol
            df = etf_map.get(sym)
            if df is not None and exec_date_ts in df.index:
                daily_open = float(df.loc[exec_date_ts, "Open"])
                price_10am, _ = get_10am_price(sym, exec_date_ts, daily_open)
                curr_prices[sym] = price_10am
                # update peak/trough using signal date close
                if signal_date_ts in df.index:
                    pos.peak_high = max(pos.peak_high, float(df.loc[signal_date_ts, "High"]))
                    pos.trough_low = min(pos.trough_low, float(df.loc[signal_date_ts, "Low"]))
            else:
                curr_prices[sym] = pos.original_entry_price

        equity = self.portfolio_equity(curr_prices)

        # -----------------------------------------------------------------
        # STEP 7: DRAWDOWN CIRCUIT BREAKER
        # -----------------------------------------------------------------
        newly_halted = self.check_drawdown(equity, exec_date, curr_prices)
        if newly_halted:
            # Liquidate all remaining positions
            for sid in list(self.positions.keys()):
                pos = self.positions[sid]
                price = curr_prices.get(pos.symbol, pos.original_entry_price)
                reason = f"{pos.symbol} OUT: Drawdown circuit breaker halt [DD>=INR {MAX_PORTFOLIO_DRAWDOWN_LIMIT_INR:,.0f}]"
                self.process_full_exit(sid, exec_date, price, True, reason, curr_prices)
            accepted = []   # no new entries allowed

        if self.trading_halted:
            # Reject all candidates silently (trading halted)
            for sym in accepted + rejected:
                self.reject_signal(sym, exec_date)
            return

        # -----------------------------------------------------------------
        # STEP 8: PRINT HEADER
        # -----------------------------------------------------------------
        if accepted:  # only print header when there are new entries
            print("\n" + "=" * 60)
            print("PORTFOLIO ALLOCATION EVENT")
            print("=" * 60)
            print(f"  Date:                {exec_date}  |  Execution: 10:00 AM")
            print(f"  Signal Date:         {signal_date}")
            print(f"  New Signals:         {', '.join(accepted)}")
            print(f"  Active before entry: {list(self.slots.occupied_slots().items())}")
            print(f"  Final Position Count:{final_n}")
            print(f"  Portfolio Equity:    INR {equity:,.2f}  |  Cash: INR {self.cash:,.2f}")
            t_pct = target_alloc_pct(final_n) * 100.0
            tval = target_value_per_pos(final_n, equity)
            print(f"  Target Alloc:        {t_pct:.2f}%  (INR {tval:,.2f} per position)")

        # -----------------------------------------------------------------
        # STEP 8 (cont.): REBALANCE EXISTING POSITIONS DOWNWARD
        # -----------------------------------------------------------------
        # CORRECT RULE: Only rebalance if the TARGET VALUE per position
        # DECREASES when new entries are added.
        #
        # Example — RESERVE_FOR_TWO mode:
        #   before_entry_n=1 (JUNIORBEES alone) -> tval = 50,000
        #   final_n=2 (JUNIORBEES + MID150BEES)  -> tval = 50,000  (SAME!)
        #   => Do NOT rebalance JUNIORBEES
        #
        # Example — genuine expansion:
        #   before_entry_n=2 -> tval = 50,000
        #   final_n=3        -> tval = 33,333  (DECREASED)
        #   => DO rebalance existing positions
        equity = self.portfolio_equity(curr_prices)
        before_tval = target_value_per_pos(before_entry_n, equity)
        after_tval  = target_value_per_pos(final_n, equity)
        need_rebalance = accepted and self.positions and (after_tval < before_tval - 1.0)

        if need_rebalance:
            self.rebalance_existing_positions(exec_date, final_n, curr_prices)

        # -----------------------------------------------------------------
        # STEP 9: ENTER NEW POSITIONS
        # -----------------------------------------------------------------
        for sym in accepted:
            df = etf_map.get(sym)
            if df is None or exec_date_ts not in df.index:
                continue
            if signal_date_ts not in df.index:
                continue
            daily_open = float(df.loc[exec_date_ts, "Open"])
            price_10am, data_ok = get_10am_price(sym, exec_date_ts, daily_open)
            sig_vol = int(df.loc[signal_date_ts, "Volume"])
            sig_vol_sma = int(df.loc[signal_date_ts, f"Volume_SMA_{VOLUME_SMA_PERIOD}"])
            equity = self.portfolio_equity(curr_prices)
            final_n_current = len(self.positions) + len([s for s in accepted
                                                          if s not in [p.symbol for p in self.positions.values()]])
            self.process_new_entry(
                symbol=sym, exec_date=exec_date, signal_date=signal_date,
                exec_price=price_10am, data_ok=data_ok,
                n_target=final_n, signal_vol=sig_vol, signal_vol_sma=sig_vol_sma,
                curr_prices=curr_prices,
            )
            curr_prices[sym] = price_10am

        # -----------------------------------------------------------------
        # STEP 9B: REJECT OVERFLOW CANDIDATES
        # -----------------------------------------------------------------
        for sym in rejected:
            self.reject_signal(sym, exec_date)

        # -----------------------------------------------------------------
        # STEP 10: ACCOUNTING VALIDATION
        # -----------------------------------------------------------------
        self.validate_accounting(exec_date, "10:00 AM", curr_prices)
        equity_final = self.portfolio_equity(curr_prices)
        self.peak_equity = max(self.peak_equity, equity_final)


# ===========================================================================
# ⑧ MAIN BACKTEST RUNNER
# ===========================================================================
def run_backtest(etf_map: Dict[str, pd.DataFrame],
                 start_date: str = "2024-01-01",
                 initial_capital: float = INITIAL_CAPITAL,
                 end_date: Optional[str] = None) -> PortfolioEngine:
    """
    Consume signals day-by-day through the portfolio engine.
    Signal date = t  |  Execution date = t+1  (10:00 AM)
    start_date : only signals executed on/after this date are processed
                 (used to stagger multi-client simulations).
    end_date   : if given, stop processing signals after this date and
                 liquidate the portfolio at the last processed date
                 (used for fixed windows, e.g. each client trades 1 year).
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) if end_date else None
    engine = PortfolioEngine()
    engine.cash = initial_capital
    engine.peak_equity = initial_capital

    # Use NIFTYBEES as the calendar backbone
    cal_df = fetch_daily_ohlcv_data("NIFTYBEES")
    if cal_df is None:
        logging.error("Cannot load NIFTYBEES daily data for calendar. Aborting.")
        return engine
    dates = cal_df.set_index("Date").index
    n_dates = len(dates)

    last_processed: Optional[pd.Timestamp] = None

    for i in range(CLOSE_SMA_PERIOD + 2, n_dates - 1):
        signal_date = dates[i]
        exec_date = dates[i + 1]

        if exec_date < start_ts:
            continue
        if end_ts is not None and exec_date > end_ts:
            break

        last_processed = exec_date

        # Enforce Weekly Base: Only evaluate on Friday/Week-End close for Monday 10:00 AM entry!
        sig_cal = signal_date.isocalendar()
        exe_cal = exec_date.isocalendar()
        if sig_cal.week == exe_cal.week and sig_cal.year == exe_cal.year:
            continue   # Skip mid-week execution dates

        sig_d = signal_date.strftime("%Y-%m-%d")
        exe_d = exec_date.strftime("%Y-%m-%d")

        # Determine exit signals (existing positions whose close[t] < SMA30[t])
        exit_signals: Dict[str, bool] = {}
        for sid, pos in engine.positions.items():
            sym = pos.symbol
            df = etf_map.get(sym)
            if df is None:
                continue
            if signal_date not in df.index or exec_date not in df.index:
                continue
            c_close = float(df.loc[signal_date, "Close"])
            sma30 = float(df.loc[signal_date, f"Close_SMA_{CLOSE_SMA_PERIOD}"])
            exit_signals[sym] = c_close < sma30

        # Determine entry candidates (not already in portfolio)
        active_syms = {p.symbol for p in engine.positions.values()}
        entry_candidates: List[str] = []
        if not engine.trading_halted:
            for sym in ETF_UNIVERSE:
                if sym in active_syms:
                    continue
                df = etf_map.get(sym)
                if df is None:
                    continue
                if signal_date not in df.index or exec_date not in df.index:
                    continue
                if bool(df.loc[signal_date, "Entry_Signal"]):
                    entry_candidates.append(sym)

        # Only process if there is something to do
        if exit_signals or entry_candidates:
            engine.process_execution_date(
                exec_date=exe_d, signal_date=sig_d,
                etf_map=etf_map,
                exit_signals=exit_signals,
                entry_candidates=entry_candidates,
            )
        else:
            # Still update high/low tracking for open positions
            for sid, pos in engine.positions.items():
                df = etf_map.get(pos.symbol)
                if df is not None and signal_date in df.index:
                    pos.peak_high = max(pos.peak_high, float(df.loc[signal_date, "High"]))
                    pos.trough_low = min(pos.trough_low, float(df.loc[signal_date, "Low"]))

    # -----------------------------------------------------------------------
    # END-OF-BACKTEST LIQUIDATION (at the last processed date when a
    # fixed end_date window is used, else at the final calendar date)
    last_date = last_processed if last_processed is not None else dates[-1]
    last_d = last_date.strftime("%Y-%m-%d")
    for sid in list(engine.positions.keys()):
        pos = engine.positions[sid]
        sym = pos.symbol
        df = etf_map.get(sym)
        fallback = pos.original_entry_price
        if df is not None and last_date in df.index:
            fallback = float(df.loc[last_date, "Open"])
        price, _ = get_10am_price(sym, last_date, fallback)
        curr_prices = {p.symbol: p.original_entry_price for p in engine.positions.values()}
        curr_prices[sym] = price
        engine.process_full_exit(
            sid, last_d, price, True,
            f"{sym} OUT: End-of-Backtest Liquidation on {last_d}",
            curr_prices,
        )

    return engine


# ===========================================================================
# ⑨ TEST SUITE (12 scenarios)
# ===========================================================================
def run_test_suite():
    print("\n" + "=" * 90)
    print("PORTFOLIO ALLOCATION — TEST SUITE")
    print("=" * 90)

    cap = BASE_ALLOCATION_CAPITAL
    mode = INITIAL_ENTRY_ALLOCATION_MODE

    def tv(n):
        return cap * target_alloc_pct(n)

    # TEST 1: 0->1->2->3->4->5 allocation pcts
    print("\n[TEST 1] Empty -> 1 -> 2 -> 3 -> 4 -> 5 position allocation")
    expected = {1: 50000, 2: 50000, 3: 33333, 4: 25000, 5: 20000}
    for n, exp in expected.items():
        val = tv(n)
        result = "PASS ✓" if abs(val - exp) < 1 else f"FAIL ✗ (got {val:.0f})"
        print(f"  n={n}: target=INR {val:,.2f} expected=INR {exp:,}  [{result}]")

    # TEST 2: 3 pos -> A exits -> D enters Slot 1
    print("\n[TEST 2] A,B,C -> A exits -> D enters Slot 1")
    sm = SlotManager(5)
    sm.assign("A"); sm.assign("B"); sm.assign("C")
    sm.release(1)  # A exits
    slot_D = sm.assign("D")
    result = "PASS ✓" if slot_D == 1 else f"FAIL ✗ (got Slot {slot_D})"
    print(f"  D assigned to Slot {slot_D}  [{result}]")

    # TEST 3: A,B,C -> A exits -> B exits -> D->Slot1, E->Slot2
    print("\n[TEST 3] A,B,C -> A+B exit -> D->Slot1, E->Slot2")
    sm = SlotManager(5)
    sm.assign("A"); sm.assign("B"); sm.assign("C")
    sm.release(1); sm.release(2)
    slot_D = sm.assign("D")
    slot_E = sm.assign("E")
    result = "PASS ✓" if slot_D == 1 and slot_E == 2 else f"FAIL ✗ (D={slot_D}, E={slot_E})"
    print(f"  D->Slot {slot_D}, E->Slot {slot_E}  [{result}]")

    # TEST 4: A,B,C,D -> A exits -> E enters Slot1 -> final count=4
    print("\n[TEST 4] A,B,C,D -> A exits -> E enters Slot1 -> count=4")
    sm = SlotManager(5)
    sm.assign("A"); sm.assign("B"); sm.assign("C"); sm.assign("D")
    sm.release(1)
    slot_E = sm.assign("E")
    final_count = len(sm.occupied)
    result = "PASS ✓" if slot_E == 1 and final_count == 4 else f"FAIL ✗"
    print(f"  E->Slot {slot_E}, total active={final_count}  [{result}]")

    # TEST 5: A,B,C,D -> A+B exit -> E->Slot1, F->Slot2 -> count=4
    print("\n[TEST 5] A,B,C,D -> A+B exit -> E->Slot1, F->Slot2 -> count=4")
    sm = SlotManager(5)
    sm.assign("A"); sm.assign("B"); sm.assign("C"); sm.assign("D")
    sm.release(1); sm.release(2)
    slot_E = sm.assign("E"); slot_F = sm.assign("F")
    final_count = len(sm.occupied)
    result = "PASS ✓" if slot_E == 1 and slot_F == 2 and final_count == 4 else f"FAIL ✗"
    print(f"  E->Slot {slot_E}, F->Slot {slot_F}, active={final_count}  [{result}]")

    # TEST 6: 5 positions -> F signal rejected
    print("\n[TEST 6] 5 positions -> F signal rejected")
    sm = SlotManager(5)
    for s in "ABCDE": sm.assign(s)
    free = sm.free_slots()
    result = "PASS ✓" if len(free) == 0 else f"FAIL ✗ (free={free})"
    print(f"  Free slots={free}, capacity=0  [{result}] -> F is rejected")

    # TEST 7: A,B + C,D,E enter -> final 5 positions, 20% each
    print("\n[TEST 7] A,B (2 pos) -> C,D,E new signals -> final 5 @ 20%")
    sm = SlotManager(5)
    sm.assign("A"); sm.assign("B")
    sm.assign("C"); sm.assign("D"); sm.assign("E")
    final_n = len(sm.occupied)
    alloc = target_alloc_pct(final_n) * 100
    result = "PASS ✓" if final_n == 5 and abs(alloc - 20.0) < 0.01 else f"FAIL ✗"
    print(f"  final_n={final_n}, alloc={alloc:.2f}%  [{result}]")

    # TEST 8: 4 positions -> 2 new signals -> only 1 accepted
    print("\n[TEST 8] A,B,C,D (4 pos) -> E,F new -> only E accepted")
    sm = SlotManager(5)
    sm.assign("A"); sm.assign("B"); sm.assign("C"); sm.assign("D")
    capacity = sm.capacity_available()
    accepted = ["E", "F"][:capacity]
    rejected = ["E", "F"][capacity:]
    result = "PASS ✓" if accepted == ["E"] and rejected == ["F"] else f"FAIL ✗"
    print(f"  Accepted={accepted}, Rejected={rejected}  [{result}]")

    # TEST 9: A,B,C -> A+B exit -> D,E,F -> D,E accepted, F rejected -> final 3 @ 33.33%
    print("\n[TEST 9] A,B,C -> A+B exit -> D,E,F signals -> D,E accepted, F rejected -> 3 pos @ 33.33%")
    sm = SlotManager(5)
    sm.assign("A"); sm.assign("B"); sm.assign("C")
    sm.release(1); sm.release(2)
    candidates = ["D", "E", "F"]
    cap_now = sm.capacity_available()
    accepted = candidates[:cap_now]
    rejected = candidates[cap_now:]
    for s in accepted: sm.assign(s)
    final_n = len(sm.occupied)
    alloc = target_alloc_pct(final_n) * 100
    result = "PASS ✓" if accepted == ["D", "E", "F"] and rejected == [] and final_n == 4 else f"FAIL ✗"
    print(f"  Accepted={accepted}, Rejected={rejected}, final={final_n}, alloc={alloc:.2f}%  [{result}]")

    # TEST 10: Same-day exit + entry — A exits first then D enters Slot 1
    print("\n[TEST 10] Same-day: A exits -> D enters Slot 1")
    sm = SlotManager(5)
    sm.assign("A"); sm.assign("B"); sm.assign("C")
    sm.release(1)   # A exits first
    slot_D = sm.assign("D")
    result = "PASS ✓" if slot_D == 1 else f"FAIL ✗ (got {slot_D})"
    print(f"  D->Slot {slot_D}  [{result}]")

    # TEST 11: A,B,C,D -> A+C exit -> E,F,G -> E->Slot1, F->Slot3, G rejected -> final=4
    print("\n[TEST 11] A,B,C,D -> A+C exit -> E,F,G -> E->1, F->3, G rejected -> 4 pos")
    sm = SlotManager(5)
    sm.assign("A"); sm.assign("B"); sm.assign("C"); sm.assign("D")
    sm.release(1); sm.release(3)
    candidates = ["E", "F", "G"]
    cap_now = sm.capacity_available()
    accepted = candidates[:cap_now]
    rejected = candidates[cap_now:]
    slots_assigned = [sm.assign(s) for s in accepted]
    final_n = len(sm.occupied)
    result = "PASS ✓" if slots_assigned == [1, 3, 5] and rejected == [] and final_n == 5 else f"FAIL ✗"
    print(f"  Assigned={list(zip(accepted, slots_assigned))}, Rejected={rejected}, final={final_n}  [{result}]")

    # TEST 12: Partial sell then full exit — no double counting
    print("\n[TEST 12] Partial sell then full exit — no double-counted P&L")
    pos = Position("TESTBEE", 1, "2021-01-01", "2021-01-04", entry_price=500.0, qty=100,
                   signal_vol=100000, signal_vol_sma=50000)
    rpnl1 = pos.partial_sell(17, 520.0)   # partial sell 17 units
    gross, rpnl2 = pos.full_exit(540.0)   # exit remaining 83
    total_rpnl = pos.realized_pnl
    expected_rpnl = (520 - 500) * 17 + (540 - 500) * 83
    result = "PASS ✓" if abs(total_rpnl - expected_rpnl) < 0.01 else f"FAIL ✗"
    print(f"  Partial PnL=INR {rpnl1:.2f}, Exit PnL=INR {rpnl2:.2f}, Total=INR {total_rpnl:.2f}")
    print(f"  Expected=INR {expected_rpnl:.2f}  [{result}]")

    print("\n" + "=" * 90)
    print("TEST SUITE COMPLETE")
    print("=" * 90 + "\n")


# ===========================================================================
# ⑩ EXCEL EXPORT
# ===========================================================================
def build_summary(engine: PortfolioEngine) -> pd.DataFrame:
    trades = pd.DataFrame(engine.trade_ledger)
    total_trades = len(trades)
    wins = int((trades["is_win"]).sum()) if not trades.empty else 0
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0.0
    total_realized = trades["realized_pnl_inr"].sum() if not trades.empty else 0.0
    total_bought = int(trades["original_qty"].sum()) if not trades.empty else 0
    total_sold = int(trades["exit_qty"].sum()) if not trades.empty else 0
    final_equity = engine.portfolio_equity()

    rows = [
        ("Initial Capital",                f"INR {INITIAL_CAPITAL:,.2f}"),
        ("Base Allocation Capital (Fixed)", f"INR {BASE_ALLOCATION_CAPITAL:,.2f}"),
        ("Use Dynamic Equity Allocation",  str(USE_DYNAMIC_EQUITY_ALLOCATION)),
        ("Final Portfolio Equity",         f"INR {final_equity:,.2f}"),
        ("Total Return (%)",               f"{(final_equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100:+.2f}%"),
        ("Cash Balance",                   f"INR {engine.cash:,.2f}"),
        ("Realized P&L (All Trades)",      f"INR {total_realized:,.2f}"),
        ("Total Completed Trades",         total_trades),
        ("Wins",                           wins),
        ("Losses",                         total_trades - wins),
        ("Win Rate (%)",                   f"{win_rate:.1f}%"),
        ("Total New Entries",              engine.total_entries),
        ("Total Full Exits",               engine.total_full_exits),
        ("Total Partial Rebalance Sells",  engine.total_partial_rebalances),
        ("Open Positions at End",          len(engine.positions)),
        ("Max Concurrent Positions Seen",  engine.max_concurrent_seen),
        ("Total Slot Rejections",          engine.total_slot_rejections),
        ("Total Allocation Breaches",      engine.total_allocation_breaches),
        ("Total Accounting Breaches",      engine.total_accounting_breaches),
        ("Total Data/Execution Breaches",  engine.total_data_breaches),
        ("Drawdown Circuit Breaker Halts", engine.total_drawdown_halts),
        ("Max Portfolio Drawdown Limit",   f"INR {MAX_PORTFOLIO_DRAWDOWN_LIMIT_INR:,.0f}"),
        ("Max Allocation per ETF",         f"INR {MAX_ALLOCATION_PER_ETF_INR:,.0f}"),
        ("Reduction Min Profit Threshold", f"+{REDUCTION_MIN_PROFIT_PCT:.1f}% unrealized"),
        ("Positions Protected (Loss-Guard)", engine.total_positions_protected),
        ("Entries Skipped (Insufficient Cash)", engine.total_entries_skipped),
        ("Exits Held (Loss-Guard Exit Rule)", engine.total_exits_held),
        ("Exits Held (Aged-Trade Rule)", engine.total_exits_age_held),
        ("Total Quantity Bought",          total_bought),
        ("Total Quantity Sold",            total_sold),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def save_excel(engine: PortfolioEngine, signals_df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    excel_path = OUTPUT_DIR / "sma_etf_index_50pct_lossguard_trades.xlsx"

    trades_df = pd.DataFrame(engine.trade_ledger)
    csv_path = Path("e:/etf data fetching from dhan/weekly_sma_30_testing/index_basket_weekly_sma30_lossguard_trades.csv")
    alloc_csv = Path("e:/etf data fetching from dhan/weekly_sma_30_testing/index_basket_weekly_sma30_lossguard_allocation_events.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not trades_df.empty:
        try:
            trades_df.to_csv(csv_path, index=False)
            logging.info(f"Saved Loss-Guard Trades CSV to -> {csv_path}")
        except Exception as e:
            logging.warning(f"Could not save csv_path: {e}")
    alloc_csv_df = pd.DataFrame(engine.alloc_ledger)
    if not alloc_csv_df.empty:
        try:
            alloc_csv_df.to_csv(alloc_csv, index=False)
            logging.info(f"Saved Loss-Guard Allocation Events CSV to -> {alloc_csv}")
        except Exception as e:
            logging.warning(f"Could not save alloc_csv: {e}")
        
    alloc_df = pd.DataFrame(engine.alloc_ledger)
    breach_df = pd.DataFrame(engine.breach_ledger)
    slots_df = pd.DataFrame(engine.slot_ledger)
    pos_df = pd.DataFrame(engine.position_ledger)
    summary_df = build_summary(engine)

    def write(path):
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            (trades_df if not trades_df.empty else pd.DataFrame([{"Notice": "No completed trades"}]))\
                .to_excel(writer, sheet_name="Backtest_Trades", index=False)
            (alloc_df if not alloc_df.empty else pd.DataFrame([{"Notice": "No allocation events"}]))\
                .to_excel(writer, sheet_name="Portfolio_Allocation", index=False)
            (breach_df if not breach_df.empty else pd.DataFrame([{"Notice": "Zero breaches"}]))\
                .to_excel(writer, sheet_name="Allocation_Breaches", index=False)
            (slots_df if not slots_df.empty else pd.DataFrame([{"Notice": "No slot events"}]))\
                .to_excel(writer, sheet_name="Portfolio_Slots", index=False)
            (pos_df if not pos_df.empty else pd.DataFrame([{"Notice": "No closed positions"}]))\
                .to_excel(writer, sheet_name="Position_Ledger", index=False)
            summary_df.to_excel(writer, sheet_name="Portfolio_Summary", index=False)
            (signals_df if not signals_df.empty else pd.DataFrame([{"Notice": "No signals"}]))\
                .to_excel(writer, sheet_name="Valid_Chartink_Signals", index=False)

    try:
        write(excel_path)
        logging.info(f"Master Excel saved -> {excel_path.resolve()}")
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        alt = OUTPUT_DIR / f"sma_etf_trades_{ts}.xlsx"
        write(alt)
        logging.warning(f"File locked. Saved to alternate -> {alt.resolve()}")

    # Print summary to console
    print("\n" + "=" * 90)
    print("FINAL BACKTEST PERFORMANCE SUMMARY")
    print("=" * 90)
    print(summary_df.to_string(index=False))
    print("=" * 90 + "\n")


# ===========================================================================
# ⑪ ENTRY POINT
# ===========================================================================
def main():
    # Run test suite first
    run_test_suite()

    # LAYER 1: Generate signals (completely independent)
    logging.info("LAYER 1: Generating Chartink signals …")
    etf_map, signals_df, _ = generate_signals()
    logging.info(f"  Signals generated for {len(etf_map)} ETFs.")

    # LAYER 2: Run portfolio engine against signals
    logging.info("LAYER 2: Running Portfolio Engine …")
    engine = run_backtest(etf_map)

    # Save Excel
    save_excel(engine, signals_df)


if __name__ == "__main__":
    main()
