#!/usr/bin/env python3
"""
spread_execution_engine.py
--------------------------
CREDIT SPREAD PREMIUM DECAY ENTRY EXECUTION ENGINE

Specification:
1. Existing Signal and Strike Selection:
   - Preserved from ALGOTEST_DELTA_SIGNAL_RESULTS.xlsx (or pipeline).
   - Bullish: Sell PE (~0.35 delta), Buy PE (~0.15 delta).
   - Bearish: Sell CE (~0.35 delta), Buy CE (~0.15 delta).
2. Initial Spread Price Recording:
   - Spread Premium = Sell Leg Premium - Buy Leg Premium.
   - At initial signal entry timestamp, record spread OPEN price.
   - Stored as fixed reference price (never reset during 60-min window).
3. Premium Decay Entry Condition:
   - Trigger Condition: Spread Close <= Initial Spread Open - 3.0.
   - Time restriction: Achieved within 60 minutes from reference timestamp.
   - If not achieved within 60 minutes or session end, signal expires.
4. Exact Trigger Candle and Next Candle Execution:
   - 1-minute OHLC completed candles for trigger confirmation.
   - When completed candle spread close <= trigger price: capture trigger timestamp and close price.
   - Execute trade at OPEN of immediately following 1-minute candle.
   - Never execute at trigger candle close; always use next candle OPEN.
5. Execution State Management:
   - SIGNAL_RECEIVED -> STRIKES_SELECTED -> REFERENCE_PRICE_RECORDED
     -> WAITING_FOR_PREMIUM_DECAY -> ENTRY_TRIGGERED -> WAITING_FOR_NEXT_CANDLE
     -> TRADE_EXECUTED / SIGNAL_EXPIRED / DATA_UNAVAILABLE.
6. Synchronized 1-minute OHLC:
   - Spread Open  = Sell Open - Buy Open
   - Spread High  = Sell High - Buy Low
   - Spread Low   = Sell Low - Buy High
   - Spread Close = Sell Close - Buy Close
7. Safe Missing Data Handling:
   - Mark missing files / contracts / entry bars as DATA_UNAVAILABLE without fabricating prices.
   - Forward-fill last traded prices for illiquid minutes during trade monitoring.
"""

from __future__ import annotations

import logging
import re
import sys
import time as _time
from dataclasses import dataclass
from datetime import date, time as dtime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Ensure local imports work
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from expiry_utils import get_expiry_date

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("SpreadExecEngine")

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
OPTION_DATA_ROOT = Path(r"E:\option data")
SIGNALS_XLSX = SCRIPT_DIR / "ALGOTEST_DELTA_SIGNAL_RESULTS.xlsx"
OUT_CSV = SCRIPT_DIR / "spread_execution_results.csv"
OUT_LOG = SCRIPT_DIR / "spread_execution_log.txt"
OUT_SUMMARY = SCRIPT_DIR / "spread_execution_summary.txt"

DECAY_POINTS = 3.0
TIMEOUT_MINUTES = 60
SESSION_END_BAR_START = dtime(15, 29)  # 15:29:00 - 15:29:59 is the last 1-min candle

MONTH_ABBR = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
              "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


# ---------------------------------------------------------------------------
# STATES
# ---------------------------------------------------------------------------
class State:
    SIGNAL_RECEIVED = "SIGNAL_RECEIVED"
    STRIKES_SELECTED = "STRIKES_SELECTED"
    REFERENCE_PRICE_RECORDED = "REFERENCE_PRICE_RECORDED"
    WAITING_FOR_PREMIUM_DECAY = "WAITING_FOR_PREMIUM_DECAY"
    ENTRY_TRIGGERED = "ENTRY_TRIGGERED"
    WAITING_FOR_NEXT_CANDLE = "WAITING_FOR_NEXT_CANDLE"
    TRADE_EXECUTED = "TRADE_EXECUTED"
    SIGNAL_EXPIRED = "SIGNAL_EXPIRED"
    DATA_UNAVAILABLE = "DATA_UNAVAILABLE"


# ---------------------------------------------------------------------------
# DATA CATALOG & CONTRACT RESOLUTION
# ---------------------------------------------------------------------------
class OptionDataCatalog:
    """Fast catalog that indexes daily CSV files across 2021-2026 in E:\\option data."""

    def __init__(self, root: Path = OPTION_DATA_ROOT):
        self.root = root
        self.date_file_map: Dict[str, Path] = {}
        self._build_index()

    def _build_index(self):
        log.info("Indexing option data CSVs from %s ...", self.root)
        t0 = _time.time()
        pattern = re.compile(r"(\d{2})(\d{2})(\d{4})\.csv$", re.IGNORECASE)
        # Search all subdirectories
        for p in self.root.glob("*/*/*.csv"):
            m = pattern.search(p.name)
            if m:
                d_str = f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
                # If both OPTIONS and BACKADJUSTED exist, prefer BACKADJUSTED
                if d_str not in self.date_file_map or "BACKADJUSTED" in p.name:
                    self.date_file_map[d_str] = p
        log.info("Catalog indexed %d trading days in %.2fs", len(self.date_file_map), _time.time() - t0)

    def get_day_file(self, date_str: str) -> Optional[Path]:
        return self.date_file_map.get(date_str)


def format_nifty_ticker(expiry: date, strike: float, option_type: str) -> str:
    """Format standard NIFTY contract ticker, e.g. NIFTY07JAN2113900PE."""
    dd = f"{expiry.day:02d}"
    mmm = MONTH_ABBR[expiry.month - 1]
    yy = f"{expiry.year % 100:02d}"
    k = int(round(float(strike)))
    ot = str(option_type).upper().strip()
    return f"NIFTY{dd}{mmm}{yy}{k}{ot}"


# ---------------------------------------------------------------------------
# CORE SIMULATION
# ---------------------------------------------------------------------------
@dataclass
class SimulationResult:
    state: str
    ref_time: Optional[pd.Timestamp] = None
    ref_spread_open: Optional[float] = None
    trigger_price: Optional[float] = None
    trigger_candle_time: Optional[pd.Timestamp] = None
    trigger_spread_close: Optional[float] = None
    exec_candle_time: Optional[pd.Timestamp] = None
    actual_exec_spread_open: Optional[float] = None
    minutes_to_trigger: Optional[float] = None
    note: str = ""


def simulate_single_signal(
    sell_df: Optional[pd.DataFrame],
    buy_df: Optional[pd.DataFrame],
    entry_ts: pd.Timestamp,
    decay_points: float = DECAY_POINTS,
    timeout_minutes: int = TIMEOUT_MINUTES,
) -> SimulationResult:
    """Run the premium decay execution state machine for one signal.

    Args:
        sell_df: 1-min OHLC DataFrame for SELL leg indexed by bar_start.
        buy_df: 1-min OHLC DataFrame for BUY leg indexed by bar_start.
        entry_ts: Signal confirmation timestamp (bar_start of signal candle).
        decay_points: Decay in points required to trigger entry (default: 3.0).
        timeout_minutes: Maximum monitoring time in minutes (default: 60).
    """
    if sell_df is None or buy_df is None or sell_df.empty or buy_df.empty:
        return SimulationResult(
            state=State.DATA_UNAVAILABLE,
            ref_time=entry_ts,
            note="option leg contract data missing from day file"
        )

    ref_bar = entry_ts

    # Both legs must have data at the initial reference candle
    if ref_bar not in sell_df.index or ref_bar not in buy_df.index:
        return SimulationResult(
            state=State.DATA_UNAVAILABLE,
            ref_time=ref_bar,
            note="reference bar missing for a leg at entry minute"
        )

    # 1. REFERENCE PRICE RECORDED (at entry candle OPEN)
    # Spread Open = Sell Open - Buy Open
    ref_open = float(sell_df.loc[ref_bar, "Open"] - buy_df.loc[ref_bar, "Open"])
    trigger_target = ref_open - decay_points

    res = SimulationResult(
        state=State.WAITING_FOR_PREMIUM_DECAY,
        ref_time=ref_bar,
        ref_spread_open=round(ref_open, 2),
        trigger_price=round(trigger_target, 2),
    )

    # 2. MONITOR COMPLETED CANDLES FOR 60 MINUTES (or until session end 15:29)
    session_end_bar = pd.Timestamp.combine(entry_ts.date(), SESSION_END_BAR_START)
    deadline_bar = entry_ts + timedelta(minutes=timeout_minutes)
    last_monitor_bar = min(deadline_bar, session_end_bar)

    # Date range of 1-minute completed bars starting from entry candle
    idx = pd.date_range(entry_ts, last_monitor_bar, freq="1min")

    # Mark-to-market forward fill for missing trade minutes
    s_close = sell_df["Close"].reindex(sell_df.index.union(idx)).ffill().reindex(idx)
    b_close = buy_df["Close"].reindex(buy_df.index.union(idx)).ffill().reindex(idx)

    # Spread Close = Sell Close - Buy Close
    spread_close = s_close - b_close

    # Look for completed candle where spread close <= trigger price
    triggered_bars = spread_close[spread_close <= trigger_target + 1e-9]

    if triggered_bars.empty:
        res.state = State.SIGNAL_EXPIRED
        if deadline_bar <= session_end_bar:
            res.note = f"no trigger within {timeout_minutes} minutes"
        else:
            res.note = "session ended (15:29) before trigger condition met"
        return res

    # 3. ENTRY TRIGGERED at completed candle close
    trig_candle = triggered_bars.index[0]
    res.state = State.ENTRY_TRIGGERED
    res.trigger_candle_time = trig_candle
    res.trigger_spread_close = round(float(triggered_bars.iloc[0]), 2)
    res.minutes_to_trigger = round((trig_candle - entry_ts).total_seconds() / 60.0, 1)

    # 4. EXECUTE AT NEXT CANDLE OPEN (never execute on trigger candle)
    res.state = State.WAITING_FOR_NEXT_CANDLE
    exec_candle = trig_candle + timedelta(minutes=1)

    if exec_candle > session_end_bar:
        res.state = State.SIGNAL_EXPIRED
        res.note = "triggered on last candle of session (15:29) - no next candle available"
        return res

    # Retrieve execution candle OPEN prices
    s_open = sell_df["Open"].get(exec_candle, np.nan)
    b_open = buy_df["Open"].get(exec_candle, np.nan)
    notes = []

    # If an option didn't trade exactly on execution minute, use mark-to-market last traded price
    if pd.isna(s_open):
        s_open = sell_df["Close"].reindex(sell_df.index.union([exec_candle])).ffill().loc[exec_candle]
        notes.append("exec sell leg from last traded price")
    if pd.isna(b_open):
        b_open = buy_df["Close"].reindex(buy_df.index.union([exec_candle])).ffill().loc[exec_candle]
        notes.append("exec buy leg from last traded price")

    if pd.isna(s_open) or pd.isna(b_open):
        res.state = State.DATA_UNAVAILABLE
        res.note = "no price available at execution bar"
        return res

    res.exec_candle_time = exec_candle
    res.actual_exec_spread_open = round(float(s_open - b_open), 2)
    res.state = State.TRADE_EXECUTED
    res.note = "; ".join(notes) if notes else "clean execution"

    return res


# ---------------------------------------------------------------------------
# BATCH EXECUTION ENGINE (CHRONOLOGICAL & DAY-OPTIMIZED)
# ---------------------------------------------------------------------------
def run_spread_engine(
    signals_xlsx: Path = SIGNALS_XLSX,
    out_csv: Path = OUT_CSV,
    out_log: Path = OUT_LOG,
    out_summary: Path = OUT_SUMMARY,
    limit: Optional[int] = None,
    decay_points: float = DECAY_POINTS,
    timeout_minutes: int = TIMEOUT_MINUTES,
) -> pd.DataFrame:
    """Run full simulation on ALGOTEST_DELTA_SIGNAL_RESULTS.xlsx."""
    t_start = _time.time()
    log.info("Loading signals from %s ...", signals_xlsx)
    signals_df = pd.read_excel(signals_xlsx)
    total_raw_signals = len(signals_df)
    log.info("Total raw signals in input file: %d", total_raw_signals)

    # Initialize option catalog
    catalog = OptionDataCatalog(OPTION_DATA_ROOT)

    # Parse confirmation time
    signals_df["entry_dt"] = pd.to_datetime(signals_df["Confirmation_Time"])
    signals_df = signals_df.sort_values("entry_dt").reset_index(drop=True)

    if limit:
        signals_df = signals_df.head(limit)
        log.info("Applying limit: running first %d signals", limit)

    results_rows: List[dict] = []
    log_messages: List[str] = []

    # Group signals by calendar date to load each day's CSV exactly once
    signals_df["date_str"] = signals_df["entry_dt"].dt.strftime("%Y-%m-%d")
    grouped_days = list(signals_df.groupby("date_str", sort=False))
    total_days = len(grouped_days)

    log.info("Processing %d signals across %d trading days ...", len(signals_df), total_days)

    sig_counter = 0

    for day_idx, (d_str, day_signals) in enumerate(grouped_days, 1):
        day_date = day_signals["entry_dt"].iloc[0].date()
        csv_file = catalog.get_day_file(d_str)

        # Prepare contract tickers needed for this day
        day_reqs = []
        needed_tickers = set()

        for _, r in day_signals.iterrows():
            sig_id = r["Signal_ID"]
            entry_ts = r["entry_dt"]
            status = r.get("Processing_Status", "OK")
            opt_type = r.get("Option_Type")
            sell_strike = r.get("SELL_Strike")
            buy_strike = r.get("BUY_Strike")
            sell_delta = r.get("SELL_Delta")
            buy_delta = r.get("BUY_Delta")
            sig_dir = r.get("Signal_Direction")

            # Check if existing signal had an upstream error
            if status != "OK" or pd.isna(sell_strike) or pd.isna(buy_strike):
                err_msg = str(r.get("Error_Message", "Upstream signal error"))
                res_dict = {
                    "Signal_ID": sig_id,
                    "Original_Signal_Timestamp": entry_ts,
                    "Signal_Direction": sig_dir,
                    "Expiry": str(r.get("Expiry_Date")),
                    "Sell_Strike": sell_strike,
                    "Buy_Strike": buy_strike,
                    "Sell_Delta": sell_delta,
                    "Buy_Delta": buy_delta,
                    "Initial_Reference_Timestamp": None,
                    "Initial_Spread_Open": None,
                    "Required_Decay_Points": decay_points,
                    "Trigger_Spread_Price": None,
                    "Trigger_Candle_Timestamp": None,
                    "Trigger_Spread_Close": None,
                    "Next_Candle_Timestamp": None,
                    "Actual_Execution_Open_Price": None,
                    "Execution_Status": State.DATA_UNAVAILABLE if "DATA" in str(status).upper() else "ERROR",
                    "Time_Taken_To_Trigger_Minutes": None,
                    "Note": f"Upstream signal status: {status} ({err_msg})"
                }
                results_rows.append(res_dict)
                log_messages.append(f"{sig_id} | {entry_ts} | UPSTREAM {status}: {err_msg}")
                continue

            exp_date, _ = get_expiry_date(day_date)
            sell_tk = format_nifty_ticker(exp_date, float(sell_strike), str(opt_type))
            buy_tk = format_nifty_ticker(exp_date, float(buy_strike), str(opt_type))

            needed_tickers.add(sell_tk)
            needed_tickers.add(sell_tk + ".NFO")
            needed_tickers.add(buy_tk)
            needed_tickers.add(buy_tk + ".NFO")

            day_reqs.append({
                "row": r,
                "sig_id": sig_id,
                "entry_ts": entry_ts,
                "sig_dir": sig_dir,
                "exp_date": exp_date,
                "sell_strike": sell_strike,
                "buy_strike": buy_strike,
                "sell_delta": sell_delta,
                "buy_delta": buy_delta,
                "opt_type": opt_type,
                "sell_tk": sell_tk,
                "buy_tk": buy_tk,
            })

        if not day_reqs:
            continue

        if csv_file is None or not csv_file.exists():
            # Whole day CSV missing
            for req in day_reqs:
                results_rows.append({
                    "Signal_ID": req["sig_id"],
                    "Original_Signal_Timestamp": req["entry_ts"],
                    "Signal_Direction": req["sig_dir"],
                    "Expiry": req["exp_date"].isoformat(),
                    "Sell_Strike": req["sell_strike"],
                    "Buy_Strike": req["buy_strike"],
                    "Sell_Delta": req["sell_delta"],
                    "Buy_Delta": req["buy_delta"],
                    "Initial_Reference_Timestamp": None,
                    "Initial_Spread_Open": None,
                    "Required_Decay_Points": decay_points,
                    "Trigger_Spread_Price": None,
                    "Trigger_Candle_Timestamp": None,
                    "Trigger_Spread_Close": None,
                    "Next_Candle_Timestamp": None,
                    "Actual_Execution_Open_Price": None,
                    "Execution_Status": State.DATA_UNAVAILABLE,
                    "Time_Taken_To_Trigger_Minutes": None,
                    "Note": f"No option data CSV found for date {d_str}"
                })
                log_messages.append(f"{req['sig_id']} | {req['entry_ts']} | DATA_UNAVAILABLE: No file for {d_str}")
            continue

        # Load and filter day's CSV in a single pass
        try:
            day_raw = pd.read_csv(
                csv_file,
                usecols=["Ticker", "Date", "Time", "Open", "High", "Low", "Close"]
            )
        except Exception as e:
            for req in day_reqs:
                results_rows.append({
                    "Signal_ID": req["sig_id"],
                    "Original_Signal_Timestamp": req["entry_ts"],
                    "Signal_Direction": req["sig_dir"],
                    "Expiry": req["exp_date"].isoformat(),
                    "Sell_Strike": req["sell_strike"],
                    "Buy_Strike": req["buy_strike"],
                    "Sell_Delta": req["sell_delta"],
                    "Buy_Delta": req["buy_delta"],
                    "Initial_Reference_Timestamp": None,
                    "Initial_Spread_Open": None,
                    "Required_Decay_Points": decay_points,
                    "Trigger_Spread_Price": None,
                    "Trigger_Candle_Timestamp": None,
                    "Trigger_Spread_Close": None,
                    "Next_Candle_Timestamp": None,
                    "Actual_Execution_Open_Price": None,
                    "Execution_Status": State.DATA_UNAVAILABLE,
                    "Time_Taken_To_Trigger_Minutes": None,
                    "Note": f"Error reading CSV {csv_file.name}: {e}"
                })
                log_messages.append(f"{req['sig_id']} | {req['entry_ts']} | DATA_UNAVAILABLE: CSV read error ({e})")
            continue

        # Fast filter on needed tickers
        sub = day_raw[day_raw["Ticker"].isin(needed_tickers)].copy()
        if sub.empty:
            for req in day_reqs:
                results_rows.append({
                    "Signal_ID": req["sig_id"],
                    "Original_Signal_Timestamp": req["entry_ts"],
                    "Signal_Direction": req["sig_dir"],
                    "Expiry": req["exp_date"].isoformat(),
                    "Sell_Strike": req["sell_strike"],
                    "Buy_Strike": req["buy_strike"],
                    "Sell_Delta": req["sell_delta"],
                    "Buy_Delta": req["buy_delta"],
                    "Initial_Reference_Timestamp": None,
                    "Initial_Spread_Open": None,
                    "Required_Decay_Points": decay_points,
                    "Trigger_Spread_Price": None,
                    "Trigger_Candle_Timestamp": None,
                    "Trigger_Spread_Close": None,
                    "Next_Candle_Timestamp": None,
                    "Actual_Execution_Open_Price": None,
                    "Execution_Status": State.DATA_UNAVAILABLE,
                    "Time_Taken_To_Trigger_Minutes": None,
                    "Note": f"Neither leg found in CSV {csv_file.name}"
                })
                log_messages.append(f"{req['sig_id']} | {req['entry_ts']} | DATA_UNAVAILABLE: Legs not in {csv_file.name}")
            continue

        # Normalize ticker names and compute bar_start
        sub["Ticker"] = sub["Ticker"].str.replace(".NFO", "", regex=False)
        time_parts = sub["Time"].astype(str).str.strip().str.split(":", expand=True)
        hours = time_parts[0].astype(int)
        mins = time_parts[1].astype(int)
        sub["bar_start"] = pd.to_datetime(day_date) + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(mins, unit="m")

        # Group by normalized ticker
        by_ticker = {
            tk: grp.drop_duplicates(subset=["bar_start"]).set_index("bar_start").sort_index()
            for tk, grp in sub.groupby("Ticker")
        }

        # Process each signal on this day
        for req in day_reqs:
            sig_counter += 1
            sell_sub = by_ticker.get(req["sell_tk"])
            buy_sub = by_ticker.get(req["buy_tk"])

            sim_res = simulate_single_signal(
                sell_df=sell_sub,
                buy_df=buy_sub,
                entry_ts=req["entry_ts"],
                decay_points=decay_points,
                timeout_minutes=timeout_minutes,
            )

            results_rows.append({
                "Signal_ID": req["sig_id"],
                "Original_Signal_Timestamp": req["entry_ts"],
                "Signal_Direction": req["sig_dir"],
                "Expiry": req["exp_date"].isoformat(),
                "Sell_Strike": req["sell_strike"],
                "Buy_Strike": req["buy_strike"],
                "Sell_Delta": req["sell_delta"],
                "Buy_Delta": req["buy_delta"],
                "Initial_Reference_Timestamp": sim_res.ref_time,
                "Initial_Spread_Open": sim_res.ref_spread_open,
                "Required_Decay_Points": decay_points,
                "Trigger_Spread_Price": sim_res.trigger_price,
                "Trigger_Candle_Timestamp": sim_res.trigger_candle_time,
                "Trigger_Spread_Close": sim_res.trigger_spread_close,
                "Next_Candle_Timestamp": sim_res.exec_candle_time,
                "Actual_Execution_Open_Price": sim_res.actual_exec_spread_open,
                "Execution_Status": sim_res.state,
                "Time_Taken_To_Trigger_Minutes": sim_res.minutes_to_trigger,
                "Note": sim_res.note
            })

            log_messages.append(
                f"{req['sig_id']} | {req['entry_ts']} | {req['sig_dir']} {req['opt_type']} | "
                f"S{int(req['sell_strike'])}/B{int(req['buy_strike'])} | "
                f"ref={sim_res.ref_spread_open} trig={sim_res.trigger_price} -> "
                f"{sim_res.state} at {sim_res.exec_candle_time} "
                f"exec_open={sim_res.actual_exec_spread_open} (mins={sim_res.minutes_to_trigger}) "
                f"[{sim_res.note}]"
            )

        if day_idx % 50 == 0 or day_idx == total_days:
            elapsed = _time.time() - t_start
            log.info("Progress: %d/%d days (%d signals) done (%.1fs elapsed)",
                     day_idx, total_days, sig_counter, elapsed)

    # -----------------------------------------------------------------------
    # EXPORT RESULTS & LOGS
    # -----------------------------------------------------------------------
    res_df = pd.DataFrame(results_rows)
    # Ensure correct sorting by Signal_ID order
    res_df.to_csv(out_csv, index=False)
    log.info("Saved signal results to %s (%d rows)", out_csv, len(res_df))

    out_log.write_text("\n".join(log_messages), encoding="utf-8")
    log.info("Saved execution logs to %s (%d lines)", out_log, len(log_messages))

    # Generate Summary Report
    total_signals = len(res_df)
    n_exec = int((res_df["Execution_Status"] == State.TRADE_EXECUTED).sum())
    n_exp = int((res_df["Execution_Status"] == State.SIGNAL_EXPIRED).sum())
    n_na = int((res_df["Execution_Status"] == State.DATA_UNAVAILABLE).sum())
    n_err = int((res_df["Execution_Status"] == "ERROR").sum())

    exec_df = res_df[res_df["Execution_Status"] == State.TRADE_EXECUTED]
    avg_mins = float(exec_df["Time_Taken_To_Trigger_Minutes"].mean()) if not exec_df.empty else 0.0
    median_mins = float(exec_df["Time_Taken_To_Trigger_Minutes"].median()) if not exec_df.empty else 0.0
    
    # Premium decay captured at execution: ref_spread_open - actual_exec_spread_open
    if not exec_df.empty:
        captured_decay = exec_df["Initial_Spread_Open"] - exec_df["Actual_Execution_Open_Price"]
        avg_decay = float(captured_decay.mean())
    else:
        avg_decay = 0.0

    summary_text = f"""================================================================================
CREDIT SPREAD PREMIUM DECAY ENTRY ENGINE: SUMMARY REPORT
================================================================================
Generated at: {_time.strftime('%Y-%m-%d %H:%M:%S')}
Option Data Source: {OPTION_DATA_ROOT}
Input Signals File: {SIGNALS_XLSX.name}

1. OVERALL EXECUTION METRICS:
--------------------------------------------------------------------------------
Total Signals Processed : {total_signals:,}
Trade Executed          : {n_exec:,} ({n_exec / total_signals * 100:.2f}%)
Signal Expired          : {n_exp:,} ({n_exp / total_signals * 100:.2f}%)
Data Unavailable        : {n_na:,} ({n_na / total_signals * 100:.2f}%)
Upstream Error          : {n_err:,} ({n_err / total_signals * 100:.2f}%)

2. EXECUTION TIMING & PRICE METRICS (EXECUTED TRADES):
--------------------------------------------------------------------------------
Average Time to Trigger : {avg_mins:.1f} minutes
Median Time to Trigger  : {median_mins:.1f} minutes
Average Initial Spread  : {exec_df['Initial_Spread_Open'].mean():.2f} pts
Average Executed Spread : {exec_df['Actual_Execution_Open_Price'].mean():.2f} pts
Average Decay Realized  : {avg_decay:.2f} pts (Target: >= {decay_points} pts)

3. BREAKDOWN BY SIGNAL DIRECTION:
--------------------------------------------------------------------------------
"""
    for direction, grp in res_df.groupby("Signal_Direction"):
        exec_grp = grp[grp["Execution_Status"] == State.TRADE_EXECUTED]
        exp_grp = grp[grp["Execution_Status"] == State.SIGNAL_EXPIRED]
        summary_text += f"{direction} signals: Total={len(grp)}, Executed={len(exec_grp)} ({len(exec_grp)/len(grp)*100:.1f}%), Expired={len(exp_grp)} ({len(exp_grp)/len(grp)*100:.1f}%)\n"

    summary_text += "\n4. BREAKDOWN BY YEAR:\n"
    summary_text += "--------------------------------------------------------------------------------\n"
    res_df["Year"] = pd.to_datetime(res_df["Original_Signal_Timestamp"]).dt.year
    for year, grp in res_df.groupby("Year"):
        exec_grp = grp[grp["Execution_Status"] == State.TRADE_EXECUTED]
        exp_grp = grp[grp["Execution_Status"] == State.SIGNAL_EXPIRED]
        na_grp = grp[grp["Execution_Status"] == State.DATA_UNAVAILABLE]
        summary_text += f"Year {year}: Total={len(grp):4d} | Executed={len(exec_grp):4d} ({len(exec_grp)/len(grp)*100:5.1f}%) | Expired={len(exp_grp):4d} ({len(exp_grp)/len(grp)*100:5.1f}%) | Data NA={len(na_grp):3d}\n"

    summary_text += f"\nTotal Run Time: {_time.time() - t_start:.1f}s\n"
    summary_text += "================================================================================\n"

    out_summary.write_text(summary_text, encoding="utf-8")
    print("\n" + summary_text)

    return res_df


if __name__ == "__main__":
    run_spread_engine()
