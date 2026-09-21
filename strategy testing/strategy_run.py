#!/usr/bin/env python3
"""
strategy_run.py

Adapted runner for NIFTY option spread strategy using pre-aggregated
10M and 20M CSV data from E:/strategy testing/.

Strategy:
- 10M candles -> Incremental Supertrend (length=10, multiplier=3.0)
- 20M candles -> Incremental 20-minute FVG detection
- Alternating BUY/SELL signal filter
- 20M FVG -> Next 10M Supertrend confirmation (max 4 subsequent 10M candles)
"""

from __future__ import annotations

import logging
import threading
import unittest
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Optional, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("Strategy20M")

SignalSide = Literal["BUY", "SELL"]
Decision = Literal["EXECUTED", "REJECTED"]
ExecType = Literal["IMMEDIATE", "DELAYED", "NONE"]

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
@dataclass
class Config:
    input_10m_csv: Path = Path(r"E:\strategy testing\NSE_NIFTY, 10.csv")
    input_20m_csv: Path = Path(r"E:\strategy testing\NSE_NIFTY, 20 (1).csv")
    output_excel: Path = Path(r"E:\strategy testing\nifty_fvg_supertrend_output.xlsx")
    timezone: str = "Asia/Kolkata"
    st_timeframe: str = "10min"
    signal_timeframe: str = "20min"
    st_length: int = 10
    st_multiplier: float = 3.0
    confirm_window_candles: int = 4


# ---------------------------------------------------------------------------
# LIGHTWEIGHT TYPED DATA EVENTS (HOT PATH)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class CandleData:
    bucket_start: datetime
    bucket_end: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int = 0


@dataclass(slots=True)
class IncrementalSTResult:
    bucket_start: datetime
    st_value: float
    st_direction: int  # 1 for GREEN (bullish), -1 for RED (bearish)
    st_color: str      # "GREEN", "RED", "NA"


@dataclass(slots=True)
class RawFVGEvent:
    signal_time: datetime
    signal_direction: str  # "BUY" or "SELL"
    signal_open: float
    signal_high: float
    signal_low: float
    signal_close: float


@dataclass(slots=True)
class StrategySignalEvent:
    event_id: str
    signal_id: str
    signal_direction: str  # "BUY" or "SELL"
    signal_time: datetime
    confirmation_time: datetime
    execution_time: datetime
    execution_type: str    # "IMMEDIATE" or "DELAYED"
    signal_open: float
    signal_high: float
    signal_low: float
    signal_close: float
    supertrend_color: str
    supertrend_value: float
    confirmation_candle_start: datetime
    confirmation_candle_end: datetime
    decision: str = "EXECUTED"
    rejection_reason: str = ""
    status: str = "CONFIRMED"


# ---------------------------------------------------------------------------
# INCREMENTAL SUPERTREND CALCULATOR (10M CANDLES)
# ---------------------------------------------------------------------------
class IncrementalSupertrend:
    """
    Incremental Supertrend state machine mathematically identical to TradingView / Pandas ewm RMA.
    Length = 10, Multiplier = 3.0.
    """
    def __init__(self, length: int = 10, multiplier: float = 3.0):
        self.length = length
        self.multiplier = multiplier
        self.alpha = 1.0 / length
        self.count = 0
        self.prev_close: Optional[float] = None
        self.atr_rma: Optional[float] = None
        self.prev_fu: float = 0.0
        self.prev_fl: float = 0.0
        self.prev_st: Optional[float] = None

    def update(self, candle: CandleData) -> IncrementalSTResult:
        self.count += 1
        high, low, close = candle.high, candle.low, candle.close

        if self.prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self.prev_close), abs(low - self.prev_close))

        if self.atr_rma is None:
            self.atr_rma = tr
        else:
            self.atr_rma = (1.0 - self.alpha) * self.atr_rma + self.alpha * tr

        if self.count < self.length:
            self.prev_close = close
            return IncrementalSTResult(candle.bucket_start, np.nan, 0, "NA")

        hl2 = (high + low) / 2.0
        raw_upper = hl2 + self.multiplier * self.atr_rma
        raw_lower = hl2 - self.multiplier * self.atr_rma

        prev_close_val = self.prev_close if self.prev_close is not None else np.nan

        fl_i = raw_lower if (raw_lower > self.prev_fl or (prev_close_val < self.prev_fl if not np.isnan(prev_close_val) else False)) else self.prev_fl
        fu_i = raw_upper if (raw_upper < self.prev_fu or (prev_close_val > self.prev_fu if not np.isnan(prev_close_val) else False)) else self.prev_fu

        if self.prev_st is None:
            st_val = fl_i
            direction = 1
        elif self.prev_st == self.prev_fu:
            st_val = fl_i if close > fu_i else fu_i
            direction = 1 if st_val == fl_i else -1
        else:
            st_val = fu_i if close < fl_i else fl_i
            direction = 1 if st_val == fl_i else -1

        self.prev_fl = fl_i
        self.prev_fu = fu_i
        self.prev_st = st_val
        self.prev_close = close
        color = "GREEN" if direction == 1 else "RED"

        return IncrementalSTResult(candle.bucket_start, st_val, direction, color)


# ---------------------------------------------------------------------------
# INCREMENTAL FVG DETECTOR (20M CANDLES)
# ---------------------------------------------------------------------------
class IncrementalFVG:
    """
    Incremental Fair Value Gap (FVG) detector operating on rolling 20-minute candles.
    """
    def __init__(self, history_len: int = 10):
        self.history: deque[CandleData] = deque(maxlen=history_len)

    def update(self, candle: CandleData) -> Optional[RawFVGEvent]:
        self.history.append(candle)
        if len(self.history) < 3:
            return None

        c20_0 = self.history[-3]  # 2 candles earlier
        c20_1 = self.history[-2]  # 1 candle earlier
        c20_2 = self.history[-1]  # current signal candle

        is_bull = (c20_2.low > c20_0.high) and (c20_1.close > c20_0.high)
        is_bear = (c20_2.high < c20_0.low) and (c20_1.close < c20_0.low)

        if is_bull:
            return RawFVGEvent(
                signal_time=c20_2.bucket_start,
                signal_direction="BUY",
                signal_open=c20_2.open,
                signal_high=c20_2.high,
                signal_low=c20_2.low,
                signal_close=c20_2.close
            )
        elif is_bear:
            return RawFVGEvent(
                signal_time=c20_2.bucket_start,
                signal_direction="SELL",
                signal_open=c20_2.open,
                signal_high=c20_2.high,
                signal_low=c20_2.low,
                signal_close=c20_2.close
            )
        return None


# ---------------------------------------------------------------------------
# ALTERNATING SIGNAL FILTER
# ---------------------------------------------------------------------------
class AlternatingSignalFilterEngine:
    """
    Ensures valid alternating signal progression: BUY -> SELL -> BUY -> SELL.
    Rejects repeated same-side signals.
    """
    def __init__(self):
        self.last_kept_side: Optional[str] = None

    def process_signal(self, raw_evt: RawFVGEvent) -> Tuple[bool, str]:
        side = raw_evt.signal_direction
        if self.last_kept_side is None:
            self.last_kept_side = side
            return True, ""
        if side == self.last_kept_side:
            return False, "Ignored repeated same-side signal"
        self.last_kept_side = side
        return True, ""


# ---------------------------------------------------------------------------
# STRATEGY STATE MACHINE & ENGINE
# ---------------------------------------------------------------------------
class PendingSignalState:
    def __init__(self, raw_evt: RawFVGEvent, is_alternating_valid: bool, rejection_reason: str = ""):
        self.raw_evt = raw_evt
        self.is_alternating_valid = is_alternating_valid
        self.rejection_reason = rejection_reason
        self.window_count = 0
        self.needed_color = "GREEN" if raw_evt.signal_direction == "BUY" else "RED"


class StrategyEngine:
    """
    Low-latency event-driven Strategy Engine.
    Processes completed 10M & 20M candles incrementally and emits confirmed StrategySignalEvents.
    """
    def __init__(self, config: Config = Config()):
        self.config = config
        self.st_calc = IncrementalSupertrend(length=config.st_length, multiplier=config.st_multiplier)
        self.fvg_calc = IncrementalFVG(history_len=20)
        self.alt_filter = AlternatingSignalFilterEngine()

        self.pending_signals: List[PendingSignalState] = []
        self.st_history: deque[Tuple[CandleData, IncrementalSTResult]] = deque(maxlen=200)
        self.c20_history: deque[CandleData] = deque(maxlen=200)
        self._lock = threading.RLock()

        self.seq_id = 0

    def process_20m_candle(self, candle: CandleData) -> List[StrategySignalEvent]:
        """
        Invoked when a 20-minute candle completes. Checks for FVG and arms pending confirmation.
        """
        with self._lock:
            self.c20_history.append(candle)
            raw_evt = self.fvg_calc.update(candle)
            if not raw_evt:
                return []

            valid_alt, reason = self.alt_filter.process_signal(raw_evt)
            pending = PendingSignalState(raw_evt, valid_alt, reason)

            if not valid_alt:
                # Instantly emit rejected event for same-side repeat
                self.seq_id += 1
                rej_evt = StrategySignalEvent(
                    event_id=f"EVT_{self.seq_id:06d}",
                    signal_id=f"SIG_{int(raw_evt.signal_time.timestamp())}",
                    signal_direction=raw_evt.signal_direction,
                    signal_time=raw_evt.signal_time,
                    confirmation_time=raw_evt.signal_time,
                    execution_time=raw_evt.signal_time,
                    execution_type="NONE",
                    signal_open=raw_evt.signal_open,
                    signal_high=raw_evt.signal_high,
                    signal_low=raw_evt.signal_low,
                    signal_close=raw_evt.signal_close,
                    supertrend_color="NA",
                    supertrend_value=0.0,
                    confirmation_candle_start=raw_evt.signal_time,
                    confirmation_candle_end=raw_evt.signal_time,
                    decision="REJECTED",
                    rejection_reason=reason,
                    status="REJECTED"
                )
                return [rej_evt]
            else:
                self.pending_signals.append(pending)
                return []

    def process_10m_candle(self, candle: CandleData) -> List[StrategySignalEvent]:
        """
        Invoked when a 10-minute candle completes. Updates Supertrend and evaluates pending confirmations.
        """
        with self._lock:
            st_res = self.st_calc.update(candle)
            self.st_history.append((candle, st_res))

            emitted_events: List[StrategySignalEvent] = []
            remaining_pending: List[PendingSignalState] = []

            for pending in self.pending_signals:
                sig_time = pending.raw_evt.signal_time
                # Confirmation starts ONLY from completed 10M candles starting AFTER signal_time
                if candle.bucket_start <= sig_time:
                    remaining_pending.append(pending)
                    continue

                pending.window_count += 1

                if st_res.st_color == pending.needed_color:
                    # CONFIRMED SIGNAL!
                    self.seq_id += 1
                    exec_type = "IMMEDIATE" if pending.window_count == 1 else "DELAYED"
                    confirmation_time = candle.bucket_end  # Close time of confirming 10M candle

                    # Next 20M candle open timestamp after confirmation_time
                    execution_time = self._calc_next_20m_open(confirmation_time)

                    evt = StrategySignalEvent(
                        event_id=f"EVT_{self.seq_id:06d}",
                        signal_id=f"SIG_{int(sig_time.timestamp())}",
                        signal_direction=pending.raw_evt.signal_direction,
                        signal_time=sig_time,
                        confirmation_time=confirmation_time,
                        execution_time=execution_time,
                        execution_type=exec_type,
                        signal_open=pending.raw_evt.signal_open,
                        signal_high=pending.raw_evt.signal_high,
                        signal_low=pending.raw_evt.signal_low,
                        signal_close=pending.raw_evt.signal_close,
                        supertrend_color=st_res.st_color,
                        supertrend_value=st_res.st_value,
                        confirmation_candle_start=candle.bucket_start,
                        confirmation_candle_end=candle.bucket_end,
                        decision="EXECUTED",
                        rejection_reason="",
                        status="CONFIRMED"
                    )
                    emitted_events.append(evt)
                    logger.info(
                        "[STRATEGY CONFIRMED] Signal=%s SigTime=%s ExecType=%s ConfTime=%s",
                        evt.signal_direction, sig_time.strftime("%H:%M"), exec_type, confirmation_time.strftime("%H:%M")
                    )
                elif pending.window_count >= self.config.confirm_window_candles:
                    # REJECTED AFTER 4 CANDLES
                    self.seq_id += 1
                    rej_evt = StrategySignalEvent(
                        event_id=f"EVT_{self.seq_id:06d}",
                        signal_id=f"SIG_{int(sig_time.timestamp())}",
                        signal_direction=pending.raw_evt.signal_direction,
                        signal_time=sig_time,
                        confirmation_time=candle.bucket_end,
                        execution_time=candle.bucket_end,
                        execution_type="NONE",
                        signal_open=pending.raw_evt.signal_open,
                        signal_high=pending.raw_evt.signal_high,
                        signal_low=pending.raw_evt.signal_low,
                        signal_close=pending.raw_evt.signal_close,
                        supertrend_color=st_res.st_color,
                        supertrend_value=st_res.st_value,
                        confirmation_candle_start=candle.bucket_start,
                        confirmation_candle_end=candle.bucket_end,
                        decision="REJECTED",
                        rejection_reason="No matching Supertrend color in 4-candle window",
                        status="REJECTED"
                    )
                    emitted_events.append(rej_evt)
                else:
                    remaining_pending.append(pending)

            self.pending_signals = remaining_pending
            return emitted_events

    def _calc_next_20m_open(self, ts: datetime) -> datetime:
        """Finds next 20M candle boundary open timestamp after ts."""
        for c20 in self.c20_history:
            if c20.bucket_start > ts:
                return c20.bucket_start
        minutes_past = ts.minute % 20
        delta = 20 - minutes_past if minutes_past != 0 else 20
        return ts.replace(second=0, microsecond=0) + timedelta(minutes=delta)


# ---------------------------------------------------------------------------
# CSV LOADING & BACKTEST ADAPTER
# ---------------------------------------------------------------------------
def load_candles_from_csv(path: Path, minutes: int, from_date: Optional[datetime] = None) -> List[CandleData]:
    """Load pre-aggregated candles from CSV.

    Handles headers with possible trailing spaces ('time ' vs 'time').
    Expected columns: date, time, open, high, low, close
    """
    df = pd.read_csv(path)
    # Normalise column names: strip whitespace and lower-case
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"date", "time", "open", "high", "low", "close"}
    # Some CSVs use 'data' instead of 'date'
    if "date" not in df.columns and "data" in df.columns:
        df = df.rename(columns={"data": "date"})
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df["high"] = pd.to_numeric(df["high"], errors="coerce")
    df["low"] = pd.to_numeric(df["low"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    ts = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        format="%d-%m-%Y %H:%M",
        errors="coerce",
    )
    df = df.assign(bucket_start=ts).dropna(subset=["bucket_start"])

    if from_date is not None:
        df = df[df["bucket_start"] >= from_date]

    candles: List[CandleData] = []
    for _, r in df.iterrows():
        start = r["bucket_start"]
        candles.append(CandleData(
            bucket_start=start,
            bucket_end=start + timedelta(minutes=minutes),
            open=float(r["open"]),
            high=float(r["high"]),
            low=float(r["low"]),
            close=float(r["close"]),
        ))
    return candles


def build_system(config: Config, from_date: Optional[datetime] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Historical backtest adapter using pre-aggregated 10M and 20M CSV candles.
    """
    candles_10m = load_candles_from_csv(config.input_10m_csv, 10, from_date=from_date)
    candles_20m = load_candles_from_csv(config.input_20m_csv, 20, from_date=from_date)

    engine = StrategyEngine(config)
    all_events: List[StrategySignalEvent] = []

    # Interleave 10m and 20m candle events chronologically by completion time.
    # 20M is processed before 10M when both complete at the same instant.
    events_timeline: List[Tuple[datetime, str, CandleData]] = []
    for c in candles_10m:
        events_timeline.append((c.bucket_end, "10M", c))
    for c in candles_20m:
        events_timeline.append((c.bucket_end, "20M", c))

    events_timeline.sort(key=lambda x: (x[0], 0 if x[1] == "20M" else 1))

    for comp_time, timeframe, candle in events_timeline:
        if timeframe == "20M":
            evts = engine.process_20m_candle(candle)
        else:
            evts = engine.process_10m_candle(candle)
        all_events.extend(evts)

    raw_rows = []
    conf_rows = []

    for evt in all_events:
        r_dict = {
            "signal_time": evt.signal_time,
            "signal_direction": evt.signal_direction,
            "signal_open": evt.signal_open,
            "signal_high": evt.signal_high,
            "signal_low": evt.signal_low,
            "signal_close": evt.signal_close,
            "is_alternating_valid": (evt.rejection_reason != "Ignored repeated same-side signal"),
            "ignored_reason": evt.rejection_reason if evt.decision == "REJECTED" else ""
        }
        raw_rows.append(r_dict)

        c_dict = {
            "signal_time": evt.signal_time,
            "signal_direction": evt.signal_direction,
            "decision": evt.decision,
            "execution_type": evt.execution_type,
            "confirmation_time": evt.confirmation_time,
            "execution_time": evt.execution_time,
            "rejection_reason": evt.rejection_reason,
            "signal_open": evt.signal_open,
            "signal_high": evt.signal_high,
            "signal_low": evt.signal_low,
            "signal_close": evt.signal_close,
            "supertrend_color": evt.supertrend_color,
            "supertrend_value": evt.supertrend_value,
        }
        conf_rows.append(c_dict)

    raw_sheet = pd.DataFrame(raw_rows) if raw_rows else pd.DataFrame()
    conf_sheet = pd.DataFrame(conf_rows) if conf_rows else pd.DataFrame()

    return raw_sheet, conf_sheet


def save_output(raw_sheet: pd.DataFrame, conf_sheet: pd.DataFrame, output_excel: Path) -> None:
    output_excel.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_excel, engine="openpyxl", mode="w") as writer:
        raw_sheet.to_excel(writer, sheet_name="Sheet1_Raw_FVG", index=False)
        conf_sheet.to_excel(writer, sheet_name="Sheet2_Confirmed", index=False)


def main() -> None:
    cfg = Config()
    # Run on 2026 data from January 1st onwards.
    from_date = datetime(2026, 1, 1)

    if not cfg.input_10m_csv.exists():
        raise FileNotFoundError(f"10M input not found: {cfg.input_10m_csv}")
    if not cfg.input_20m_csv.exists():
        raise FileNotFoundError(f"20M input not found: {cfg.input_20m_csv}")

    raw_sheet, conf_sheet = build_system(cfg, from_date=from_date)
    save_output(raw_sheet, conf_sheet, cfg.output_excel)
    print(f"Saved: {cfg.output_excel}")
    print(f"Raw signals: {len(raw_sheet)}")
    if not conf_sheet.empty:
        executed = (conf_sheet["decision"] == "EXECUTED").sum()
        rejected = (conf_sheet["decision"] == "REJECTED").sum()
        print(f"Executed: {executed} | Rejected: {rejected}")
    else:
        print("Executed: 0 | Rejected: 0")


# ---------------------------------------------------------------------------
# UNIT TESTS
# ---------------------------------------------------------------------------
class TestStrategyEngine(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        start_dt = datetime(2026, 8, 18, 9, 15)
        times = [start_dt + timedelta(minutes=10 * i) for i in range(375)]

        closes = 24000 + np.cumsum(np.random.randn(375) * 5)
        highs = closes + np.random.rand(375) * 10
        lows = closes - np.random.rand(375) * 10
        opens = (highs + lows) / 2.0

        self.candles_10m = []
        self.candles_20m = []
        for i, t in enumerate(times):
            c = CandleData(t, t + timedelta(minutes=10), opens[i], highs[i], lows[i], closes[i])
            self.candles_10m.append(c)
            if i % 2 == 1:
                c20 = CandleData(
                    times[i - 1],
                    times[i - 1] + timedelta(minutes=20),
                    opens[i - 1],
                    max(highs[i - 1], highs[i]),
                    min(lows[i - 1], lows[i]),
                    closes[i]
                )
                self.candles_20m.append(c20)

    def test_incremental_supertrend(self):
        inc_st = IncrementalSupertrend(10, 3.0)
        results = [inc_st.update(c) for c in self.candles_10m]
        self.assertEqual(len(results), len(self.candles_10m))
        self.assertTrue(any(r.st_color in ("GREEN", "RED") for r in results[10:]))

    def test_strategy_engine_pipeline(self):
        engine = StrategyEngine()
        all_events = []

        events_timeline = []
        for c in self.candles_10m:
            events_timeline.append((c.bucket_end, "10M", c))
        for c in self.candles_20m:
            events_timeline.append((c.bucket_end, "20M", c))
        events_timeline.sort(key=lambda x: (x[0], 0 if x[1] == "20M" else 1))

        for comp_time, timeframe, candle in events_timeline:
            if timeframe == "20M":
                evts = engine.process_20m_candle(candle)
            else:
                evts = engine.process_10m_candle(candle)
            all_events.extend(evts)

        self.assertTrue(isinstance(all_events, list))


if __name__ == "__main__":
    main()
