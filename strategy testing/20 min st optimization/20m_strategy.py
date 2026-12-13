#!/usr/bin/env python3
"""
20m_strategy.py

Production-grade, low-latency live strategy module for NIFTY option spread strategy.
Combines 20-minute Fair Value Gap (FVG) signals with 10-minute Supertrend confirmation.

RESPONSIBILITIES OF THIS FILE:
1. 10M candles -> Incremental Supertrend (length=12, multiplier=2.25)
2. 20M candles -> Incremental 20-minute FVG detection
3. Alternating BUY/SELL signal filter
4. 20M FVG -> Next 10M Supertrend confirmation (max 5 subsequent 10M candles)
5. Emits StrategySignalEvent (Confirmed / Rejected)

NOTE:
- Resampling logic (1M -> 10M / 20M) is COMPLETELY REMVED from this strategy file.
- The live strategy path ONLY consumes completed 10M and 20M candles from nifty_resample_engine.py.
- Uses lightweight dataclasses with slots=True and bounded in-memory deques.
- Pure event-driven, asyncio-safe, and multiprocessing-safe architecture.
"""

from __future__ import annotations

import logging
import threading
import time
import unittest
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Optional, List, Dict, Tuple, Any

import numpy as np
import pandas as pd

from supertrend import IncrementalSupertrend, IncrementalSTResult, GREEN, RED, MIXED, NA

logger = logging.getLogger("Strategy20M")

SignalSide = Literal["BUY", "SELL"]
Decision = Literal["EXECUTED", "REJECTED"]
ExecType = Literal["IMMEDIATE", "DELAYED", "NONE"]

# Rejection reasons (spec section 8)
R_SAME_SIDE = "Ignored repeated same-side signal"
R_HTF_OPPOSITE = "HTF_DIRECTION_OPPOSITE"
R_LTF_OPPOSITE = "LTF_DIRECTION_OPPOSITE"
R_MIXED = "SUPERTREND_MIXED"
R_HTF_CHANGED = "HTF_TREND_CHANGED"
R_TIMEOUT = "FOUR_CANDLE_TIMEOUT"
R_HTF_NOT_READY = "HTF_DATA_NOT_READY"
R_BASELINE_TIMEOUT = "No matching Supertrend color in 4-candle window"

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
@dataclass
class Config:
    input_csv: Path = Path(r"E:\strategy testing\20 min st optimization\NIFTY_1M_STITCHED_2021_2026.parquet")
    output_excel: Path = Path(r"E:\strategy testing\20 min st optimization\nifty_fvg_supertrend_output.xlsx")
    timezone: str = "Asia/Kolkata"
    st_timeframe: str = "10min"
    signal_timeframe: str = "20min"
    st_length: int = 12
    st_multiplier: float = 2.25
    confirm_window_candles: int = 5
    # --- two-timeframe upgrade (None => original baseline behaviour) ---
    htf_timeframe_min: Optional[int] = None       # 30, 45 or 60; None = baseline
    st10_fast: Tuple[int, float] = (12, 2.25)     # 10M fast Supertrend (length, mult)
    st10_slow: Optional[Tuple[int, float]] = None  # 10M slow Supertrend; None => single ST (baseline)
    htf_fast: Tuple[int, float] = (14, 3.0)
    htf_slow: Tuple[int, float] = (20, 4.0)
    wait_for_alignment: bool = True               # False => reject immediately on disagreement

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
    htf_supertrend_color: str = ""
    htf_timeframe_min: int = 0
    confirmation_candles: int = 0

# ---------------------------------------------------------------------------
# INCREMENTAL SUPERTREND: imported from supertrend.py (single source of truth,
# bit-identical to the previous inline implementation; see test suite).
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# DUAL SUPERTREND TIMEFRAME TRACKER (fast + slow must agree, else MIXED)
# ---------------------------------------------------------------------------
class DualSupertrendTracker:
    """
    Maintains a fast and a slow IncrementalSupertrend on one timeframe and
    classifies the timeframe as GREEN / RED / MIXED / NA after each candle.
    """
    def __init__(self, fast: Tuple[int, float], slow: Tuple[int, float]):
        self.fast = IncrementalSupertrend(length=fast[0], multiplier=fast[1])
        self.slow = IncrementalSupertrend(length=slow[0], multiplier=slow[1])
        self.color: str = NA
        self.fast_result: Optional[IncrementalSTResult] = None
        self.slow_result: Optional[IncrementalSTResult] = None

    def update(self, candle: CandleData) -> str:
        self.fast_result = self.fast.update(candle)
        self.slow_result = self.slow.update(candle)
        fd, sd = self.fast_result.st_direction, self.slow_result.st_direction
        if fd == 0 or sd == 0:
            self.color = NA
        elif fd == 1 and sd == 1:
            self.color = GREEN
        elif fd == -1 and sd == -1:
            self.color = RED
        else:
            self.color = MIXED
        return self.color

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

        # Standard SMC Fair Value Gap (FVG) - 3-Candle Confirmation (Matching TradingView):
        # Bullish: C2 low above C0 high and C1 close broke out above C0 high
        # Bearish: C2 high below C0 low and C1 close broke down below C0 low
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
    Rejects repeated same-side raw signals without an opposite signal in between.
    If an existing signal is still PENDING_ST (waiting for 10M Supertrend confirmation),
    a newer valid same-side FVG candle REFRESHES the pending signal to the latest candle.
    RAW SIGNAL RESET: Any valid raw FVG signal (BUY or SELL) updates last_kept_side and
    last_confirmed_side, resetting the alternating sequence so subsequent opposite raw signals
    are allowed even if the intermediate raw signal was unconfirmed by Supertrend.
    """
    def __init__(self):
        self.last_kept_side: Optional[str] = None
        self.last_confirmed_side: Optional[str] = None
        self.last_pending_side: Optional[str] = None
        self.is_last_refresh: bool = False

    def process_signal(self, raw_evt: RawFVGEvent, is_any_pending: bool = False) -> Tuple[bool, str]:
        side = raw_evt.signal_direction
        self.is_last_refresh = False

        # If there is an active pending signal of the same side, refresh it with this latest candle
        if is_any_pending and side == self.last_pending_side:
            self.is_last_refresh = True
            return True, ""

        # If the last raw/kept signal was on the same side, reject repeated signal
        if self.last_kept_side is not None and side == self.last_kept_side and not is_any_pending:
            return False, "Ignored repeated same-side signal"

        self.last_kept_side = side
        self.last_confirmed_side = side
        self.last_pending_side = side
        return True, ""

    def on_signal_confirmed(self, side: str):
        """Called when a signal successfully confirms."""
        self.last_confirmed_side = side
        self.last_kept_side = side
        self.last_pending_side = None

    def on_signal_rejected(self):
        """Called when a pending signal expires unconfirmed."""
        self.last_pending_side = None

from datetime import time as dt_time

def calc_confirmation_deadline(signal_open_time: datetime, window_candles: int = 4) -> datetime:
    """
    Calculates the exact deadline for `window_candles` 10-minute candles, taking into account
    market close at 15:15/15:30 and next trading day morning 09:15 session rollover.
    E.g. (4 candles) 14:55 Open -> C1(15:05), C2(15:15), C3(Next Day 09:25), C4(Next Day 09:35) -> Deadline: 09:35.
    """
    cur_t = signal_open_time
    candles_left = window_candles
    while candles_left > 0:
        if cur_t.time() >= dt_time(15, 15, 0):
            # Roll over to next trading day 09:15
            next_day = cur_t.date() + timedelta(days=1)
            while next_day.weekday() >= 5:  # Skip Saturday and Sunday
                next_day += timedelta(days=1)
            cur_t = datetime.combine(next_day, dt_time(9, 15, 0))

        cur_t += timedelta(minutes=10)
        candles_left -= 1

    return cur_t

def _timeout_reason(htf_active: bool, htf_ready: bool, htf_ever_aligned: bool,
                    ltf_ever_matched: bool, mixed_seen: bool) -> str:
    """Structured rejection reason when the 4-candle confirmation window expires."""
    if htf_active:
        if not htf_ready:
            return R_HTF_NOT_READY
        if not htf_ever_aligned:
            return R_HTF_OPPOSITE
        if not ltf_ever_matched:
            return R_LTF_OPPOSITE
        if mixed_seen:
            return R_MIXED
        return R_TIMEOUT
    return R_BASELINE_TIMEOUT

# ---------------------------------------------------------------------------
# STRATEGY STATE MACHINE & ENGINE
# ---------------------------------------------------------------------------
class PendingSignalState:
    def __init__(self, raw_evt: RawFVGEvent, is_alternating_valid: bool, rejection_reason: str = "", signal_open_time: Optional[datetime] = None, window_candles: int = 4):
        self.raw_evt = raw_evt
        self.is_alternating_valid = is_alternating_valid
        self.rejection_reason = rejection_reason
        self.window_count = 0
        self.signal_open_time = signal_open_time or (raw_evt.signal_time + timedelta(minutes=20))
        self.needed_color = "GREEN" if raw_evt.signal_direction == "BUY" else "RED"
        self.confirmation_deadline = calc_confirmation_deadline(self.signal_open_time, window_candles)
        self.status = "PENDING_ST"
        self.candle_history: List[Dict[str, Any]] = []
        # --- two-timeframe tracking ---
        self.htf_color_at_creation: str = NA
        self.htf_ever_aligned: bool = False
        self.ltf_ever_matched: bool = False
        self.htf_ready: bool = False
        self.mixed_seen: bool = False

class StrategyEngine:
    """
    Low-latency event-driven Strategy Engine.
    Processes completed 10M & 20M candles incrementally and emits confirmed StrategySignalEvents.
    When config.htf_timeframe_min is set, a higher-timeframe dual-Supertrend filter
    (fed via process_htf_candle) must ALSO agree with the signal direction.
    """
    def __init__(self, config: Config = Config()):
        self.config = config
        if config.st10_slow is not None:
            # experiment mode: dual (fast+slow) Supertrend on 10M
            self.st_calc = IncrementalSupertrend(length=config.st10_fast[0], multiplier=config.st10_fast[1])
            self.st10_slow = IncrementalSupertrend(length=config.st10_slow[0], multiplier=config.st10_slow[1])
        else:
            # baseline mode: single 10M Supertrend (original behaviour)
            self.st_calc = IncrementalSupertrend(length=config.st_length, multiplier=config.st_multiplier)
            self.st10_slow = None
        self.htf_tracker = (DualSupertrendTracker(config.htf_fast, config.htf_slow)
                            if config.htf_timeframe_min is not None else None)
        self.fvg_calc = IncrementalFVG(history_len=20)
        self.alt_filter = AlternatingSignalFilterEngine()

        self.pending_signals: List[PendingSignalState] = []
        self.st_history: deque[Tuple[CandleData, IncrementalSTResult]] = deque(maxlen=200)
        self.c20_history: deque[CandleData] = deque(maxlen=200)
        self.htf_history: deque[CandleData] = deque(maxlen=200)
        self._lock = threading.RLock()

        self.seq_id = 0

    @property
    def htf_active(self) -> bool:
        return self.htf_tracker is not None

    def process_htf_candle(self, candle: CandleData) -> None:
        """
        Invoked when a higher-timeframe (30/45/60M) candle completes.
        Only fully completed candles may be passed here; the latest completed
        color is what confirmation logic sees (no look-ahead).
        """
        if self.htf_tracker is None:
            return
        with self._lock:
            expected = timedelta(minutes=self.config.htf_timeframe_min)
            if candle.bucket_end - candle.bucket_start != expected:
                logger.error("[CORRUPT HTF CANDLE REJECTED] Expected %s, got %s (%s to %s)",
                             expected, candle.bucket_end - candle.bucket_start,
                             candle.bucket_start, candle.bucket_end)
                return
            self.htf_history.append(candle)
            color = self.htf_tracker.update(candle)
            logger.info("[HTF %dM ST] %s-%s fast=%s slow=%s -> %s",
                        self.config.htf_timeframe_min,
                        candle.bucket_start.strftime("%H:%M"), candle.bucket_end.strftime("%H:%M"),
                        self.htf_tracker.fast_result.st_color,
                        self.htf_tracker.slow_result.st_color, color)

    def _latest_htf_color(self) -> str:
        return self.htf_tracker.color if self.htf_tracker is not None else NA

    def _st10_color(self, fast_res: Optional[IncrementalSTResult]) -> str:
        """Combined 10M color: single ST (baseline) or fast+slow dual (experiment)."""
        if fast_res is None:
            return NA
        if self.st10_slow is None:
            return fast_res.st_color
        sd = self.st10_slow.direction if self.st10_slow.count >= self.st10_slow.length else 0
        fd = fast_res.st_direction
        if fd == 0 or sd == 0:
            return NA
        if fd == 1 and sd == 1:
            return GREEN
        if fd == -1 and sd == -1:
            return RED
        return MIXED

    def process_20m_candle(self, candle: CandleData) -> List[StrategySignalEvent]:
        """
        Invoked when a 20-minute candle completes. Checks for FVG and evaluates 10M ST.
        Signal actionable at next OPEN (candle.bucket_end).
        CRITICAL ARCHITECTURE:
        1. 20M FVG Signal Detection happens FIRST. If valid, the signal is ALWAYS created.
        2. 10M Supertrend Confirmation happens SECOND.
           - If ST aligned: CONFIRMED IMMEDIATELY.
           - If ST misaligned: PENDING_ST (monitored across C1-C4 window).
        """
        with self._lock:
            # ---------------------------------------------------------------
            # 1. CANDLE PURITY CHECK: Ensure ONLY genuine 20M candles enter
            # ---------------------------------------------------------------
            c_duration = candle.bucket_end - candle.bucket_start
            if c_duration != timedelta(minutes=20):
                logger.error("[CORRUPT CANDLE REJECTED] Expected 20-min duration, got %s (%s to %s)",
                             c_duration, candle.bucket_start, candle.bucket_end)
                return []

            self.c20_history.append(candle)
            raw_evt = self.fvg_calc.update(candle)
            if not raw_evt:
                return []

            is_any_pending = len(self.pending_signals) > 0
            valid_alt, reason = self.alt_filter.process_signal(raw_evt, is_any_pending=is_any_pending)
            signal_open_time = candle.bucket_end
            sig_id = f"NIFTY_20M_{raw_evt.signal_direction}_{candle.bucket_start.strftime('%Y%m%d%H%M')}"

            if not valid_alt:
                # Instantly emit rejected event for same-side repeat
                self.seq_id += 1
                rej_evt = StrategySignalEvent(
                    event_id=f"EVT_{self.seq_id:06d}",
                    signal_id=sig_id,
                    signal_direction=raw_evt.signal_direction,
                    signal_time=candle.bucket_start,
                    confirmation_time=signal_open_time,
                    execution_time=signal_open_time,
                    execution_type="NONE",
                    signal_open=raw_evt.signal_open,
                    signal_high=raw_evt.signal_high,
                    signal_low=raw_evt.signal_low,
                    signal_close=raw_evt.signal_close,
                    supertrend_color="NA",
                    supertrend_value=0.0,
                    confirmation_candle_start=candle.bucket_start,
                    confirmation_candle_end=signal_open_time,
                    decision="REJECTED",
                    rejection_reason=reason,
                    status="REJECTED"
                )
                return [rej_evt]

            # ---------------------------------------------------------------
            # 2. TWO-TIMEFRAME SUPERTREND CHECK ON CREATED 20M SIGNAL
            #    10M ST (fast or fast+slow dual) AND, when active, the HTF
            #    dual-Supertrend must both agree with the signal direction.
            # ---------------------------------------------------------------
            needed_color = "GREEN" if raw_evt.signal_direction == "BUY" else "RED"
            opposite_color = RED if needed_color == GREEN else GREEN
            latest_st = self.st_history[-1][1] if self.st_history else None
            st10_color = self._st10_color(latest_st)
            htf_color = self._latest_htf_color() if self.htf_active else needed_color
            htf_tf = self.config.htf_timeframe_min or 0

            # A newly created valid FVG supersedes any existing pending signal.
            # The old pending is RECORDED as SUPERSEDED - never silently discarded.
            pre_events: List[StrategySignalEvent] = []
            for old in self.pending_signals:
                self.seq_id += 1
                pre_events.append(StrategySignalEvent(
                    event_id=f"EVT_{self.seq_id:06d}",
                    signal_id=f"NIFTY_20M_{old.raw_evt.signal_direction}_{old.raw_evt.signal_time.strftime('%Y%m%d%H%M')}",
                    signal_direction=old.raw_evt.signal_direction,
                    signal_time=old.raw_evt.signal_time,
                    confirmation_time=signal_open_time,
                    execution_time=signal_open_time,
                    execution_type="NONE",
                    signal_open=old.raw_evt.signal_open,
                    signal_high=old.raw_evt.signal_high,
                    signal_low=old.raw_evt.signal_low,
                    signal_close=old.raw_evt.signal_close,
                    supertrend_color=st10_color,
                    supertrend_value=latest_st.st_value if latest_st else 0.0,
                    confirmation_candle_start=candle.bucket_start,
                    confirmation_candle_end=signal_open_time,
                    decision="SUPERSEDED",
                    rejection_reason=f"Superseded by newer {raw_evt.signal_direction} FVG signal",
                    status="SUPERSEDED",
                    htf_supertrend_color=htf_color if self.htf_active else "",
                    htf_timeframe_min=htf_tf,
                    confirmation_candles=old.window_count
                ))
                logger.info("[STRATEGY SUPERSEDED] Old pending %s (SigTime=%s) replaced by newer %s FVG after %d window candles",
                            old.raw_evt.signal_direction, old.raw_evt.signal_time.strftime("%H:%M"),
                            raw_evt.signal_direction, old.window_count)
            if pre_events:
                self.pending_signals.clear()
                self.alt_filter.on_signal_rejected()

            if st10_color == needed_color and htf_color == needed_color:
                # Supertrend is ALREADY aligned at the signal open event!
                self.seq_id += 1
                self.pending_signals.clear()
                self.alt_filter.on_signal_confirmed(raw_evt.signal_direction)
                conf_c_start = self.st_history[-1][0].bucket_start if self.st_history else signal_open_time
                conf_c_end = self.st_history[-1][0].bucket_end if self.st_history else signal_open_time
                evt = StrategySignalEvent(
                    event_id=f"EVT_{self.seq_id:06d}",
                    signal_id=sig_id,
                    signal_direction=raw_evt.signal_direction,
                    signal_time=candle.bucket_start,
                    confirmation_time=signal_open_time,
                    execution_time=signal_open_time,
                    execution_type="IMMEDIATE",
                    signal_open=raw_evt.signal_open,
                    signal_high=raw_evt.signal_high,
                    signal_low=raw_evt.signal_low,
                    signal_close=raw_evt.signal_close,
                    supertrend_color=st10_color,
                    supertrend_value=latest_st.st_value,
                    confirmation_candle_start=conf_c_start,
                    confirmation_candle_end=conf_c_end,
                    decision="EXECUTED",
                    rejection_reason="",
                    status="CONFIRMED",
                    htf_supertrend_color=htf_color if self.htf_active else "",
                    htf_timeframe_min=htf_tf,
                    confirmation_candles=0
                )
                logger.info("[STRATEGY CONFIRMED IMMEDIATE] Signal=%s SigTime=%s OpenTime=%s ST=%s",
                            evt.signal_direction, candle.bucket_start.strftime("%H:%M"), signal_open_time.strftime("%H:%M"), latest_st.st_color)
                return pre_events + [evt]
            elif self.htf_active and htf_color == opposite_color:
                # HTF direction is opposite at signal creation: reject immediately,
                # never leave a directionally invalid signal pending.
                self.seq_id += 1
                rej_evt = StrategySignalEvent(
                    event_id=f"EVT_{self.seq_id:06d}",
                    signal_id=sig_id,
                    signal_direction=raw_evt.signal_direction,
                    signal_time=candle.bucket_start,
                    confirmation_time=signal_open_time,
                    execution_time=signal_open_time,
                    execution_type="NONE",
                    signal_open=raw_evt.signal_open,
                    signal_high=raw_evt.signal_high,
                    signal_low=raw_evt.signal_low,
                    signal_close=raw_evt.signal_close,
                    supertrend_color=st10_color,
                    supertrend_value=latest_st.st_value if latest_st else 0.0,
                    confirmation_candle_start=candle.bucket_start,
                    confirmation_candle_end=signal_open_time,
                    decision="REJECTED",
                    rejection_reason=R_HTF_OPPOSITE,
                    status="REJECTED",
                    htf_supertrend_color=htf_color,
                    htf_timeframe_min=htf_tf,
                    confirmation_candles=0
                )
                self.alt_filter.on_signal_rejected()
                logger.info("[STRATEGY REJECTED HTF_OPPOSITE] Signal=%s SigTime=%s HTF=%s",
                            raw_evt.signal_direction, candle.bucket_start.strftime("%H:%M"), htf_color)
                return pre_events + [rej_evt]
            elif not self.config.wait_for_alignment:
                # Immediate-rejection mode: no waiting when the two Supertrends disagree
                if self.htf_active and htf_color in (NA,):
                    rej_reason = R_HTF_NOT_READY
                elif self.htf_active and ((needed_color == GREEN and htf_color == RED) or
                                          (needed_color == RED and htf_color == GREEN)):
                    rej_reason = R_HTF_OPPOSITE
                elif st10_color in (NA, MIXED) or (self.htf_active and htf_color == MIXED):
                    rej_reason = R_MIXED
                else:
                    rej_reason = R_LTF_OPPOSITE
                self.seq_id += 1
                rej_evt = StrategySignalEvent(
                    event_id=f"EVT_{self.seq_id:06d}",
                    signal_id=sig_id,
                    signal_direction=raw_evt.signal_direction,
                    signal_time=candle.bucket_start,
                    confirmation_time=signal_open_time,
                    execution_time=signal_open_time,
                    execution_type="NONE",
                    signal_open=raw_evt.signal_open,
                    signal_high=raw_evt.signal_high,
                    signal_low=raw_evt.signal_low,
                    signal_close=raw_evt.signal_close,
                    supertrend_color=st10_color,
                    supertrend_value=latest_st.st_value if latest_st else 0.0,
                    confirmation_candle_start=candle.bucket_start,
                    confirmation_candle_end=signal_open_time,
                    decision="REJECTED",
                    rejection_reason=rej_reason,
                    status="REJECTED",
                    htf_supertrend_color=htf_color if self.htf_active else "",
                    htf_timeframe_min=htf_tf,
                    confirmation_candles=0
                )
                self.alt_filter.on_signal_rejected()
                logger.info("[STRATEGY REJECTED IMMEDIATE] Signal=%s SigTime=%s Reason=%s",
                            raw_evt.signal_direction, candle.bucket_start.strftime("%H:%M"), rej_reason)
                return pre_events + [rej_evt]
            elif self.config.confirm_window_candles == 0:
                # Zero-candle confirmation window: immediate confirmation only,
                # otherwise the signal EXPIRES at once (no pending state).
                self.seq_id += 1
                rej_evt = StrategySignalEvent(
                    event_id=f"EVT_{self.seq_id:06d}",
                    signal_id=sig_id,
                    signal_direction=raw_evt.signal_direction,
                    signal_time=candle.bucket_start,
                    confirmation_time=signal_open_time,
                    execution_time=signal_open_time,
                    execution_type="NONE",
                    signal_open=raw_evt.signal_open,
                    signal_high=raw_evt.signal_high,
                    signal_low=raw_evt.signal_low,
                    signal_close=raw_evt.signal_close,
                    supertrend_color=st10_color,
                    supertrend_value=latest_st.st_value if latest_st else 0.0,
                    confirmation_candle_start=candle.bucket_start,
                    confirmation_candle_end=signal_open_time,
                    decision="REJECTED",
                    rejection_reason=_timeout_reason(self.htf_active, False, False, False, False),
                    status="REJECTED",
                    htf_supertrend_color=htf_color if self.htf_active else "",
                    htf_timeframe_min=htf_tf,
                    confirmation_candles=0
                )
                self.alt_filter.on_signal_rejected()
                return pre_events + [rej_evt]
            else:
                # 10M/HTF ST not aligned -> Signal is CREATED and enters PENDING_ST state
                self.seq_id += 1
                pending = PendingSignalState(raw_evt, valid_alt, reason, signal_open_time=signal_open_time,
                                             window_candles=self.config.confirm_window_candles)
                pending.htf_color_at_creation = htf_color
                pending.htf_ever_aligned = (htf_color == needed_color)
                pending.ltf_ever_matched = (st10_color == needed_color)
                pending.htf_ready = htf_color not in (NA,) if self.htf_active else True
                pending.mixed_seen = st10_color in (NA, MIXED) or (self.htf_active and htf_color == MIXED)
                self.pending_signals.clear()
                self.pending_signals.append(pending)

                st_color = st10_color
                st_val = latest_st.st_value if latest_st else 0.0
                conf_c_start = candle.bucket_start
                conf_c_end = signal_open_time

                pending_evt = StrategySignalEvent(
                    event_id=f"EVT_{self.seq_id:06d}",
                    signal_id=sig_id,
                    signal_direction=raw_evt.signal_direction,
                    signal_time=candle.bucket_start,
                    confirmation_time=signal_open_time,
                    execution_time=signal_open_time,
                    execution_type="PENDING",
                    signal_open=raw_evt.signal_open,
                    signal_high=raw_evt.signal_high,
                    signal_low=raw_evt.signal_low,
                    signal_close=raw_evt.signal_close,
                    supertrend_color=st_color,
                    supertrend_value=st_val,
                    confirmation_candle_start=conf_c_start,
                    confirmation_candle_end=conf_c_end,
                    decision="PENDING",
                    rejection_reason="",
                    status="PENDING_ST",
                    htf_supertrend_color=htf_color if self.htf_active else "",
                    htf_timeframe_min=htf_tf,
                    confirmation_candles=0
                )
                logger.info("[STRATEGY SIGNAL CREATED] Signal=%s SigTime=%s OpenTime=%s Status=PENDING_ST | Awaiting %s ST (Window: %d candles C1-C%d)",
                            raw_evt.signal_direction, candle.bucket_start.strftime("%H:%M"), signal_open_time.strftime("%H:%M"), needed_color,
                            self.config.confirm_window_candles, self.config.confirm_window_candles)
                return pre_events + [pending_evt]

    def process_10m_candle(self, candle: CandleData) -> List[StrategySignalEvent]:
        """
        Invoked when a 10-minute candle completes. Updates Supertrend and evaluates pending confirmations.
        """
        with self._lock:
            c_duration = candle.bucket_end - candle.bucket_start
            if c_duration != timedelta(minutes=10):
                logger.error("[CORRUPT 10M CANDLE REJECTED] Expected 10-min duration, got %s (%s to %s)",
                             c_duration, candle.bucket_start, candle.bucket_end)
                return []

            st_res = self.st_calc.update(candle)
            if self.st10_slow is not None:
                self.st10_slow.update(candle)
            self.st_history.append((candle, st_res))
            st10_color = self._st10_color(st_res)
            htf_color = self._latest_htf_color() if self.htf_active else ""
            htf_tf = self.config.htf_timeframe_min or 0

            emitted_events: List[StrategySignalEvent] = []
            remaining_pending: List[PendingSignalState] = []

            for pending in self.pending_signals:
                # Confirmation evaluates ONLY completed 10M candles that end AFTER signal open time
                if candle.bucket_end <= pending.signal_open_time:
                    remaining_pending.append(pending)
                    continue

                pending.window_count += 1
                sig_id = f"NIFTY_20M_{pending.raw_evt.signal_direction}_{pending.raw_evt.signal_time.strftime('%Y%m%d%H%M')}"
                needed = pending.needed_color
                opposite = RED if needed == GREEN else GREEN
                ltf_ok = (st10_color == needed)
                htf_ok = (not self.htf_active) or (htf_color == needed)
                is_match = ltf_ok and htf_ok
                remaining = max(0, self.config.confirm_window_candles - pending.window_count)

                if self.htf_active:
                    if htf_color != NA:
                        pending.htf_ready = True
                    if htf_color == needed:
                        pending.htf_ever_aligned = True
                    if htf_color == MIXED:
                        pending.mixed_seen = True
                if ltf_ok:
                    pending.ltf_ever_matched = True
                if st10_color == MIXED:
                    pending.mixed_seen = True

                # Explicit Section 5 logging for every completed 10M candle
                logger.info(
                    "[10M CONFIRMATION CHECK] Candle=C%d | Window=%s-%s | ST10=%s HTF=%s Required=%s | Result=%s | Remaining=%d | State=%s",
                    pending.window_count,
                    candle.bucket_start.strftime("%H:%M"),
                    candle.bucket_end.strftime("%H:%M"),
                    st10_color,
                    htf_color if self.htf_active else "OFF",
                    needed,
                    "MATCH" if is_match else "NO MATCH",
                    remaining,
                    "CONFIRMED -> ARMING 3-PT TRIGGER" if is_match else ("REJECTED" if remaining == 0 else "WAITING_ST_CONFIRMATION")
                )

                pending.candle_history.append({
                    "candle_num": f"C{pending.window_count}",
                    "start": candle.bucket_start.strftime("%H:%M"),
                    "end": candle.bucket_end.strftime("%H:%M"),
                    "st_color": st10_color,
                    "htf_color": htf_color if self.htf_active else "OFF",
                    "required_color": needed,
                    "match": is_match,
                    "remaining": remaining
                })

                if is_match:
                    # FIRST VALID COMPLETED-CANDLE CONFIRMATION!
                    self.seq_id += 1
                    # IMMEDIATE is reserved for confirmation at the signal event itself;
                    # any confirmation on a later 10M candle (C1-C4) is DELAYED.
                    exec_type = "DELAYED"
                    confirmation_time = candle.bucket_end  # Close time of confirming 10M candle

                    evt = StrategySignalEvent(
                        event_id=f"EVT_{self.seq_id:06d}",
                        signal_id=sig_id,
                        signal_direction=pending.raw_evt.signal_direction,
                        signal_time=pending.raw_evt.signal_time,
                        confirmation_time=confirmation_time,
                        execution_time=confirmation_time,
                        execution_type=exec_type,
                        signal_open=pending.raw_evt.signal_open,
                        signal_high=pending.raw_evt.signal_high,
                        signal_low=pending.raw_evt.signal_low,
                        signal_close=pending.raw_evt.signal_close,
                        supertrend_color=st10_color,
                        supertrend_value=st_res.st_value,
                        confirmation_candle_start=candle.bucket_start,
                        confirmation_candle_end=candle.bucket_end,
                        decision="EXECUTED",
                        rejection_reason="",
                        status="CONFIRMED",
                        htf_supertrend_color=htf_color,
                        htf_timeframe_min=htf_tf,
                        confirmation_candles=pending.window_count
                    )
                    emitted_events.append(evt)
                    self.alt_filter.on_signal_confirmed(pending.raw_evt.signal_direction)
                    logger.info("[STRATEGY CONFIRMED C%d] Signal=%s ConfTime=%s ST10=%s HTF=%s",
                                pending.window_count, evt.signal_direction, confirmation_time.strftime("%H:%M"),
                                st10_color, htf_color if self.htf_active else "OFF")
                elif self.htf_active and htf_color == opposite and pending.htf_color_at_creation != opposite:
                    # HTF turned against the pending signal mid-window -> immediate reject
                    self.seq_id += 1
                    self.alt_filter.on_signal_rejected()
                    rej_evt = StrategySignalEvent(
                        event_id=f"EVT_{self.seq_id:06d}",
                        signal_id=sig_id,
                        signal_direction=pending.raw_evt.signal_direction,
                        signal_time=pending.raw_evt.signal_time,
                        confirmation_time=candle.bucket_end,
                        execution_time=candle.bucket_end,
                        execution_type="NONE",
                        signal_open=pending.raw_evt.signal_open,
                        signal_high=pending.raw_evt.signal_high,
                        signal_low=pending.raw_evt.signal_low,
                        signal_close=pending.raw_evt.signal_close,
                        supertrend_color=st10_color,
                        supertrend_value=st_res.st_value,
                        confirmation_candle_start=candle.bucket_start,
                        confirmation_candle_end=candle.bucket_end,
                        decision="REJECTED",
                        rejection_reason=R_HTF_CHANGED,
                        status="REJECTED",
                        htf_supertrend_color=htf_color,
                        htf_timeframe_min=htf_tf,
                        confirmation_candles=pending.window_count
                    )
                    emitted_events.append(rej_evt)
                    logger.info("[STRATEGY REJECTED HTF_TREND_CHANGED] Signal=%s at %s HTF=%s",
                                pending.raw_evt.signal_direction, candle.bucket_end.strftime("%H:%M"), htf_color)
                elif pending.window_count >= self.config.confirm_window_candles:
                    # REJECTED AFTER 4 CANDLES WITH NO ST ALIGNMENT
                    timeout_reason = _timeout_reason(
                        self.htf_active, pending.htf_ready, pending.htf_ever_aligned,
                        pending.ltf_ever_matched, pending.mixed_seen)
                    self.seq_id += 1
                    self.alt_filter.on_signal_rejected()
                    rej_evt = StrategySignalEvent(
                        event_id=f"EVT_{self.seq_id:06d}",
                        signal_id=sig_id,
                        signal_direction=pending.raw_evt.signal_direction,
                        signal_time=pending.raw_evt.signal_time,
                        confirmation_time=candle.bucket_end,
                        execution_time=candle.bucket_end,
                        execution_type="NONE",
                        signal_open=pending.raw_evt.signal_open,
                        signal_high=pending.raw_evt.signal_high,
                        signal_low=pending.raw_evt.signal_low,
                        signal_close=pending.raw_evt.signal_close,
                        supertrend_color=st10_color,
                        supertrend_value=st_res.st_value,
                        confirmation_candle_start=candle.bucket_start,
                        confirmation_candle_end=candle.bucket_end,
                        decision="REJECTED",
                        rejection_reason=timeout_reason,
                        status="REJECTED",
                        htf_supertrend_color=htf_color,
                        htf_timeframe_min=htf_tf,
                        confirmation_candles=pending.window_count
                    )
                    emitted_events.append(rej_evt)
                    logger.info("[STRATEGY REJECTED C4] Signal=%s ConfTime=%s Window expired",
                                pending.raw_evt.signal_direction, candle.bucket_end.strftime("%H:%M"))
                else:
                    remaining_pending.append(pending)

            self.pending_signals = remaining_pending
            return emitted_events

    def finalize(self, end_time: datetime) -> List[StrategySignalEvent]:
        """
        Emits UNCONFIRMED events for signals still pending at the end of an
        evaluation period. They are reported, never silently dropped.
        """
        with self._lock:
            out: List[StrategySignalEvent] = []
            for pending in self.pending_signals:
                self.seq_id += 1
                sig_id = f"NIFTY_20M_{pending.raw_evt.signal_direction}_{pending.raw_evt.signal_time.strftime('%Y%m%d%H%M')}"
                out.append(StrategySignalEvent(
                    event_id=f"EVT_{self.seq_id:06d}",
                    signal_id=sig_id,
                    signal_direction=pending.raw_evt.signal_direction,
                    signal_time=pending.raw_evt.signal_time,
                    confirmation_time=end_time,
                    execution_time=end_time,
                    execution_type="NONE",
                    signal_open=pending.raw_evt.signal_open,
                    signal_high=pending.raw_evt.signal_high,
                    signal_low=pending.raw_evt.signal_low,
                    signal_close=pending.raw_evt.signal_close,
                    supertrend_color=NA,
                    supertrend_value=0.0,
                    confirmation_candle_start=pending.signal_open_time,
                    confirmation_candle_end=end_time,
                    decision="UNCONFIRMED",
                    rejection_reason=f"Pending at period end after {pending.window_count} window candles",
                    status="UNCONFIRMED",
                    htf_supertrend_color=self._latest_htf_color() if self.htf_active else "",
                    htf_timeframe_min=self.config.htf_timeframe_min or 0,
                    confirmation_candles=pending.window_count
                ))
                logger.info("[STRATEGY UNCONFIRMED AT PERIOD END] Signal=%s SigTime=%s after %d window candles",
                            pending.raw_evt.signal_direction,
                            pending.raw_evt.signal_time.strftime("%H:%M"), pending.window_count)
            self.pending_signals.clear()
            return out

    def _calc_next_20m_open(self, ts: datetime) -> datetime:
        """Finds next 20M candle boundary open timestamp after ts."""
        for c20 in self.c20_history:
            if c20.bucket_start > ts:
                return c20.bucket_start
        minutes_past = ts.minute % 20
        delta = 20 - minutes_past if minutes_past != 0 else 20
        return ts.replace(second=0, microsecond=0) + timedelta(minutes=delta)

# ---------------------------------------------------------------------------
# HISTORICAL BACKTEST ADAPTER (USES EFFICIENT EXTERNAL ENGINE BUCKETS)
# ---------------------------------------------------------------------------
def load_1m_data(path: Path, timezone: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Date", "Time", "open", "high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    ts = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%d-%m-%Y %H:%M",
        errors="raise",
    )
    out = df.assign(timestamp=ts).set_index("timestamp")[["open", "high", "low", "close"]].astype(float).sort_index()
    if out.index.tz is None:
        out.index = out.index.tz_localize(timezone)
    else:
        out.index = out.index.tz_convert(timezone)
    return out

def build_system(config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Historical backtest adapter using StrategyEngine and nifty_resample_engine bucket rules.
    Deterministic event ordering at equal completion timestamps: HTF -> 20M -> 10M.
    """
    from nifty_resample_engine import build_candles, load_stitched_1m

    p = Path(config.input_csv)
    if p.suffix == ".parquet":
        df_1m = load_stitched_1m(p)
    else:
        df_1m = load_1m_data(p, config.timezone)

    c10_df = build_candles(df_1m, 10)
    c20_df = build_candles(df_1m, 20)
    chtf_df = build_candles(df_1m, config.htf_timeframe_min) if config.htf_timeframe_min else None

    engine = StrategyEngine(config)
    all_events: List[StrategySignalEvent] = []

    # Interleave candle completion events chronologically (priority: HTF=0, 20M=1, 10M=2)
    events_timeline: List[Tuple[datetime, int, str, CandleData]] = []
    for ts, r in c10_df.iterrows():
        events_timeline.append((r["bucket_end"], 2, "10M",
                                CandleData(ts, r["bucket_end"], r["open"], r["high"], r["low"], r["close"])))
    for ts, r in c20_df.iterrows():
        events_timeline.append((r["bucket_end"], 1, "20M",
                                CandleData(ts, r["bucket_end"], r["open"], r["high"], r["low"], r["close"])))
    if chtf_df is not None:
        for ts, r in chtf_df.iterrows():
            events_timeline.append((r["bucket_end"], 0, "HTF",
                                    CandleData(ts, r["bucket_end"], r["open"], r["high"], r["low"], r["close"])))

    events_timeline.sort(key=lambda x: (x[0], x[1]))

    for comp_time, prio, timeframe, candle in events_timeline:
        if timeframe == "HTF":
            engine.process_htf_candle(candle)
        elif timeframe == "20M":
            all_events.extend(engine.process_20m_candle(candle))
        else:
            all_events.extend(engine.process_10m_candle(candle))

    # report any signals still pending at the end of the evaluation period
    if events_timeline:
        all_events.extend(engine.finalize(events_timeline[-1][0]))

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
            "is_alternating_valid": (evt.rejection_reason != R_SAME_SIDE),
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
            "st10_color": evt.supertrend_color,
            "htf_color": evt.htf_supertrend_color,
            "htf_timeframe_min": evt.htf_timeframe_min,
            "confirmation_candles": evt.confirmation_candles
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
    if cfg.input_csv.exists():
        raw_sheet, conf_sheet = build_system(cfg)
        save_output(raw_sheet, conf_sheet, cfg.output_excel)
        print(f"Saved: {cfg.output_excel}")
        print(f"Raw signals: {len(raw_sheet)}")
        if not conf_sheet.empty:
            print(
                f"Executed: {(conf_sheet['decision'] == 'EXECUTED').sum()} | "
                f"Rejected: {(conf_sheet['decision'] == 'REJECTED').sum()}"
            )
        else:
            print("Executed: 0 | Rejected: 0")
    else:
        print(f"Input file {cfg.input_csv} not found. Strategy engine is live-ready.")

# ---------------------------------------------------------------------------
# UNIT TESTS
# ---------------------------------------------------------------------------
class TestStrategyEngine(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        start_dt = datetime(2026, 8, 18, 9, 15)
        times = [start_dt + timedelta(minutes=i) for i in range(375)]

        closes = 24000 + np.cumsum(np.random.randn(375) * 5)
        highs = closes + np.random.rand(375) * 10
        lows = closes - np.random.rand(375) * 10
        opens = (highs + lows) / 2.0

        self.df_1m = pd.DataFrame({
            'open': opens, 'high': highs, 'low': lows, 'close': closes
        }, index=times)

    def test_incremental_supertrend(self):
        from nifty_resample_engine import align_session_bucket
        self.df_1m['b10'] = [align_session_bucket(t, 10) for t in self.df_1m.index]
        c10_df = self.df_1m.groupby('b10').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'})

        inc_st = IncrementalSupertrend(10, 3.0)
        results = []
        for ts, r in c10_df.iterrows():
            c = CandleData(ts, ts + timedelta(minutes=10), r['open'], r['high'], r['low'], r['close'])
            res = inc_st.update(c)
            results.append(res)

        self.assertEqual(len(results), len(c10_df))
        self.assertTrue(any(r.st_color in ("GREEN", "RED") for r in results[10:]))

    def test_strategy_engine_pipeline(self):
        from nifty_resample_engine import align_session_bucket
        self.df_1m['b10'] = [align_session_bucket(t, 10) for t in self.df_1m.index]
        self.df_1m['b20'] = [align_session_bucket(t, 20) for t in self.df_1m.index]

        c10_df = self.df_1m.groupby('b10').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'})
        c20_df = self.df_1m.groupby('b20').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'})

        engine = StrategyEngine()
        all_events = []

        events_timeline = []
        for ts, r in c10_df.iterrows():
            c10_data = CandleData(ts, ts + timedelta(minutes=10), r['open'], r['high'], r['low'], r['close'])
            events_timeline.append((ts + timedelta(minutes=10), "10M", c10_data))

        for ts, r in c20_df.iterrows():
            c20_data = CandleData(ts, ts + timedelta(minutes=20), r['open'], r['high'], r['low'], r['close'])
            events_timeline.append((ts + timedelta(minutes=20), "20M", c20_data))

        events_timeline.sort(key=lambda x: (x[0], 0 if x[1] == "20M" else 1))

        for comp_time, timeframe, candle in events_timeline:
            if timeframe == "20M":
                evts = engine.process_20m_candle(candle)
            else:
                evts = engine.process_10m_candle(candle)
            all_events.extend(evts)

        self.assertTrue(isinstance(all_events, list))

if __name__ == "__main__":
    unittest.main()
