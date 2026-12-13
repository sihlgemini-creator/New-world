"""RSI Strategy 2 — 15-minute trend filter + 3-minute entry/exit.

Pure closed-candle state machine. The caller feeds fully closed candles only;
the strategy never sees a running candle.

Position states: FLAT / LONG / SHORT. No duplicate entries, no auto-reversal
unless allow_reversal is enabled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Position(Enum):
    FLAT = "FLAT"
    LONG = "LONG"
    SHORT = "SHORT"


class Signal(Enum):
    NONE = "NONE"
    LONG_ENTRY = "LONG_ENTRY"
    LONG_EXIT = "LONG_EXIT"
    SHORT_ENTRY = "SHORT_ENTRY"
    SHORT_EXIT = "SHORT_EXIT"


@dataclass
class StrategyConfig:
    trend_rsi_length: int = 9        # 15m RSI length
    entry_rsi_length: int = 14       # 3m RSI length (platform default)
    trend_long_threshold: float = 50.0   # 15m RSI > 50 -> long bias
    trend_short_threshold: float = 50.0  # 15m RSI < 50 -> short bias
    long_entry_threshold: float = 55.0   # 3m RSI > 55 -> long entry
    short_entry_threshold: float = 45.0  # 3m RSI < 45 -> short entry
    long_exit_threshold: float = 50.0    # 3m RSI < 50 -> long exit
    short_exit_threshold: float = 50.0   # 3m RSI > 50 -> short exit
    allow_reversal: bool = False
    alternate_directions: bool = False  # after LONG only SHORT next, and vice versa


@dataclass
class CandleDecision:
    """Result of evaluating one fully closed 3m candle."""
    signal: Signal
    reason: str
    position_before: Position
    position_after: Position
    long_trend_ok: bool
    short_trend_ok: bool
    long_entry_ok: bool
    short_entry_ok: bool
    long_exit_ok: bool
    short_exit_ok: bool


@dataclass
class RSI2Strategy:
    config: StrategyConfig = field(default_factory=StrategyConfig)
    position: Position = Position.FLAT
    # Direction of the last closed trade; with alternate_directions on, the
    # next entry must be the opposite side.
    last_closed: Optional[Position] = None

    def on_3m_close(self, rsi_3m: Optional[float], rsi_15m: Optional[float]) -> CandleDecision:
        """Evaluate one fully closed 3m candle.

        `rsi_3m`  — RSI(entry_rsi_length) of THIS closed 3m candle.
        `rsi_15m` — RSI(trend_rsi_length) of the latest 15m candle that was
                    fully closed at or before this 3m candle's close time.
                    Must be provided by the caller's alignment layer; None if
                    no 15m candle has closed yet.
        """
        cfg = self.config
        before = self.position

        long_trend_ok = rsi_15m is not None and rsi_15m > cfg.trend_long_threshold
        short_trend_ok = rsi_15m is not None and rsi_15m < cfg.trend_short_threshold
        long_entry_ok = rsi_3m is not None and rsi_3m > cfg.long_entry_threshold
        short_entry_ok = rsi_3m is not None and rsi_3m < cfg.short_entry_threshold
        long_exit_ok = rsi_3m is not None and rsi_3m < cfg.long_exit_threshold
        short_exit_ok = rsi_3m is not None and rsi_3m > cfg.short_exit_threshold

        signal = Signal.NONE
        reason = ""

        if before is Position.LONG:
            if long_exit_ok:
                signal = Signal.LONG_EXIT
                self.position = Position.FLAT
                self.last_closed = Position.LONG
                reason = (
                    f"LONG exit: 3m RSI {rsi_3m:.2f} < {cfg.long_exit_threshold} "
                    f"(RSI_EXIT_BELOW_50)"
                )
                if cfg.allow_reversal and short_trend_ok and short_entry_ok:
                    signal = Signal.SHORT_ENTRY
                    self.position = Position.SHORT
                    reason += "; reversal enabled -> SHORT entry"
            else:
                reason = (
                    f"Holding LONG: 3m RSI {rsi_3m:.2f} >= {cfg.long_exit_threshold}, "
                    "no exit"
                )
        elif before is Position.SHORT:
            if short_exit_ok:
                signal = Signal.SHORT_EXIT
                self.position = Position.FLAT
                self.last_closed = Position.SHORT
                reason = (
                    f"SHORT exit: 3m RSI {rsi_3m:.2f} > {cfg.short_exit_threshold} "
                    f"(RSI_EXIT_ABOVE_50)"
                )
                if cfg.allow_reversal and long_trend_ok and long_entry_ok:
                    signal = Signal.LONG_ENTRY
                    self.position = Position.LONG
                    reason += "; reversal enabled -> LONG entry"
            else:
                reason = (
                    f"Holding SHORT: 3m RSI {rsi_3m:.2f} <= {cfg.short_exit_threshold}, "
                    "no exit"
                )
        else:  # FLAT
            if rsi_15m is None or rsi_3m is None:
                if rsi_15m is None:
                    reason = "FLAT: no confirmed 15m candle yet, trend filter unavailable"
                else:
                    reason = "FLAT: 3m RSI not available (warm-up)"
            else:
                long_allowed = True
                short_allowed = True
                if cfg.alternate_directions and self.last_closed is not None:
                    long_allowed = self.last_closed is Position.SHORT
                    short_allowed = self.last_closed is Position.LONG
                if long_allowed and long_trend_ok and long_entry_ok:
                    signal = Signal.LONG_ENTRY
                    self.position = Position.LONG
                    reason = (
                        f"LONG entry: 15m RSI {rsi_15m:.2f} > {cfg.trend_long_threshold} "
                        f"and 3m RSI {rsi_3m:.2f} > {cfg.long_entry_threshold}"
                    )
                elif short_allowed and short_trend_ok and short_entry_ok:
                    signal = Signal.SHORT_ENTRY
                    self.position = Position.SHORT
                    reason = (
                        f"SHORT entry: 15m RSI {rsi_15m:.2f} < {cfg.trend_short_threshold} "
                        f"and 3m RSI {rsi_3m:.2f} < {cfg.short_entry_threshold}"
                    )
                else:
                    parts = []
                    parts.append(
                        f"15m RSI {rsi_15m:.2f}: "
                        f"long bias {'ON' if long_trend_ok else 'off'}, "
                        f"short bias {'ON' if short_trend_ok else 'off'}"
                    )
                    parts.append(
                        f"3m RSI {rsi_3m:.2f}: "
                        f"long entry {'met' if long_entry_ok else 'not met'}, "
                        f"short entry {'met' if short_entry_ok else 'not met'}"
                    )
                    if not long_allowed:
                        parts.append("long blocked (alternation: next entry must be SHORT)")
                    if not short_allowed:
                        parts.append("short blocked (alternation: next entry must be LONG)")
                    reason = "FLAT: no entry — " + "; ".join(parts)

        return CandleDecision(
            signal=signal,
            reason=reason,
            position_before=before,
            position_after=self.position,
            long_trend_ok=long_trend_ok,
            short_trend_ok=short_trend_ok,
            long_entry_ok=long_entry_ok,
            short_entry_ok=short_entry_ok,
            long_exit_ok=long_exit_ok,
            short_exit_ok=short_exit_ok,
        )
