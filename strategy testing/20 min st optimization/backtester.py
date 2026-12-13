#!/usr/bin/env python3
"""
backtester.py

Fast array-based backtester for the 20M FVG + dual-timeframe Supertrend strategy.

Replicates StrategyEngine semantics EXACTLY:
- 20M FVG detection (3-candle SMC rule) - computed once, parameter-independent.
- Alternating BUY/SELL filter with pending-refresh and raw-signal reset.
- Immediate confirmation at signal open when the latest COMPLETED 10M candle
  (strictly before the 20M boundary, matching the engine's 20M-before-10M tie
  ordering) is aligned.
- Pending window of the next 4 completed 10M candles (bucket_end strictly
  after signal_open_time).
- Two-timeframe filter: 10M dual-Supertrend AND higher-timeframe dual-Supertrend
  must both agree. HTF color uses only the latest fully completed HTF candle
  (no look-ahead; HTF candles completing exactly at a signal/confirmation
  timestamp are available, matching deterministic HTF-first tie ordering).

Deterministic event ordering at equal completion timestamps:
    HTF candle  ->  20M candle  ->  10M candle

Only signal statistics are produced. The strategy has no exit/stop-loss logic,
so no P&L, win-rate or drawdown figures are invented here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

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
# PRECOMPUTED, PARAMETER-INDEPENDENT MARKET DATA
# ---------------------------------------------------------------------------
@dataclass
class MarketData:
    c10_start: np.ndarray      # datetime64[ns]
    c10_end: np.ndarray
    c10_close: np.ndarray
    c20_start: np.ndarray
    c20_end: np.ndarray
    c20_open: np.ndarray
    c20_high: np.ndarray
    c20_low: np.ndarray
    c20_close: np.ndarray
    htf_end: np.ndarray        # empty when baseline
    fvg_i20: np.ndarray        # index into c20 arrays (signal candle)
    fvg_dir: np.ndarray        # +1 BUY / -1 SELL
    idx10_before_fvg: np.ndarray        # last 10M row with end < fvg open time
    idx10_at_or_after_fvg: np.ndarray   # first 10M row with end >= fvg open time
    idx_htf_at_fvg: np.ndarray          # last HTF row with end <= fvg open time
    idx_htf_at_c10: np.ndarray          # last HTF row with end <= each 10M end


def detect_fvg_events(c20: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """3-candle SMC FVG on 20M candles, identical to IncrementalFVG."""
    h = c20["high"].to_numpy()
    l = c20["low"].to_numpy()
    c = c20["close"].to_numpy()
    idxs, dirs = [], []
    for i in range(2, len(c20)):
        if (l[i] > h[i - 2]) and (c[i - 1] > h[i - 2]):
            idxs.append(i)
            dirs.append(1)
        elif (h[i] < l[i - 2]) and (c[i - 1] < l[i - 2]):
            idxs.append(i)
            dirs.append(-1)
    return np.array(idxs, dtype=np.int64), np.array(dirs, dtype=np.int8)


def build_market_data(c10: pd.DataFrame, c20: pd.DataFrame,
                      htf: Optional[pd.DataFrame]) -> MarketData:
    c10_end = c10["bucket_end"].to_numpy()
    c20_end = c20["bucket_end"].to_numpy()
    htf_end = htf["bucket_end"].to_numpy() if htf is not None else np.array([], dtype="datetime64[ns]")

    fvg_i20, fvg_dir = detect_fvg_events(c20)
    fvg_open_time = c20_end[fvg_i20]

    idx10_before = np.searchsorted(c10_end, fvg_open_time, side="left") - 1
    idx10_after = np.searchsorted(c10_end, fvg_open_time, side="left")
    if len(htf_end):
        idx_htf_fvg = np.searchsorted(htf_end, fvg_open_time, side="right") - 1
        idx_htf_c10 = np.searchsorted(htf_end, c10_end, side="right") - 1
    else:
        idx_htf_fvg = np.full(len(fvg_i20), -1, dtype=np.int64)
        idx_htf_c10 = np.full(len(c10), -1, dtype=np.int64)

    return MarketData(
        c10_start=c10.index.to_numpy(),
        c10_end=c10_end,
        c10_close=c10["close"].to_numpy(),
        c20_start=c20.index.to_numpy(),
        c20_end=c20_end,
        c20_open=c20["open"].to_numpy(),
        c20_high=c20["high"].to_numpy(),
        c20_low=c20["low"].to_numpy(),
        c20_close=c20["close"].to_numpy(),
        htf_end=htf_end,
        fvg_i20=fvg_i20,
        fvg_dir=fvg_dir,
        idx10_before_fvg=idx10_before.astype(np.int64),
        idx10_at_or_after_fvg=idx10_after.astype(np.int64),
        idx_htf_at_fvg=idx_htf_fvg.astype(np.int64),
        idx_htf_at_c10=idx_htf_c10.astype(np.int64),
    )


# ---------------------------------------------------------------------------
# SIMULATION
# ---------------------------------------------------------------------------
@dataclass
class SimConfig:
    st10_dirs: np.ndarray            # per-10M-candle direction: +1/-1/0
    htf_dirs: Optional[np.ndarray]   # per-HTF-candle direction, None = baseline
    confirm_window: int = 4
    wait_for_alignment: bool = True
    collect_events: bool = False


def _timeout_reason(htf_active: bool, htf_ready: bool, htf_ever_aligned: bool,
                    ltf_ever_matched: bool, mixed_seen: bool) -> str:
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


def run_simulation(md: MarketData, cfg: SimConfig,
                   t0: np.datetime64, t1: np.datetime64) -> Dict:
    """Runs the strategy over [t0, t1) with fresh state."""
    htf_active = cfg.htf_dirs is not None
    st10 = cfg.st10_dirs
    htf = cfg.htf_dirs
    W = cfg.confirm_window
    n10 = len(md.c10_end)

    events: List[Dict] = []
    audit: List[Dict] = []

    raw_buy = raw_sell = 0
    conf_buy = conf_sell = 0
    superseded = 0
    pending_open = 0
    rej_reasons: Dict[str, int] = {}
    confirm_wc_hist: Dict[int, int] = {}  # window-candle index of first confirmation
    delays: List[float] = []

    last_kept = 0
    pending = None

    def emit(evt: Dict):
        if cfg.collect_events:
            events.append(evt)

    def do_confirm(side, i20, when, st_c, htf_c, wc, entry_price):
        nonlocal conf_buy, conf_sell, pending, last_kept
        if side == 1:
            conf_buy += 1
        else:
            conf_sell += 1
        delays.append(float((when - md.c20_end[i20]) / np.timedelta64(1, "m")))
        confirm_wc_hist[wc] = confirm_wc_hist.get(wc, 0) + 1
        last_kept = side
        # IMMEDIATE = confirmed at the signal event itself (wc=0);
        # any confirmation on a later window candle (C1-C4) is DELAYED.
        emit(dict(signal_time=md.c20_start[i20], signal_direction="BUY" if side == 1 else "SELL",
                  decision="EXECUTED", execution_type="IMMEDIATE" if wc == 0 else "DELAYED",
                  confirmation_time=when, execution_time=when, rejection_reason="",
                  signal_open=md.c20_open[i20], signal_high=md.c20_high[i20],
                  signal_low=md.c20_low[i20], signal_close=md.c20_close[i20],
                  st10_color=st_c, htf_color=htf_c, confirmation_candles=wc,
                  entry_time=when, entry_price=float(entry_price)))
        if cfg.collect_events and pending is not None:
            for row in pending["audit_rows"]:
                row["outcome"] = "CONFIRMED"
            audit.extend(pending["audit_rows"])
        pending = None

    def do_supersede(old, side_new, when, st_c, htf_c):
        """Record a pending signal replaced by a newer FVG - never silently dropped."""
        nonlocal superseded, pending
        superseded += 1
        i20o = old["i20"]
        emit(dict(signal_time=md.c20_start[i20o],
                  signal_direction="BUY" if old["side"] == 1 else "SELL",
                  decision="SUPERSEDED", execution_type="NONE",
                  confirmation_time=when, execution_time=when,
                  rejection_reason=f"Superseded by newer {'BUY' if side_new == 1 else 'SELL'} FVG signal",
                  signal_open=md.c20_open[i20o], signal_high=md.c20_high[i20o],
                  signal_low=md.c20_low[i20o], signal_close=md.c20_close[i20o],
                  st10_color=st_c, htf_color=htf_c, confirmation_candles=old["wc"]))
        if cfg.collect_events:
            for row in old["audit_rows"]:
                row["outcome"] = "SUPERSEDED"
            audit.extend(old["audit_rows"])
        pending = None

    def do_reject(reason, side, i20, when, st_c, htf_c, wc):
        nonlocal pending
        rej_reasons[reason] = rej_reasons.get(reason, 0) + 1
        emit(dict(signal_time=md.c20_start[i20], signal_direction="BUY" if side == 1 else "SELL",
                  decision="REJECTED", execution_type="NONE",
                  confirmation_time=when, execution_time=when, rejection_reason=reason,
                  signal_open=md.c20_open[i20], signal_high=md.c20_high[i20],
                  signal_low=md.c20_low[i20], signal_close=md.c20_close[i20],
                  st10_color=st_c, htf_color=htf_c, confirmation_candles=wc))
        if cfg.collect_events and pending is not None:
            for row in pending["audit_rows"]:
                row["outcome"] = f"REJECTED:{reason}"
            audit.extend(pending["audit_rows"])
        pending = None

    def step_pending(j):
        """Advance the pending signal by one completed 10M candle (index j)."""
        side = pending["side"]
        pending["wc"] += 1
        wc = pending["wc"]
        st_c = int(st10[j])
        if htf_active:
            hi = md.idx_htf_at_c10[j]
            htf_c = int(htf[hi]) if hi >= 0 else 0
            if hi >= 0 and htf_c != 0:
                pending["htf_ready"] = True
            if htf_c == side:
                pending["htf_ever_aligned"] = True
            if htf_c == 0:
                pending["mixed_seen"] = True
        else:
            htf_c = side
        if st_c == side:
            pending["ltf_ever_matched"] = True
        if st_c == 0:
            pending["mixed_seen"] = True

        matched = (st_c == side and htf_c == side)
        if cfg.collect_events:
            pending["audit_rows"].append(dict(
                signal_time=md.c20_start[pending["i20"]],
                signal_direction="BUY" if side == 1 else "SELL",
                candle_num=f"C{wc}", c10_end=md.c10_end[j],
                st10_color=st_c, htf_color=htf_c if htf_active else "OFF",
                required=side, match=matched, outcome="PENDING"))

        if matched:
            do_confirm(side, pending["i20"], md.c10_end[j], st_c, htf_c, wc, md.c10_close[j])
        elif htf_active and htf_c == -side and pending["htf_at_creation"] != -side:
            do_reject(R_HTF_CHANGED, side, pending["i20"], md.c10_end[j], st_c, htf_c, wc)
        elif wc >= W:
            reason = _timeout_reason(htf_active, pending["htf_ready"],
                                     pending["htf_ever_aligned"],
                                     pending["ltf_ever_matched"],
                                     pending["mixed_seen"])
            do_reject(reason, side, pending["i20"], md.c10_end[j], st_c, htf_c, wc)

    c10_ptr = int(np.searchsorted(md.c10_end, t0, side="right"))
    fvg_positions = np.flatnonzero((md.c20_end[md.fvg_i20] >= t0) & (md.c20_end[md.fvg_i20] < t1))

    for fp in fvg_positions:
        i20 = int(md.fvg_i20[fp])
        side = int(md.fvg_dir[fp])
        T20 = md.c20_end[i20]
        if side == 1:
            raw_buy += 1
        else:
            raw_sell += 1

        # resolve pending with all 10M candles completing strictly before T20
        while c10_ptr < n10 and md.c10_end[c10_ptr] < T20:
            if pending is not None and md.c10_end[c10_ptr] > pending["open_time"]:
                step_pending(c10_ptr)
            c10_ptr += 1

        # --- alternating filter (identical to AlternatingSignalFilterEngine) ---
        if pending is not None and side == pending["side"]:
            pass  # refresh: the new event supersedes the old pending below
        elif last_kept == side and pending is None:
            rej_reasons[R_SAME_SIDE] = rej_reasons.get(R_SAME_SIDE, 0) + 1
            emit(dict(signal_time=md.c20_start[i20], signal_direction="BUY" if side == 1 else "SELL",
                      decision="REJECTED", execution_type="NONE",
                      confirmation_time=T20, execution_time=T20, rejection_reason=R_SAME_SIDE,
                      signal_open=md.c20_open[i20], signal_high=md.c20_high[i20],
                      signal_low=md.c20_low[i20], signal_close=md.c20_close[i20],
                      st10_color=0, htf_color=0, confirmation_candles=0))
            continue
        last_kept = side

        # --- immediate check: latest completed 10M strictly before T20 ---
        j0 = int(md.idx10_before_fvg[fp])
        st_now = int(st10[j0]) if j0 >= 0 else 0
        if htf_active:
            hi0 = int(md.idx_htf_at_fvg[fp])
            htf_now = int(htf[hi0]) if hi0 >= 0 else 0
            htf_ready_now = hi0 >= 0 and htf_now != 0
        else:
            htf_now = side
            htf_ready_now = True

        # a new valid FVG supersedes any existing pending signal - recorded, never dropped
        if pending is not None:
            do_supersede(pending, side, T20, st_now, htf_now if htf_active else 0)

        if st_now == side and htf_now == side:
            do_confirm(side, i20, T20, st_now, htf_now, 0, md.c20_close[i20])
        elif htf_active and htf_now == -side:
            # HTF direction opposite at creation: reject immediately (no invalid pending)
            do_reject(R_HTF_OPPOSITE, side, i20, T20, st_now, htf_now, 0)
        elif not cfg.wait_for_alignment:
            if htf_active and not htf_ready_now:
                reason = R_HTF_NOT_READY
            elif htf_active and htf_now == -side:
                reason = R_HTF_OPPOSITE
            elif st_now == 0 or (htf_active and htf_now == 0):
                reason = R_MIXED
            else:
                reason = R_LTF_OPPOSITE
            do_reject(reason, side, i20, T20, st_now, htf_now, 0)
        elif W == 0:
            # zero-candle window: immediate confirmation only, else EXPIRED at once
            do_reject(R_BASELINE_TIMEOUT, side, i20, T20, st_now, htf_now, 0)
        else:
            pending = dict(side=side, i20=i20, open_time=T20, wc=0,
                           htf_at_creation=htf_now,
                           htf_ready=htf_ready_now,
                           htf_ever_aligned=(htf_now == side),
                           ltf_ever_matched=(st_now == side),
                           mixed_seen=(st_now == 0 or (htf_active and htf_now == 0)),
                           audit_rows=[dict(
                               signal_time=md.c20_start[i20],
                               signal_direction="BUY" if side == 1 else "SELL",
                               candle_num="CREATED", c10_end=T20,
                               st10_color=st_now, htf_color=htf_now if htf_active else "OFF",
                               required=side, match=False, outcome="PENDING")] if cfg.collect_events else [])

    # --- resolve trailing pending after the last FVG of the period ---
    while pending is not None and c10_ptr < n10 and md.c10_end[c10_ptr] < t1:
        if md.c10_end[c10_ptr] > pending["open_time"]:
            step_pending(c10_ptr)
        c10_ptr += 1
    if pending is not None:
        # report signals still pending at period end - never silently dropped
        pending_open = 1
        i20p = pending["i20"]
        emit(dict(signal_time=md.c20_start[i20p],
                  signal_direction="BUY" if pending["side"] == 1 else "SELL",
                  decision="UNCONFIRMED", execution_type="NONE",
                  confirmation_time=t1, execution_time=t1,
                  rejection_reason=f"Pending at period end after {pending['wc']} window candles",
                  signal_open=md.c20_open[i20p], signal_high=md.c20_high[i20p],
                  signal_low=md.c20_low[i20p], signal_close=md.c20_close[i20p],
                  st10_color=0, htf_color=0, confirmation_candles=pending["wc"]))
        if cfg.collect_events:
            for row in pending["audit_rows"]:
                row["outcome"] = "OPEN_AT_PERIOD_END"
            audit.extend(pending["audit_rows"])

    conf_total = conf_buy + conf_sell
    same_side = rej_reasons.get(R_SAME_SIDE, 0)
    decided = conf_total + sum(v for k, v in rej_reasons.items() if k != R_SAME_SIDE)
    days = md.c20_end[(md.c20_end >= t0) & (md.c20_end < t1)].astype("datetime64[D]")
    n_days = max(1, len(np.unique(days)))

    return dict(
        raw_buy=raw_buy, raw_sell=raw_sell, raw_total=raw_buy + raw_sell,
        confirmed_buy=conf_buy, confirmed_sell=conf_sell, confirmed_total=conf_total,
        rejected_total=sum(rej_reasons.values()),
        rejected_same_side=same_side,
        rejected_decided=decided - conf_total,
        confirmation_pct=100.0 * conf_total / decided if decided else 0.0,
        buy_conf_pct=100.0 * conf_buy / raw_buy if raw_buy else 0.0,
        sell_conf_pct=100.0 * conf_sell / raw_sell if raw_sell else 0.0,
        avg_signals_per_day=conf_total / n_days,
        n_days=n_days,
        avg_delay_min=float(np.mean(delays)) if delays else 0.0,
        avg_wait_candles=(float(sum(w * n for w, n in confirm_wc_hist.items()) / conf_total)
                          if conf_total else 0.0),
        median_wait_candles=(float(np.median([w for w, n in confirm_wc_hist.items()
                                              for _ in range(n)])) if conf_total else 0.0),
        confirm_wc_hist=confirm_wc_hist,
        superseded=superseded,
        pending_open=pending_open,
        rejection_reasons=rej_reasons,
        events=events,
        pending_audit=audit,
    )
