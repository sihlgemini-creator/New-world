"""Single authoritative multi-timeframe signal engine, used by BOTH the
baseline and the optimizer. Ports signal_generator.py's logic to arbitrary
HTF/entry timeframes with recalculated indicators.

Conventions preserved from the baseline (see its docstring):
  - Candle labels are OPEN times; usable only after close (label + tf).
  - HTF filter: state of the most recent VALID completed HTF candle
    (RSI > RSI-MA -> bullish, RSI < RSI-MA -> bearish, equality -> neither).
    FAIL-CLOSED: an HTF candle with missing/invalid indicators or an
    unexplained IN-DAY gap (expected-step predecessor missing) forces both
    states False until a later valid candle re-confirms. Cross-day gaps are
    fine. NO RSI>50 condition, NO cross requirement for persistence.
  - Entry rule "direction": fire on the FIRST completed entry-TF candle
    already in the filter's direction. "cross": prev <= MA & cur > MA (and
    mirror), prev = immediately preceding EXPECTED valid entry candle.
  - As-of alignment strictly backward-looking: HTF candle close must be
    strictly BEFORE the entry candle close (allow_equal=True permits <=).
  - Strict alternation over full history (one signal at a time);
    equivalent to emitting exactly at changes of the raw side.
"""
import numpy as np
import pandas as pd


def htf_filter_states(htf_rsi, htf_ma, htf_valid, labels, step_minutes):
    """Fail-closed HTF directional states. Returns (bull, bear) bool arrays.

    State on each candle = that candle's raw direction if valid, else False;
    an unexplained in-day gap before the candle also invalidates. Mirrors
    signal_generator.run_hourly_filter exactly. `labels` may be a datetime64
    array/Series; gap detection is done on int64 ns (same-day = same date)."""
    r = np.asarray(htf_rsi, dtype=np.float64)
    m = np.asarray(htf_ma, dtype=np.float64)
    lab = np.asarray(pd.to_datetime(labels).values, dtype="datetime64[ns]")
    lab_ns = lab.astype(np.int64)
    day_ns = 24 * 3600 * 10**9
    step_ns = int(step_minutes) * 60 * 10**9
    n = len(r)
    bull = np.zeros(n, dtype=bool)
    bear = np.zeros(n, dtype=bool)
    valid = (np.asarray(htf_valid, dtype=bool) & np.isfinite(r) & np.isfinite(m))
    for i in range(n):
        gap = False
        if i > 0:
            same_day = (lab_ns[i] // day_ns) == (lab_ns[i - 1] // day_ns)
            gap = same_day and (lab_ns[i] - lab_ns[i - 1] != step_ns)
        if gap or not valid[i]:
            bull[i] = bear[i] = False
        else:
            bull[i] = r[i] > m[i]
            bear[i] = r[i] < m[i]
    return bull, bear


def _side_array(etf_rsi, etf_ma, etf_valid, prev_ok, entry_rule):
    """Raw entry side per entry candle: 1=BUY-side trigger, -1=SELL-side, 0=none."""
    cur_ok = etf_valid & etf_rsi.notna() & etf_ma.notna()
    side = np.zeros(len(etf_rsi), dtype=np.int8)
    if entry_rule == "direction":
        side[cur_ok & (etf_rsi > etf_ma)] = 1
        side[cur_ok & (etf_rsi < etf_ma)] = -1
    elif entry_rule == "cross":
        prev_rsi = etf_rsi.shift(1).where(prev_ok)
        prev_ma = etf_ma.shift(1).where(prev_ok)
        up = cur_ok & prev_rsi.notna() & (prev_rsi <= prev_ma) & (etf_rsi > etf_ma)
        dn = cur_ok & prev_rsi.notna() & (prev_rsi >= prev_ma) & (etf_rsi < etf_ma)
        side[up] = 1
        side[dn] = -1
    else:
        raise ValueError(f"unknown entry_rule {entry_rule!r}")
    return side


def generate_signals(etf_df, htf_df, etf_rsi, etf_ma, entry_rule="direction",
                     allow_equal=False, start=None, end=None):
    """Returns a signal DataFrame: one row per emitted (alternation-enforced)
    signal with signal_ts (= firing entry candle's close; trade executes at
    the next candle's open), side ('BUY'/'SELL'), price (firing candle close),
    and audit columns. Signals strictly alternate; full-history state, no
    reset at `start` (window only trims output, matching baseline)."""
    step = int(etf_df["tf_minutes"].iloc[0])
    labels = etf_df["Datetime"]
    prev_ok = _prev_ok(etf_df, step)
    side = _side_array(etf_rsi, etf_ma, etf_df["ohlc_valid"], prev_ok, entry_rule)

    htf_close = htf_df["candle_close_ts"]
    key = etf_df["candle_close_ts"]
    if allow_equal:
        key = key + pd.Timedelta(nanoseconds=1)  # <= : shift keys so exact match merges
    # backward as-of: attach latest HTF candle whose close is < (or <=) entry close
    htf_pos = np.searchsorted(htf_close.values, key.values, side="left") - 1
    has_h = htf_pos >= 0

    hb = htf_df["htf_bull"].values
    hr = htf_df["htf_bear"].values
    p = np.clip(htf_pos, 0, len(hb) - 1)
    raw = np.where((side == 1) & has_h & hb[p], 1,
                   np.where((side == -1) & has_h & hr[p], -1, 0))

    # Strict alternation == the baseline's sequential loop: scan candidate
    # (raw != 0) candles in order, emit when the side differs from the last
    # EMITTED side (initially none). That is exactly "first candle of each
    # run of equal sides" in the candidate sequence — runs separated by
    # no-signal gaps still suppress a repeat of the same side (fail-closed).
    cand = np.nonzero(raw != 0)[0]
    cs = raw[cand]
    emit = np.ones(len(cand), dtype=bool)
    if len(cand) > 1:
        emit[1:] = cs[1:] != cs[:-1]
    sig_idx = cand[emit]
    if start is not None or end is not None:
        ts = etf_df["candle_close_ts"].values[sig_idx]
        keep = np.ones(len(sig_idx), dtype=bool)
        if start is not None:
            keep &= ts >= pd.Timestamp(start).value
        if end is not None:
            keep &= ts < pd.Timestamp(end).value
        sig_idx = sig_idx[keep]

    sig = pd.DataFrame({
        "signal_ts": etf_df["candle_close_ts"].values[sig_idx],
        "side": np.where(raw[sig_idx] == 1, "BUY", "SELL"),
        "price": etf_df["Close"].values[sig_idx],
        "etf_label": etf_df["Datetime"].values[sig_idx],
    })
    return sig


def _prev_ok(etf_df, step):
    from .timeframe_resampler import prev_continuous_flag
    cont = prev_continuous_flag(etf_df["Datetime"], step).values
    prev_valid = etf_df["ohlc_valid"].shift(1, fill_value=False).astype(bool).values
    return cont & prev_valid


def build_signal_frame(etf_df, htf_df, etf_rsi, etf_ma, entry_rule="direction",
                       allow_equal=False, start=None, end=None):
    """Full helper: computes HTF fail-closed states on htf_df (adds
    htf_bull/htf_bear columns) then returns the signal DataFrame."""
    bull, bear = htf_filter_states(htf_df["RSI"], htf_df["RSI_MA"],
                                   htf_df["ohlc_valid"].values,
                                   htf_df["Datetime"],
                                   int(htf_df["tf_minutes"].iloc[0]))
    htf_df = htf_df.copy()
    htf_df["htf_bull"], htf_df["htf_bear"] = bull, bear
    sig = generate_signals(etf_df, htf_df, etf_rsi, etf_ma, entry_rule,
                           allow_equal, start, end)
    return sig, htf_df
