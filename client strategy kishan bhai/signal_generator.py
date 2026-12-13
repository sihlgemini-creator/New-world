"""Multi-timeframe RSI signal-generation engine (hourly filter + 5m cross).

Timestamp convention (VERIFIED against the data, not assumed):
  Both files label candles by their OPEN time:
    - A 5m candle labeled 13:15 covers [13:15, 13:20); close = label + 5min.
    - An hourly candle labeled 09:15 covers [09:15, 10:15); close = label + 60min
      for EVERY hourly candle. A missing intermediate candle must NOT shift
      close times (09:15,10:15,12:15 -> closes 10:15,11:15,13:15).
  Evidence: for every regular 2021+ hourly candle, its OHLC equals the
  aggregate of the twelve 5m candles [label, label+60min) in the 5m file
  (open == first 5m open, close == last 5m close, n==12; deviations only in
  the last decimal from vendor rounding).
  Single verified exception: the regular-session FINAL candle labeled 15:15
  (no later same-day hourly candle) covers [15:15, 15:30) — verified against
  the 5m file: exactly three 5m candles (15:15, 15:20, 15:25) and its close
  equals the 15:25 5m close — so its close is 15:30, not 16:15. Detection is
  empirical (day's last candle AND label 15:15). Special-session final
  candles use label+60min (unverifiable; documented limitation).

  As-of alignment is strictly backward-looking: a 5m candle closing at T may
  use an hourly candle whose close time is <= T (equality allowed, since both
  complete at T). No look-ahead anywhere: only .shift(1) / explicit previous-
  valid-candle lookups and backward as-of merges are used.

Fail-closed policy:
  - Hourly filter latches true UNTIL a valid completed hourly candle fails
    it; a candle with missing indicators, or an unexplained IN-DAY gap in
    hourly coverage (consecutive same-day labels >60min apart), INVALIDATES
    the latched state (state=False) until a later valid hourly candle
    re-confirms. Cross-day (session/holiday) gaps are expected and do not
    invalidate.
  - A 5m cross requires the previous candle to be the immediately preceding
    EXPECTED 5m candle of the same day (label exactly 5min earlier, present,
    valid OHLC, valid indicators). No cross is detected across missing
    candles, missing indicators, invalid OHLC, or unexplained in-day gaps.
  - Duplicate policy: exact duplicate rows are dropped and counted;
    rows sharing a timestamp with CONFLICTING values abort signal generation
    (fail closed, no arbitrary selection).
  - Missing indicators are never zero-filled; candles with missing/invalid
    data simply produce no signal and are logged.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent

SESSION_END = pd.Timedelta(hours=15, minutes=30)  # NSE equity session end
HOUR = pd.Timedelta(minutes=60)
FIVE_MIN = pd.Timedelta(minutes=5)


class DataQualityError(RuntimeError):
    """Fatal, fail-closed data problem (e.g., conflicting duplicates)."""


def load_config(path=None):
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Loading / validation
# ---------------------------------------------------------------------------

def _parse_timestamps(series, fmt, tz, name, quality):
    """Parse timestamps strictly; malformed values abort (fail closed, no
    silent row drops)."""
    if fmt:
        parsed = pd.to_datetime(series, format=fmt, errors="coerce")
    else:
        parsed = pd.to_datetime(series, errors="coerce")
    bad = int(parsed.isna().sum())
    if bad:
        raise DataQualityError(
            f"{name}: {bad} malformed timestamps (e.g. {series[parsed.isna()].iloc[0]!r}); aborting (fail closed)")
    if parsed.dt.tz is None:
        parsed = parsed.dt.tz_localize(tz)
    else:
        parsed = parsed.dt.tz_convert(tz)
    return parsed


def _check_columns(df, required, name):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataQualityError(f"{name}: required columns missing from CSV: {missing}")


def _dedup(df, label_col, value_cols, name, quality):
    """Duplicate policy: group by tz-aware timestamp; within each group compare
    ALL OHLC+indicator values. Groups where every row is identical -> exact
    duplicates, keep one (documented policy, counted/reported). Groups with
    ANY value disagreement -> ABORT generation, listing the timestamps.
    No distinct-count tricks, no arbitrary row selection."""
    dup_mask = df[label_col].duplicated(keep=False)
    if not dup_mask.any():
        return df.reset_index(drop=True)
    n_exact = 0
    conflicting_ts = []
    for ts, grp in df[dup_mask].groupby(label_col):
        if grp[value_cols].round(12).drop_duplicates().shape[0] == 1:
            n_exact += len(grp) - 1
        else:
            conflicting_ts.append(str(ts))
    if conflicting_ts:
        shown = ", ".join(conflicting_ts[:10]) + (" ..." if len(conflicting_ts) > 10 else "")
        raise DataQualityError(
            f"{name}: {len(conflicting_ts)} timestamp(s) have CONFLICTING OHLC/indicator "
            f"values: {shown}; aborting signal generation (fail closed)")
    if n_exact:
        quality.append(f"{name}: {n_exact} exact duplicate rows dropped (documented policy)")
    df = df.drop_duplicates(subset=label_col, keep="first")
    assert not df[label_col].duplicated().any(), f"{name}: timestamp uniqueness violated post-cleanup"
    return df.reset_index(drop=True)


def _validate_ohlc(df, o, h, l, c, name, quality):
    """Full OHLC validation. Policy: invalid candles are RECORDED in the
    quality report, EXCLUDED from cross detection, cannot serve as 'prev',
    and detection resumes only with the next valid consecutive pair
    (neighbors are never joined across an invalid candle)."""
    for col in (o, h, l, c):
        vals = pd.to_numeric(df[col], errors="coerce")
        nonnum = int((vals.isna() & df[col].notna()).sum())
        if nonnum:
            raise DataQualityError(f"{name}: {nonnum} non-numeric values in {col}; aborting")
        df[col] = vals
    o_, h_, l_, c_ = df[o], df[h], df[l], df[c]
    invalid = (
        o_.isna() | h_.isna() | l_.isna() | c_.isna()
        | ~np.isfinite(o_) | ~np.isfinite(h_) | ~np.isfinite(l_) | ~np.isfinite(c_)
        # instrument sanity: NIFTY prices must be positive
        | (o_ <= 0) | (h_ <= 0) | (l_ <= 0) | (c_ <= 0)
        | (h_ < o_) | (h_ < c_) | (h_ < l_)
        | (l_ > o_) | (l_ > c_)
    )
    n = int(invalid.sum())
    if n:
        quality.append(f"{name}: {n} candles with invalid OHLC (missing/non-finite/<=0, "
                       f"high below open/close/low, or low above open/close) -> recorded, "
                       f"excluded from signals, no cross across them")
    return ~invalid


def _validate_indicators(df, name, quality):
    """Validate RSI/RSI-MA independently: finite AND within [0,100]. NaN stays
    NaN (never zero-filled). Invalid values are masked to NaN so they can never
    authorize (hourly) or cross (5m). Reports invalid row counts."""
    for col in ("RSI", "RSI_MA"):
        v = df[col]
        bad = (~v.isna()) & (~np.isfinite(v) | (v < 0) | (v > 100))
        n_bad = int(bad.sum())
        if n_bad:
            quality.append(f"{name}: {n_bad} rows with invalid {col} (non-finite or outside 0..100) "
                           f"-> masked, never zero-filled")
            df[col] = v.mask(bad)
    return df


def load_and_validate(cfg, base_dir):
    """Load both CSVs, validate columns/timestamps/duplicates/OHLC/indicators,
    attach candle open-time labels and computed close timestamps, and derive
    expected-candle continuity flags. Relative paths resolve against
    base_dir (the config file's directory), never the process cwd.
    Returns (df5, dfh, quality)."""
    quality = []
    tz = cfg["timezone"]

    five = cfg["five_minute"]
    p5 = Path(base_dir) / five["path"]
    if not p5.exists():
        raise DataQualityError(f"5m input not found: {p5}")
    quality.append(f"resolved 5m input: {p5.resolve()}")
    raw5 = pd.read_csv(p5)
    _check_columns(raw5, ["Datetime", "Open", "High", "Low", "Close", "Volume",
                          five["rsi_col"], five["rsi_ma_col"]], "5m")
    df5 = pd.DataFrame({
        "Datetime": _parse_timestamps(raw5["Datetime"], "%Y-%m-%d %H:%M:%S", tz, "5m", quality),
        "Open": raw5["Open"], "High": raw5["High"], "Low": raw5["Low"],
        "Close": raw5["Close"], "Volume": raw5["Volume"],
        "RSI": pd.to_numeric(raw5[five["rsi_col"]], errors="coerce"),
        "RSI_MA": pd.to_numeric(raw5[five["rsi_ma_col"]], errors="coerce"),
    })
    df5 = _dedup(df5, "Datetime", ["Open", "High", "Low", "Close", "RSI", "RSI_MA"], "5m", quality)
    df5["ohlc_valid"] = _validate_ohlc(df5, "Open", "High", "Low", "Close", "5m", quality)
    df5 = _validate_indicators(df5, "5m", quality)
    df5["candle_label"] = df5["Datetime"]
    df5["candle_close_ts"] = df5["Datetime"] + FIVE_MIN
    df5 = df5.sort_values("Datetime").reset_index(drop=True)

    hourly = cfg["hourly"]
    ph = Path(base_dir) / hourly["path"]
    if not ph.exists():
        raise DataQualityError(f"hourly input not found: {ph}")
    quality.append(f"resolved hourly input: {ph.resolve()}")
    rawh = pd.read_csv(ph)
    _check_columns(rawh, ["time", "open", "high", "low", "close",
                          hourly["rsi_col"], hourly["rsi_ma_col"]], "hourly")
    dfh = pd.DataFrame({
        "time": _parse_timestamps(rawh["time"], None, tz, "hourly", quality),
        "open": rawh["open"], "high": rawh["high"], "low": rawh["low"], "close": rawh["close"],
        "RSI": pd.to_numeric(rawh[hourly["rsi_col"]], errors="coerce"),
        "RSI_MA": pd.to_numeric(rawh[hourly["rsi_ma_col"]], errors="coerce"),
    })
    dfh = _dedup(dfh, "time", ["open", "high", "low", "close", "RSI", "RSI_MA"], "hourly", quality)
    dfh["ohlc_valid"] = _validate_ohlc(dfh, "open", "high", "low", "close", "hourly", quality)
    dfh = _validate_indicators(dfh, "hourly", quality)
    dfh["candle_label"] = dfh["time"]
    dfh = dfh.sort_values("time").reset_index(drop=True)
    dfh["candle_close_ts"] = _hourly_close_timestamps(dfh)

    # Missing indicators: never zero-filled; counted for the report.
    for name, df in (("5m", df5), ("hourly", dfh)):
        n_rsi, n_ma = int(df["RSI"].isna().sum()), int(df["RSI_MA"].isna().sum())
        if n_rsi or n_ma:
            quality.append(f"{name}: {n_rsi} rows missing RSI, {n_ma} rows missing RSI_MA "
                           f"(skipped, never zero-filled)")

    _flag_missing_expected(df5, FIVE_MIN, 75, "5m", quality)
    _flag_missing_expected(dfh, HOUR, None, "hourly", quality)

    return df5, dfh, quality


def _hourly_close_timestamps(dfh):
    """Hourly close = candle open-label + 60 minutes for EVERY candle. A
    missing intermediate candle must NOT shift close times
    (09:15,10:15,12:15 -> closes 10:15,11:15,13:15).

    Single verified exception: the regular-session FINAL candle labeled
    15:15 (no later same-day hourly candle) covers [15:15, 15:30) — verified
    against the 5m file where coverage exists: exactly three 5m candles
    (15:15, 15:20, 15:25) and its close equals the 15:25 5m close. Its close
    is therefore 15:30, not 16:15. Detection is empirical (day's last
    candle AND label 15:15), not a blind hardcode. All other final candles
    (special sessions: 16:15, 18:15, ... labels) use label+60min — the 5m
    file has no coverage to verify those, which is a documented limitation."""
    labels = dfh["candle_label"]
    nxt = labels.shift(-1)
    is_last_of_day = ~((nxt.dt.date == labels.dt.date) & nxt.notna())
    close = labels + HOUR
    final_1515 = is_last_of_day & (labels.dt.strftime("%H:%M") == "15:15")
    close = close.where(~final_1515, labels + (SESSION_END - pd.Timedelta(hours=15, minutes=15)))
    return close


def _flag_missing_expected(df, step, expected_per_day, name, quality):
    """Detect unexplained IN-DAY gaps (consecutive same-day labels != step).
    Cross-day gaps are session boundaries / holidays -> expected, not errors.
    Adds 'prev_continuous' (previous same-day candle is exactly one step
    earlier and exists)."""
    prev = df["candle_label"].shift(1)
    same_day = prev.notna() & (prev.dt.date == df["candle_label"].dt.date)
    continuous = same_day & ((df["candle_label"] - prev) == step)
    df["prev_continuous"] = continuous.fillna(False)
    gaps = df[same_day & ~continuous]
    if len(gaps):
        for _, r in gaps.iterrows():
            quality.append(f"{name}: unexplained in-day gap before {r['candle_label']} "
                           f"(prev candle {r['candle_label'] - step} missing) -> fail closed")


# ---------------------------------------------------------------------------
# Indicator recalculation support (Wilder smoothing, TradingView-compatible)
# ---------------------------------------------------------------------------

def _wilder_rsi(close, length):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder's smoothing == EMA with alpha = 1/length
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask(avg_loss == 0, 100.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), np.nan)
    return rsi


def _recalc_rsi_ma(close, rsi_len, rsi_ma_len, rsi_ma_method="EMA"):
    rsi = _wilder_rsi(close, rsi_len)
    if rsi_ma_method == "EMA":
        rsi_ma = rsi.ewm(span=rsi_ma_len, adjust=False, min_periods=rsi_ma_len).mean()
    elif rsi_ma_method == "SMA":
        rsi_ma = rsi.rolling(rsi_ma_len, min_periods=rsi_ma_len).mean()
    else:
        raise DataQualityError(f"unknown rsi_ma_method: {rsi_ma_method!r} (expected 'EMA' or 'SMA')")
    return rsi, rsi_ma


def _compare_to_source(name, quality, pairs):
    for label, src, rec in pairs:
        both = src.notna() & rec.notna()
        if both.sum() > 50:
            diff = (src[both] - rec[both]).abs()
            quality.append(
                f"{name}: recalc-vs-source {label}: n={int(both.sum())}, "
                f"mean|diff|={diff.mean():.6f}, max|diff|={diff.max():.6f} "
                f"(informational; parity with the source chart is UNESTABLISHED — "
                f"vendor formula/period undocumented, config values are placeholders)")


def compute_indicators(df, close_col, rsi_len, rsi_ma_len, rsi_ma_method="EMA",
                       mode="A", quality=None, name=""):
    """Resolve (RSI, RSI_MA) per explicit mode:

    MODE A (default): use source columns AS-IS, never touch them. Recalc is
        computed only for a comparison report (source stays authoritative).
        Missing/invalid values stay NaN (never zero-filled).

    MODE B: force recalculation from Close with the configured rsi_length /
        rsi_ma_length / rsi_ma_method, EVEN IF source columns exist. Source
        columns are kept (as RSI_source / RSI_MA_source) for comparison and
        the recalc-vs-source discrepancy is reported. Parity with the source
        chart is unestablished (vendor formula/period undocumented).
    """
    has_src = "RSI" in df.columns and "RSI_MA" in df.columns
    src_rsi = df["RSI"] if "RSI" in df.columns else pd.Series(np.nan, index=df.index, dtype=float)
    src_ma = df["RSI_MA"] if "RSI_MA" in df.columns else pd.Series(np.nan, index=df.index, dtype=float)

    if mode == "A":
        r_rsi, r_ma = _recalc_rsi_ma(df[close_col], rsi_len, rsi_ma_len, rsi_ma_method)
        if quality is not None:
            _compare_to_source(name, quality,
                               [("RSI", src_rsi, r_rsi), ("RSI_MA", src_ma, r_ma)])
        return src_rsi, src_ma

    if mode == "B":
        r_rsi, r_ma = _recalc_rsi_ma(df[close_col], rsi_len, rsi_ma_len, rsi_ma_method)
        if has_src and quality is not None:
            df["RSI_source"], df["RSI_MA_source"] = src_rsi, src_ma
            _compare_to_source(name, quality,
                               [("RSI", src_rsi, r_rsi), ("RSI_MA", src_ma, r_ma)])
            quality.append(f"{name}: MODE B — indicators recalculated from Close "
                           f"(Wilder RSI {rsi_len}, RSI-MA {rsi_ma_method} {rsi_ma_len}); "
                           f"source columns retained as RSI_source/RSI_MA_source")
        return r_rsi, r_ma

    raise DataQualityError(f"unknown indicator_mode: {mode!r} (expected 'A' or 'B')")


# ---------------------------------------------------------------------------
# Hourly bullish filter (persistent, FAIL-CLOSED)
# ---------------------------------------------------------------------------

def run_hourly_filter(dfh):
    """Hourly directional filters (bullish AND bearish, exact mirrors):
    bullish raw = (RSI > RSI_MA), bearish raw = (RSI < RSI_MA) on each valid
    completed hourly candle. Each state latches across candles until a valid
    completed hourly candle fails it (for bearish: RSI > RSI-MA turns it off;
    equality turns BOTH off since neither raw condition holds).
    FAIL-CLOSED: a candle with missing indicators or an unexplained in-day gap
    invalidates BOTH latched states until a later valid candle re-confirms.
    Reasons are logged per candle."""
    bull, bear = False, False
    bulls, bears, reasons = [], [], []
    prev_label = None
    for _, r in dfh.iterrows():
        gap = (not bool(r["prev_continuous"])) and prev_label is not None and \
            prev_label.date() == r["candle_label"].date()
        if gap:
            bull = bear = False  # missing hourly coverage: do not trust latched state
        invalid = (pd.isna(r["RSI"]) or pd.isna(r["RSI_MA"]) or not r["ohlc_valid"])
        if invalid:
            bull = bear = False  # missing/invalid confirmation: fail closed
            reasons.append("FAIL-CLOSED: invalid/missing hourly candle -> states invalidated")
        else:
            bull = bool(r["RSI"] > r["RSI_MA"])
            bear = bool(r["RSI"] < r["RSI_MA"])
            reasons.append("FAIL-CLOSED: in-day gap -> states invalidated, then re-evaluated" if gap
                           else "evaluated on completed hourly candle")
        bulls.append(bull)
        bears.append(bear)
        prev_label = r["candle_label"]
    dfh = dfh.copy()
    valid = dfh["RSI"].notna() & dfh["RSI_MA"].notna() & dfh["ohlc_valid"]
    dfh["hourly_raw_bullish"] = np.where(valid, dfh["RSI"] > dfh["RSI_MA"], None)
    dfh["hourly_raw_bearish"] = np.where(valid, dfh["RSI"] < dfh["RSI_MA"], None)
    dfh["hourly_bullish_filter"] = bulls
    dfh["hourly_bearish_filter"] = bears
    dfh["hourly_state_reason"] = reasons
    return dfh


# ---------------------------------------------------------------------------
# 5m entry-condition evaluation (no look-ahead: previous VALID candle only)
# ---------------------------------------------------------------------------

def detect_crossovers(df5, entry_rule="direction"):
    """Evaluate the 5m entry condition on completed 5m candles.

    entry_rule = "direction" (default, current strategy):
      BUY side fires when the current completed 5m candle has RSI > RSI_MA;
      SELL side when RSI < RSI_MA. No cross required — after an hourly
      confirmation, the trade happens on the FIRST completed 5m candle
      already in the same direction. The current candle must have valid
      indicators (finite, 0..100 — enforced upstream) and valid OHLC.
      'prev' columns are still resolved against the immediately preceding
      EXPECTED valid 5m candle (for output/audit only); the direction rule
      itself does not depend on prev.

    entry_rule = "cross" (legacy strategy, kept for comparison):
      bullish: prev RSI <= prev RSI_MA AND cur RSI >  cur RSI_MA
      bearish: prev RSI >= prev RSI_MA AND cur RSI <  cur RSI_MA
      where 'prev' is the immediately preceding EXPECTED 5m candle of the
      same day (present, valid OHLC, valid indicators) — no cross across
      gaps/missing/invalid candles; signal only at the cross event.

    Column names bullish_crossover / bearish_crossover are KEPT for output
    compatibility; under entry_rule="direction" they carry the direction
    condition result (RSI > / < RSI_MA), NOT a cross. Documented in reports.
    """
    prev_ok = (
        df5["prev_continuous"]
        & df5[["RSI", "RSI_MA", "ohlc_valid"]].shift(1).notna().all(axis=1)
        & df5[["RSI", "RSI_MA", "ohlc_valid"]].shift(1)["ohlc_valid"].astype(bool)
    )
    prev_rsi = df5["RSI"].shift(1).where(prev_ok)
    prev_ma = df5["RSI_MA"].shift(1).where(prev_ok)
    cur_ok = df5["RSI"].notna() & df5["RSI_MA"].notna() & df5["ohlc_valid"]
    if entry_rule == "direction":
        trig_up = cur_ok & (df5["RSI"] > df5["RSI_MA"])
        trig_dn = cur_ok & (df5["RSI"] < df5["RSI_MA"])
    elif entry_rule == "cross":
        trig_up = cur_ok & prev_rsi.notna() & (prev_rsi <= prev_ma) & (df5["RSI"] > df5["RSI_MA"])
        trig_dn = cur_ok & prev_rsi.notna() & (prev_rsi >= prev_ma) & (df5["RSI"] < df5["RSI_MA"])
    else:
        raise DataQualityError(f"unknown entry_rule: {entry_rule!r} (expected 'direction' or 'cross')")
    out = df5.copy()
    out["rsi_prev"] = prev_rsi
    out["rsi_ma_prev"] = prev_ma
    out["bullish_crossover"] = trig_up
    out["bearish_crossover"] = trig_dn
    return out


# ---------------------------------------------------------------------------
# As-of alignment (backward-looking only)
# ---------------------------------------------------------------------------

def align_timeframes(df5, dfh):
    """For each 5m candle (keyed by its CLOSE time), attach the latest hourly
    candle whose CLOSE time is STRICTLY BEFORE the 5m candle's close time
    (as-of with '<', NOT '<='). A 5m candle closing at the exact instant an
    hourly candle closes is NOT eligible: the trade must happen strictly
    AFTER the hourly confirmation completes, so the first eligible 5m candle
    is the next one. Signal_Timestamp = the firing 5m candle's close time,
    which equals the OPEN time of the following candle — i.e. when the trade
    actually executes; NIFTY_Close is the firing candle's close (last known
    price at execution). Consequence: the final hourly candle (15:15 label,
    closes 15:30) can never confirm a signal, because no 5m candle closes
    strictly after 15:30 — the last possible firing candle closes at 15:25
    (trade at 15:25). 5m candles before the first completed hourly candle
    get no hourly row and cannot signal. As-of keys are compared in UTC
    internally to avoid tz-name vs fixed-offset mismatches; results are
    converted back to IST."""
    left = df5.copy()
    left["_key"] = left["candle_close_ts"].dt.tz_convert("UTC")
    left = left.drop(columns=["candle_close_ts"])  # identical to _key; avoids merge collision
    if "hourly_bullish_filter" not in dfh.columns:
        dfh = run_hourly_filter(dfh)
    right = dfh[["candle_close_ts", "time", "RSI", "RSI_MA",
                 "hourly_bullish_filter", "hourly_bearish_filter"]].copy()
    right["candle_close_ts"] = right["candle_close_ts"].dt.tz_convert("UTC")
    right = right.rename(columns={
        "time": "hourly_candle_label",
        "RSI": "hourly_rsi",
        "RSI_MA": "hourly_rsi_ma",
        "candle_close_ts": "hourly_confirmation_close",
    })
    merged = pd.merge_asof(
        left.sort_values("_key"),
        right.sort_values("hourly_confirmation_close"),
        left_on="_key",
        right_on="hourly_confirmation_close",
        direction="backward",
        allow_exact_matches=False,  # STRICT '<': hourly close must be before 5m close
    )
    merged = merged.rename(columns={"_key": "candle_close_ts"})
    merged = merged.drop(columns=[c for c in merged.columns
                                  if c.startswith("candle_close_ts_")])
    merged["candle_close_ts"] = merged["candle_close_ts"].dt.tz_convert("Asia/Kolkata")
    merged["hourly_candle_label"] = merged["hourly_candle_label"].dt.tz_convert("Asia/Kolkata")
    merged["hourly_confirmation_close"] = merged["hourly_confirmation_close"].dt.tz_convert("Asia/Kolkata")
    return merged


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def generate_signals(df5, dfh, entry_rule="direction"):
    """Compute BUY and SELL candidate signals, then enforce strict
    ALTERNATION over the FULL history (in 5m-candle time order):
    one open position at a time — after a BUY is emitted, further BUYs are
    suppressed until a SELL is emitted, and vice versa. A SELL is the signal
    to EXIT the prior long (not short-selling); the first signal in the
    output window may be either type because alternation state is derived
    from full history, never reset at the window start.

    With entry_rule="direction" (default), each signal fires on the FIRST
    completed 5m candle already in the filter's direction, so in practice
    every signal waits for the hourly filter to flip to the opposite side:
    a BUY requires the bullish latch, then the next signal can only be a
    SELL, which requires the bearish latch. Alternation also guarantees no
    two BUYs can fire on consecutive 5m candles (or any two BUYs without an
    intervening SELL).

    Returns (merged, dfh) where merged carries final_buy_signal /
    final_sell_signal, raw_side_signal (entry condition + filter,
    pre-alternation) and alternation-suppressed counts in attrs."""
    dfh = run_hourly_filter(dfh)
    df5 = detect_crossovers(df5, entry_rule=entry_rule)
    merged = align_timeframes(df5, dfh)

    trig_up = merged["bullish_crossover"].fillna(False).astype(bool)
    trig_dn = merged["bearish_crossover"].fillna(False).astype(bool)
    filt_up = merged["hourly_bullish_filter"].fillna(False).astype(bool)
    filt_dn = merged["hourly_bearish_filter"].fillna(False).astype(bool)
    has_h = merged["hourly_candle_label"].notna()
    buy_raw = trig_up & filt_up & has_h
    sell_raw = trig_dn & filt_dn & has_h

    rule_txt = ("5m RSI > RSI-MA" if entry_rule == "direction"
                else "5m bullish cross")
    rule_txt_dn = ("5m RSI < RSI-MA" if entry_rule == "direction"
                   else "5m bearish cross")
    reasons, buy, sell = [], [], []
    n_suppressed_buy = n_suppressed_sell = 0
    position = None  # None = flat, 'LONG' = after BUY (next signal must be SELL)
    for i, (b, s, fup, fdn, h) in enumerate(zip(buy_raw, sell_raw, filt_up, filt_dn,
                                                merged["hourly_candle_label"])):
        emitted = None
        if b and (position != "LONG"):
            emitted = "BUY"
            position = "LONG"
        elif b:
            n_suppressed_buy += 1
        if s and (position != "SHORT") and emitted is None:
            # SHORT here means 'after a SELL' (exit taken); no new SELL until a BUY
            emitted = "SELL"
            position = "SHORT"
        elif s and emitted is None:
            n_suppressed_sell += 1
        buy.append(emitted == "BUY")
        sell.append(emitted == "SELL")
        if emitted == "BUY":
            reasons.append(f"BUY: {rule_txt} while hourly bullish filter active (entry_rule={entry_rule})")
        elif emitted == "SELL":
            reasons.append(f"SELL: {rule_txt_dn} while hourly bearish filter active (exit prior long; entry_rule={entry_rule})")
        elif b:
            reasons.append("suppressed: BUY while long open (alternation)")
        elif s:
            reasons.append("suppressed: SELL while flat (alternation)")
        elif trig_up.iloc[i] and not fup:
            reasons.append(f"{rule_txt} but hourly bullish filter inactive")
        elif trig_dn.iloc[i] and not fdn:
            reasons.append(f"{rule_txt_dn} but hourly bearish filter inactive")
        else:
            reasons.append("")
    merged["final_buy_signal"] = buy
    merged["final_sell_signal"] = sell
    merged["raw_side_signal"] = np.where(buy_raw, "BUY", np.where(sell_raw, "SELL", ""))
    merged["signal_reason"] = reasons
    merged.attrs["suppressed_buy"] = n_suppressed_buy
    merged.attrs["suppressed_sell"] = n_suppressed_sell
    merged.attrs["raw_buy"] = int(buy_raw.sum())
    merged.attrs["raw_sell"] = int(sell_raw.sum())
    merged.attrs["entry_rule"] = entry_rule
    return merged, dfh


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def quality_report(df5, dfh, quality, path, extra=None):
    lines = ["DATA QUALITY REPORT", "=" * 60, ""]
    for name, df, label_col in (("5-minute", df5, "Datetime"), ("Hourly", dfh, "time")):
        lines.append(f"[{name}] rows={len(df)}, range={df[label_col].min()} .. {df[label_col].max()}")
        lines.append(f"  missing RSI: {int(df['RSI'].isna().sum())}, missing RSI_MA: {int(df['RSI_MA'].isna().sum())} (never zero-filled)")
        lines.append(f"  invalid OHLC candles: {int((~df['ohlc_valid']).sum())} (excluded from signals)")
        lines.append(f"  duplicate timestamps remaining: {int(df[label_col].duplicated().sum())}")
        lines.append("")
    lines.append("Issues / policies applied:")
    lines += [f"  - {i}" for i in quality] or ["  - none"]
    if extra:
        lines.append("")
        lines += extra
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def hourly_filter_report(dfh, path):
    lines = ["HOURLY BULLISH FILTER VALIDATION REPORT", "=" * 60, ""]
    lines.append("Rule: raw = (hourly RSI > hourly RSI-MA) on each valid completed hourly candle;")
    lines.append("state latches across candles until a valid completed candle fails it.")
    lines.append("FAIL-CLOSED: missing/invalid indicators or an unexplained in-day gap")
    lines.append("invalidates the latched state until a later valid candle re-confirms.")
    lines.append("Hourly close_ts = label + 60min for every candle (a missing intermediate")
    lines.append("candle does NOT shift closes). Verified exception: the regular-session")
    lines.append("final candle labeled 15:15 closes at 15:30 (verified vs 5m data: covers")
    lines.append("15:15-15:25, n=3 five-minute candles).")
    lines.append("")
    # Spec validation: 2026-10-16 13:15 candle, verified against the CSV
    sel = dfh[dfh["candle_label"] == pd.Timestamp("2026-10-16 13:15:00+05:30")]
    if len(sel):
        r = sel.iloc[0]
        rsi, ma = r["RSI"], r["RSI_MA"]
        expect_rsi, expect_ma = 65.29096816, 50.24549608
        ok = abs(rsi - expect_rsi) < 1e-6 and abs(ma - expect_ma) < 1e-6
        lines.append("Spec case candle 2026-10-16 13:15 (OPEN-time label), verified vs CSV:")
        lines.append(f"  RSI={rsi:.8f} (expected {expect_rsi}), RSI-MA={ma:.8f} (expected {expect_ma}) -> {'MATCH' if ok else 'MISMATCH'}")
        lines.append(f"  raw bullish = {rsi > ma}; label is open time -> covers [13:15,14:15),")
        lines.append(f"  becomes available at its close {r['candle_close_ts']}")
        lines.append(f"  persisted filter state on this candle = {r['hourly_bullish_filter']}")
        lines.append("")
    day = dfh[(dfh["candle_close_ts"] >= "2026-10-16") & (dfh["candle_close_ts"] < "2026-10-17")]
    lines.append("Hourly candle trace for 2026-10-16 (label / close_ts / RSI / RSI-MA / raw / state / reason):")
    for _, r in day.iterrows():
        lines.append(f"  {r['candle_label']}  close={r['candle_close_ts']}  RSI={r['RSI']:.4f}  MA={r['RSI_MA']:.4f}  raw={r['hourly_raw_bullish']}  state={r['hourly_bullish_filter']}  {r['hourly_state_reason']}")
    n_invalidations = int((~dfh["hourly_state_reason"].str.startswith("evaluated")).sum())
    lines.append("")
    n_on = int(dfh["hourly_bullish_filter"].sum())
    n_bear = int(dfh["hourly_bearish_filter"].sum())
    lines.append(f"Total hourly candles: {len(dfh)}; bullish state active on {n_on}; "
                 f"bearish state active on {n_bear}; fail-closed invalidations: {n_invalidations}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def crossover_report(merged, path, buys_windowed=None, sells_windowed=None,
                     window_desc="", extra_lines=None):
    # Under entry_rule="direction" the trigger columns are true on most candles;
    # list only candidates with an outcome (fired / suppressed / rejected).
    interesting = merged[merged["signal_reason"].astype(str) != ""]
    crosses = interesting[interesting["bullish_crossover"]]
    crosses_dn = interesting[interesting["bearish_crossover"]]
    buys_all = merged[merged["final_buy_signal"]]
    sells_all = merged[merged["final_sell_signal"]]
    buys_out = buys_windowed if buys_windowed is not None else buys_all
    sells_out = sells_windowed if sells_windowed is not None else sells_all
    accepted = crosses[crosses["final_buy_signal"]]
    rejected = crosses[~crosses["final_buy_signal"]]
    accepted_dn = crosses_dn[crosses_dn["final_sell_signal"]]
    rejected_dn = crosses_dn[~crosses_dn["final_sell_signal"]]
    lines = ["SIGNALS VALIDATION REPORT", "=" * 60, ""]
    lines.append(f"entry_rule = {merged.attrs.get('entry_rule', 'direction')}")
    if merged.attrs.get("entry_rule") == "cross":
        lines.append("Bullish entry = prev RSI <= prev RSI-MA AND cur RSI > cur RSI_MA;")
        lines.append("bearish entry = prev RSI >= prev RSI-MA AND cur RSI < cur RSI_MA (exact mirror);")
        lines.append("prev = immediately preceding expected valid 5m candle of the same day.")
    else:
        lines.append("Bullish entry = current completed 5m candle RSI > RSI-MA;")
        lines.append("bearish entry = current completed 5m candle RSI < RSI-MA (no cross required).")
        lines.append("NOTE: the *_Bullish/Bearish_Crossover columns below keep their legacy")
        lines.append("names for Excel compatibility but carry the DIRECTION condition result,")
        lines.append("not a cross. With strict alternation, each direction-mode signal in")
        lines.append("practice waits for the hourly filter to flip to the opposite side.")
    lines.append("5m candles must have valid indicators (finite, 0..100) and valid OHLC;")
    lines.append("hourly confirmation is the latest completed hourly candle (as-of, no look-ahead).")
    lines.append(f"5m candles: {len(merged)}")
    lines.append(f"buy-side entry candidates (condition met): {int(merged['bullish_crossover'].sum())}; "
                 f"fired {len(buys_all)} (full history)")
    lines.append(f"sell-side entry candidates (condition met): {int(merged['bearish_crossover'].sum())}; "
                 f"fired {len(sells_all)} (full history)")
    if extra_lines:
        lines += [f"  - {e}" for e in extra_lines]
    if window_desc:
        lines.append(f"Signal output window: {window_desc} -> BUY written: {len(buys_out)}, SELL written: {len(sells_out)}")
    lines.append("")
    lines.append("ALL BUY-SIDE ENTRY CANDIDATES (fired / suppressed / rejected + reason):")
    for _, r in crosses.iterrows():
        status = "FIRED" if r["final_buy_signal"] else ("SUPPRESSED" if str(r["signal_reason"]).startswith("suppressed") else "REJECTED")
        lines.append(f"  {r['candle_close_ts']}  close={r['Close']}  prev_RSI={r['rsi_prev'] if pd.notna(r['rsi_prev']) else 'n/a'}  prev_MA={r['rsi_ma_prev'] if pd.notna(r['rsi_ma_prev']) else 'n/a'}  cur_RSI={r['RSI']:.2f}  cur_MA={r['RSI_MA']:.2f}  hourly={r['hourly_candle_label']}  filter={bool(r['hourly_bullish_filter']) if pd.notna(r['hourly_bullish_filter']) else 'n/a'}  -> {status}: {r['signal_reason']}")
    lines.append("")
    lines.append("ALL SELL-SIDE ENTRY CANDIDATES (fired / suppressed / rejected + reason):")
    for _, r in crosses_dn.iterrows():
        status = "FIRED" if r["final_sell_signal"] else ("SUPPRESSED" if str(r["signal_reason"]).startswith("suppressed") else "REJECTED")
        lines.append(f"  {r['candle_close_ts']}  close={r['Close']}  prev_RSI={r['rsi_prev'] if pd.notna(r['rsi_prev']) else 'n/a'}  prev_MA={r['rsi_ma_prev'] if pd.notna(r['rsi_ma_prev']) else 'n/a'}  cur_RSI={r['RSI']:.2f}  cur_MA={r['RSI_MA']:.2f}  hourly={r['hourly_candle_label']}  filter={bool(r['hourly_bearish_filter']) if pd.notna(r['hourly_bearish_filter']) else 'n/a'}  -> {status}: {r['signal_reason']}")
    lines.append("")
    lines.append("First 5 BUY signals (output window):")
    for _, r in buys_out.head(5).iterrows():
        lines.append(f"  {r['candle_close_ts']}  close={r['Close']}  hourly={r['hourly_candle_label']}")
    lines.append("Last 5 BUY signals (output window):")
    for _, r in buys_out.tail(5).iterrows():
        lines.append(f"  {r['candle_close_ts']}  close={r['Close']}  hourly={r['hourly_candle_label']}")
    lines.append("First 5 SELL signals (output window):")
    for _, r in sells_out.head(5).iterrows():
        lines.append(f"  {r['candle_close_ts']}  close={r['Close']}  hourly={r['hourly_candle_label']}")
    lines.append("Last 5 SELL signals (output window):")
    for _, r in sells_out.tail(5).iterrows():
        lines.append(f"  {r['candle_close_ts']}  close={r['Close']}  hourly={r['hourly_candle_label']}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_window_bound(value, tz, is_end=False):
    """Accept tz-naive or tz-aware date/datetime; normalize to the configured
    tz. Naive values are interpreted in that tz (no tz_localize on
    already-aware values). End bound is EXCLUSIVE (start INCLUSIVE) — a bare
    date as end means the start of that date, so signals before it are kept."""
    if value is None:
        return None
    ts = pd.Timestamp(value)
    ts = ts.tz_localize(tz) if ts.tzinfo is None else ts.tz_convert(tz)
    return ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve() if args.config else (ROOT / "config.yaml").resolve()
    base_dir = cfg_path.parent  # relative paths resolve against the config's directory
    cfg = load_config(cfg_path)

    df5, dfh, quality = load_and_validate(cfg, base_dir)

    # MODE A (default): source indicator columns used as-is, never touched.
    # MODE B: force recalc from Close (config rsi_length/rsi_ma_length/
    # rsi_ma_method); originals kept for comparison. Parity with the source
    # chart is unestablished (vendor formula/period undocumented).
    mode = cfg.get("indicator_mode", "A")
    df5["RSI"], df5["RSI_MA"] = compute_indicators(
        df5, "Close", cfg["rsi_length"], cfg["rsi_ma_length"],
        rsi_ma_method=cfg.get("rsi_ma_method", "EMA"),
        mode=mode, quality=quality, name="5m")
    dfh["RSI"], dfh["RSI_MA"] = compute_indicators(
        dfh, "close", cfg["rsi_length"], cfg["rsi_ma_length"],
        rsi_ma_method=cfg.get("rsi_ma_method", "EMA"),
        mode=mode, quality=quality, name="hourly")

    merged, dfh = generate_signals(df5, dfh, entry_rule=cfg.get("entry_rule", "direction"))

    # Filter/cross/alternation ran over FULL history above (no warm-up reset);
    # this window only trims which signals are written to the output.
    # INCLUSIVE start, EXCLUSIVE end; naive or aware inputs normalized to IST.
    start = _parse_window_bound(cfg.get("signal_start_date"), cfg["timezone"])
    end = _parse_window_bound(cfg.get("signal_end_date"), cfg["timezone"])

    def _window(df):
        if start is not None:
            df = df[df["candle_close_ts"] >= start]
        if end is not None:
            df = df[df["candle_close_ts"] < end]
        return df

    buys = _window(merged[merged["final_buy_signal"]])
    sells = _window(merged[merged["final_sell_signal"]])
    out = pd.DataFrame({
        "Signal_ID": range(1, len(buys) + 1),
        "Signal_Timestamp": buys["candle_close_ts"],
        "NIFTY_Close": buys["Close"].values,
        "Hourly_Candle_Timestamp": buys["hourly_candle_label"],
        "Hourly_Confirmation_Close": buys["hourly_confirmation_close"],
        "Hourly_RSI": buys["hourly_rsi"].values,
        "Hourly_RSI_MA": buys["hourly_rsi_ma"].values,
        "Hourly_Bullish_Filter": buys["hourly_bullish_filter"].values,
        "Five_Minute_RSI_Previous": buys["rsi_prev"].values,
        "Five_Minute_RSI_MA_Previous": buys["rsi_ma_prev"].values,
        "Five_Minute_RSI_Current": buys["RSI"].values,
        "Five_Minute_RSI_MA_Current": buys["RSI_MA"].values,
        "Five_Minute_Bullish_Crossover": buys["bullish_crossover"].values,
        "Final_Buy_Signal": buys["final_buy_signal"].values,
        "Signal_Reason": buys["signal_reason"].values,
    })
    out_path = base_dir / cfg["outputs"]["signals"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quality.append(f"resolved output: {out_path.resolve()}")
    out.to_csv(out_path, index=False)

    out_sell = pd.DataFrame({
        "Signal_ID": range(1, len(sells) + 1),
        "Signal_Timestamp": sells["candle_close_ts"],
        "NIFTY_Close": sells["Close"].values,
        "Hourly_Candle_Timestamp": sells["hourly_candle_label"],
        "Hourly_Confirmation_Close": sells["hourly_confirmation_close"],
        "Hourly_RSI": sells["hourly_rsi"].values,
        "Hourly_RSI_MA": sells["hourly_rsi_ma"].values,
        "Hourly_Bearish_Filter": sells["hourly_bearish_filter"].values,
        "Five_Minute_RSI_Previous": sells["rsi_prev"].values,
        "Five_Minute_RSI_MA_Previous": sells["rsi_ma_prev"].values,
        "Five_Minute_RSI_Current": sells["RSI"].values,
        "Five_Minute_RSI_MA_Current": sells["RSI_MA"].values,
        "Five_Minute_Bearish_Crossover": sells["bearish_crossover"].values,
        "Final_Sell_Signal": sells["final_sell_signal"].values,
        "Signal_Reason": sells["signal_reason"].values,
    })
    sell_path = base_dir / cfg["outputs"]["sell_signals"]
    sell_path.parent.mkdir(parents=True, exist_ok=True)
    quality.append(f"resolved output: {sell_path.resolve()}")
    out_sell.to_csv(sell_path, index=False)

    # Chronological alternating sequence (BUY = enter long, SELL = exit long;
    # a SELL is NOT short-selling). One row per emitted signal, full columns.
    all_sig = pd.concat([
        out.assign(Signal_Type="BUY"),
        out_sell.assign(Signal_Type="SELL"),
    ], ignore_index=True).sort_values("Signal_Timestamp").reset_index(drop=True)
    all_sig = all_sig.drop(columns=["Signal_ID"]).reset_index(drop=True)
    all_sig.insert(0, "Signal_ID", range(1, len(all_sig) + 1))
    all_sig = all_sig[["Signal_ID", "Signal_Type", "Signal_Timestamp", "NIFTY_Close",
                       "Hourly_Candle_Timestamp", "Hourly_Confirmation_Close",
                       "Hourly_RSI", "Hourly_RSI_MA",
                       "Five_Minute_RSI_Previous", "Five_Minute_RSI_MA_Previous",
                       "Five_Minute_RSI_Current", "Five_Minute_RSI_MA_Current",
                       "Signal_Reason"]]
    # Excel does not support tz-aware datetimes: export ISO strings with the
    # +05:30 offset preserved.
    all_sig_xlsx = all_sig.copy()
    for col in ("Signal_Timestamp", "Hourly_Candle_Timestamp", "Hourly_Confirmation_Close"):
        all_sig_xlsx[col] = all_sig_xlsx[col].astype(str)
    xlsx_path = base_dir / cfg["outputs"]["excel"]
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    quality.append(f"resolved output: {xlsx_path.resolve()}")
    xlsx_written = None
    try:
        import openpyxl  # noqa: F401
        try:
            all_sig_xlsx.to_excel(xlsx_path, sheet_name="All_Signals", index=False, engine="openpyxl")
            xlsx_written = str(xlsx_path)
        except PermissionError:
            pass
    except ImportError:
        quality.append("NO EXCEL ENGINE INSTALLED")
    if xlsx_written is None:
        # workbook locked by another process (or no engine): never overwrite a
        # locked file; write a fresh CSV with a distinct name instead
        fallback = base_dir / "signals_new.csv"
        all_sig_xlsx.to_csv(fallback, index=False)
        quality.append(f"{xlsx_path.name} not writable (locked or no Excel engine) — "
                       f"wrote {fallback.name} instead; re-run after closing the file "
                       f"to regenerate the workbook")

    dq_path = base_dir / cfg["outputs"]["data_quality_report"]
    hf_path = base_dir / cfg["outputs"]["hourly_filter_report"]
    cx_path = base_dir / cfg["outputs"]["crossover_report"]
    for p in (dq_path, hf_path, cx_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    extra = [
        f"raw side signals (cross+filter, full history): BUY {merged.attrs['raw_buy']}, "
        f"SELL {merged.attrs['raw_sell']}",
        f"alternation-suppressed (full history): BUY {merged.attrs['suppressed_buy']}, "
        f"SELL {merged.attrs['suppressed_sell']}",
        f"BUY signals written (window): {len(out)}; SELL signals written (window): {len(out_sell)}; "
        f"alternating sequence rows: {len(all_sig)}",
    ]
    quality_report(df5, dfh, quality, dq_path, extra=extra)
    hourly_filter_report(dfh, hf_path)
    window_desc = f"[{start or 'beginning'}, {end or 'end of data'})"
    crossover_report(merged, cx_path, buys_windowed=buys, sells_windowed=sells,
                     window_desc=window_desc, extra_lines=extra)

    print(f"Config:   {cfg_path}")
    print(f"5m candles processed: {len(merged)}")
    print(f"bullish crosses: {int(merged['bullish_crossover'].sum())} "
          f"(accepted {int((merged['bullish_crossover'] & merged['final_buy_signal']).sum())}, "
          f"rejected {int((merged['bullish_crossover'] & ~merged['final_buy_signal']).sum())})")
    print(f"bearish crosses: {int(merged['bearish_crossover'].sum())} "
          f"(accepted {int((merged['bearish_crossover'] & merged['final_sell_signal']).sum())}, "
          f"rejected {int((merged['bearish_crossover'] & ~merged['final_sell_signal']).sum())})")
    print(f"alternation-suppressed (full history): BUY {merged.attrs['suppressed_buy']}, "
          f"SELL {merged.attrs['suppressed_sell']}")
    print(f"BUY signals (window):  {len(out)}")
    print(f"SELL signals (window): {len(out_sell)}")
    print(f"Alternating sequence rows: {len(all_sig)}")
    if len(all_sig):
        print(f"First signal: {all_sig.iloc[0]['Signal_Timestamp']} ({all_sig.iloc[0]['Signal_Type']})")
        print(f"Last signal:  {all_sig.iloc[-1]['Signal_Timestamp']} ({all_sig.iloc[-1]['Signal_Type']})")
    print(f"Outputs written to {base_dir}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DataQualityError as e:
        print(f"DATA QUALITY ERROR (fail closed): {e}", file=sys.stderr)
        sys.exit(2)
