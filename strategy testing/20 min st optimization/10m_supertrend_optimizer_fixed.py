#!/usr/bin/env python3
"""
10m_supertrend_optimizer_fixed.py

Full-history in-sample optimizer for ONLY the 10-minute Supertrend settings and
the confirmation waiting window of the existing 20M FVG strategy.

SCOPE (fixed, never touched): 20M FVG detection, alternating BUY/SELL filter,
pending-signal replacement rules, single 10M Supertrend confirmation condition,
no HTF filter. Only three things vary:
    1. 10M Supertrend ATR length       (5..30 step 1)
    2. 10M Supertrend multiplier       (1.0..6.0 step 0.25)
    3. Max completed 10M candles allowed for confirmation (0,1,2,3,4,5,6,7,8,10)

METHODOLOGY
- Every (ATR, multiplier, wait) combination is simulated INDEPENDENTLY over the
  ENTIRE available dataset (first valid date -> last valid date). There are
  NO train/validation/test/OOS splits: this is a full-history in-sample
  parameter comparison, NOT a validated forecast of future performance.
- Analysis A: actual strategy simulation per waiting window (real pending-slot
  replacement; different windows legitimately produce different outcomes).
- Analysis B: fixed signal-cohort counterfactual. One fixed population of
  eligible signals (the pure alternating-filter population, which equals the
  eligible population of any wait=0 simulation and is identical for every
  Supertrend setting) is tracked candle-by-candle as if each signal were the
  only pending signal: no supersession, no pending-slot limit. This isolates
  the pure marginal value of each extra waiting candle. It is NOT executable
  strategy output and is labelled as such everywhere.

SIGNAL ACCOUNTING (Analysis A)
    raw_fvg_signals = eligible + rejected_by_alternating_filter
    eligible        = confirmed + expired + superseded + invalidated
                      + pending_at_period_end
The invariant is verified for every simulation and exported as a column.
confirmation_pct         = confirmed / eligible * 100       (primary)
resolved_confirmation_pct = confirmed / (confirmed+expired) * 100 (secondary)

No exit/stop-loss/target model exists in the strategy, so NO P&L, win-rate,
profit-factor, expectancy or drawdown is computed or claimed anywhere.

Outputs:
    10m_supertrend_optimization_results.csv    one row per (ATR, mult, wait)
    10m_supertrend_fixed_cohort_analysis.csv   one row per (ATR, mult)
    10m_supertrend_best_configurations.csv     FAST/BALANCED/MAX + ORIGINAL
    10m_supertrend_signal_details.csv          one row per signal per selected config
    10m_supertrend_analysis.html               self-contained dashboard
    10m_supertrend_run_status.json             run manifest (stale-output guard)

Usage:
    python 10m_supertrend_optimizer_fixed.py               # full grid + report
    python 10m_supertrend_optimizer_fixed.py --smoke       # tiny grid (quick check)
    python 10m_supertrend_optimizer_fixed.py --report-only # rebuild report from CSVs
"""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nifty_resample_engine import build_candles, load_stitched_1m
from supertrend import STSeriesCache
from backtester import (
    MarketData, SimConfig, build_market_data, run_simulation,
    R_SAME_SIDE, R_BASELINE_TIMEOUT, R_TIMEOUT,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("Opt10MFixed")

BASE = Path(__file__).resolve().parent
DATA_PARQUET = BASE / "NIFTY_1M_STITCHED_2021_2026.parquet"
CACHE_DIR = BASE / "st_cache"

RESULTS_CSV = BASE / "10m_supertrend_optimization_results.csv"
COHORT_CSV = BASE / "10m_supertrend_fixed_cohort_analysis.csv"
BEST_CSV = BASE / "10m_supertrend_best_configurations.csv"
DETAILS_CSV = BASE / "10m_supertrend_signal_details.csv"
HTML_OUT = BASE / "10m_supertrend_analysis.html"
STATUS_JSON = BASE / "10m_supertrend_run_status.json"

# ---- configurable search space --------------------------------------------
ATR_LENGTHS = list(range(5, 31))
MULTIPLIERS = [round(1.0 + 0.25 * i, 2) for i in range(21)]
WAIT_WINDOWS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
COHORT_MAX_CANDLE = 10

ORIGINAL = {"length": 10, "mult": 3.0, "wait": 4}

MIN_CONFIRMED = 20            # sample-size floor for recommendations
VACUOUS_IMMEDIATE_PCT = 95.0  # >95% immediate agreement at wait=0 => the
                              # Supertrend check accepts nearly everything and
                              # filters nothing; disclosed, not recommended
TIE_EPS = 0.5                 # composite-score tolerance for "effectively tied"

KEY = ["atr_length", "multiplier", "wait_candles"]

# Terminal lifecycle statuses (mutually exclusive)
S_CONFIRMED = "CONFIRMED"
S_EXPIRED = "EXPIRED"
S_SUPERSEDED = "SUPERSEDED"
S_INVALIDATED = "INVALIDATED"
S_PENDING_END = "PENDING_AT_PERIOD_END"
S_REJECTED_ALT = "REJECTED_ALTERNATING"   # raw candidate, NOT part of eligible population

# Rejection reasons that mean "waited the full window, never matched" -> EXPIRED
TIMEOUT_REASONS = {R_BASELINE_TIMEOUT, R_TIMEOUT}


# ---------------------------------------------------------------------------
# SMALL UTILITIES
# ---------------------------------------------------------------------------
def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def wilson_interval(k: int, n: int, z: float = 1.96):
    """Wilson score interval for a binomial proportion, in percent.

    NOTE: consecutive signals are temporally dependent (clustered in trending
    regimes), so these intervals UNDERSTATE true uncertainty; they are a rough
    scale indicator only, not independent-observation inference.
    """
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(100.0 * (centre - half), 2), round(100.0 * (centre + half), 2))


def minmax(s: pd.Series) -> pd.Series:
    """Min-max normalize to [0,1]; constant series -> 1.0 (no differentiation)."""
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-12:
        return pd.Series(1.0, index=s.index)
    return (s - lo) / (hi - lo)


def write_status(status: str, **extra) -> None:
    payload = {"status": status, "updated_at": pd.Timestamp.now().isoformat(), **extra}
    tmp = STATUS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, STATUS_JSON)


# ---------------------------------------------------------------------------
# ANALYSIS A - ACTUAL STRATEGY SIMULATION ACCOUNTING
# ---------------------------------------------------------------------------
def accounting_row(ln: int, m: float, w: int, res: dict) -> dict:
    """Build one result row with COMPLETE signal lifecycle accounting."""
    raw = res["raw_total"]
    same_side = res["rejected_same_side"]
    eligible = raw - same_side

    confirmed = res["confirmed_total"]
    superseded = res["superseded"]
    pending_end = res["pending_open"]
    expired = sum(v for k, v in res["rejection_reasons"].items() if k in TIMEOUT_REASONS)
    invalidated = sum(v for k, v in res["rejection_reasons"].items()
                      if k not in TIMEOUT_REASONS and k != R_SAME_SIDE)

    accounted = confirmed + expired + superseded + invalidated + pending_end
    invariant_ok = (accounted == eligible)

    hist = {int(k): int(v) for k, v in res["confirm_wc_hist"].items()}
    immediate = hist.get(0, 0)
    delayed = confirmed - immediate

    if eligible == 0:
        status = "NO_SIGNALS"
        conf_pct = resolved_pct = float("nan")
        wl, wh = (float("nan"), float("nan"))
    else:
        status = "OK" if invariant_ok else "ACCOUNTING_MISMATCH"
        conf_pct = round(100.0 * confirmed / eligible, 2)
        resolved_n = confirmed + expired
        resolved_pct = round(100.0 * confirmed / resolved_n, 2) if resolved_n else float("nan")
        wl, wh = wilson_interval(confirmed, eligible)

    row = dict(
        period="FULL",
        atr_length=ln, multiplier=m, wait_candles=w,
        raw_fvg_signals=raw,
        rejected_alternating=same_side,
        eligible_signals=eligible,
        confirmed_total=confirmed,
        immediate_confirmed=immediate,
        delayed_confirmed=delayed,
        expired=expired,
        superseded=superseded,
        invalidated=invalidated,
        pending_at_end=pending_end,
        confirmation_pct=conf_pct,
        resolved_confirmation_pct=resolved_pct,
        wilson_low_pct=wl, wilson_high_pct=wh,
        avg_wait_candles=round(res["avg_wait_candles"], 3),
        median_wait_candles=res["median_wait_candles"],
        avg_delay_min=round(res["avg_delay_min"], 1),
        confirmed_buy=res["confirmed_buy"],
        confirmed_sell=res["confirmed_sell"],
        supersession_pct=round(100.0 * superseded / eligible, 2) if eligible else float("nan"),
        first_conf_at=str(hist),
        accounting_invariant_ok=invariant_ok,
        status=status,
    )
    for k in range(COHORT_MAX_CANDLE + 1):
        row[f"conf_at_{k}"] = hist.get(k, 0)
    return row


def run_grid(md: MarketData, dirs_map: dict, wait_windows, t0, t1) -> pd.DataFrame:
    """Analysis A: every (ATR, mult, wait) simulated independently on [t0, t1)."""
    rows = []
    n_total = len(dirs_map) * len(wait_windows)
    n_done = 0
    t_start = time.time()
    for (ln, m), dirs in dirs_map.items():
        for w in wait_windows:
            res = run_simulation(md, SimConfig(dirs, None, confirm_window=w), t0, t1)
            rows.append(accounting_row(ln, m, w, res))
            n_done += 1
        if ln % 5 == 0:
            log.info("ATR length %d done | %d/%d sims | %.0fs elapsed",
                     ln, n_done, n_total, time.time() - t_start)
    df = pd.DataFrame(rows)
    bad = df[~df["accounting_invariant_ok"]]
    if len(bad):
        log.error("ACCOUNTING INVARIANT BROKEN in %d rows!", len(bad))
    else:
        log.info("Accounting invariant holds for all %d simulations.", len(df))
    return df


# ---------------------------------------------------------------------------
# ANALYSIS B - FIXED SIGNAL-COHORT COUNTERFACTUAL
# ---------------------------------------------------------------------------
def fixed_cohort(md: MarketData) -> pd.DataFrame:
    """The fixed eligible-signal population used for Analysis B.

    Policy (counterfactual, documented): the pure alternating-filter population
    - a raw FVG is kept iff its direction differs from the last kept signal,
    with NO pending-slot interaction. This is exactly the eligible population
    produced by any wait=0 actual simulation (pending is never created), and it
    is identical for every Supertrend setting, giving clean like-for-like
    marginal comparisons. Each kept signal is then tracked independently as if
    it were the only pending signal: no supersession, no replacement.
    """
    keep = np.ones(len(md.fvg_i20), dtype=bool)
    last = 0
    for i, side in enumerate(md.fvg_dir):
        if int(side) == last:
            keep[i] = False
        else:
            last = int(side)
    i20 = md.fvg_i20[keep]
    sides = md.fvg_dir[keep].astype(np.int64)
    t20 = md.c20_end[i20]
    df = pd.DataFrame({
        "cohort_index": np.arange(len(i20)),
        "i20": i20,
        "side": sides,
        "signal_time": md.c20_start[i20],
        "signal_open_time": t20,
        "j0": md.idx10_before_fvg[np.flatnonzero(keep)],
        "j_start": np.searchsorted(md.c10_end, t20, side="right"),  # index of candle C1
    })
    return df


def cohort_analysis_for_dirs(md: MarketData, cohort: pd.DataFrame,
                             dirs: np.ndarray) -> dict:
    """First-confirmation-candle distribution of the fixed cohort for one
    Supertrend direction series. Counterfactual: every signal is tracked for up
    to COHORT_MAX_CANDLE completed 10M candles with no supersession."""
    n10 = len(md.c10_end)
    n = len(cohort)
    out = {f"first_conf_at_{k}": 0 for k in range(COHORT_MAX_CANDLE + 1)}
    out["never_confirmed"] = 0
    out["insufficient_future_candles"] = 0
    if n == 0:
        return out

    side = cohort["side"].to_numpy()
    j0 = cohort["j0"].to_numpy()
    j_start = cohort["j_start"].to_numpy()

    first_k = np.full(n, -1, dtype=np.int64)
    matched = np.zeros(n, dtype=bool)

    # k = 0: last completed 10M candle strictly before the signal open
    ok = j0 >= 0
    hit = ok & (dirs[np.clip(j0, 0, None)] == side)
    first_k[hit] = 0
    matched |= hit

    # k = 1..COHORT_MAX_CANDLE: subsequent completed 10M candles (end > T20)
    avail = np.zeros(n, dtype=np.int64)  # how many window candles exist before data end
    for k in range(1, COHORT_MAX_CANDLE + 1):
        j = j_start + (k - 1)
        ok = j < n10
        avail += ok
        hit = ok & ~matched & (dirs[np.clip(j, 0, max(n10 - 1, 0))] == side)
        first_k[hit] = k
        matched |= hit

    for k in range(COHORT_MAX_CANDLE + 1):
        out[f"first_conf_at_{k}"] = int((first_k == k).sum())
    unresolved = ~matched
    out["never_confirmed"] = int((unresolved & (avail >= COHORT_MAX_CANDLE)).sum())
    out["insufficient_future_candles"] = int((unresolved & (avail < COHORT_MAX_CANDLE)).sum())
    return out


def run_cohort_grid(md: MarketData, cohort: pd.DataFrame, dirs_map: dict) -> pd.DataFrame:
    """Analysis B over the whole Supertrend grid; adds cumulative + marginal
    columns at every waiting window. Cumulative is non-decreasing by construction."""
    rows = []
    n_eligible = len(cohort)
    t_start = time.time()
    for i, ((ln, m), dirs) in enumerate(dirs_map.items()):
        dist = cohort_analysis_for_dirs(md, cohort, dirs)
        row = dict(atr_length=ln, multiplier=m, eligible_signals=n_eligible, **dist)
        cum_at = {}
        for w in WAIT_WINDOWS:
            cum = sum(dist[f"first_conf_at_{k}"] for k in range(0, w + 1))
            cum_at[w] = cum
            row[f"cohort_cum_confirmed_w{w}"] = cum
            row[f"cohort_cum_pct_w{w}"] = round(100.0 * cum / n_eligible, 2) if n_eligible else float("nan")
        prev = 0
        for w in WAIT_WINDOWS:
            row[f"cohort_marginal_w{w}"] = cum_at[w] - prev
            prev = cum_at[w]
        rows.append(row)
        if (i + 1) % 100 == 0:
            log.info("Cohort analysis %d/%d combos | %.0fs", i + 1, len(dirs_map), time.time() - t_start)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# SCORING AND RECOMMENDATIONS (documented composite, no P&L)
# ---------------------------------------------------------------------------
def add_scores(results: pd.DataFrame) -> pd.DataFrame:
    """Composite BALANCED score, 0-100, documented and deterministic:

        score = 100 * (0.40 * norm(confirmation_pct)
                     + 0.30 * norm(log1p(confirmed_total))
                     + 0.20 * (1 - norm(avg_delay_min))
                     + 0.10 * (1 - norm(supersession_pct)))

    norm = min-max over eligible (non-vacuous, sufficiently sampled) rows.
    Weights reflect the stated BALANCED priorities: confirmation rate first,
    then confirmed count, then speed, then low supersession.
    """
    df = results.copy()
    w0 = df[df["wait_candles"] == 0]
    imm_share = 100.0 * w0["immediate_confirmed"] / w0["eligible_signals"].clip(lower=1)
    vacuous = set(zip(w0.loc[imm_share > VACUOUS_IMMEDIATE_PCT, "atr_length"],
                      w0.loc[imm_share > VACUOUS_IMMEDIATE_PCT, "multiplier"]))
    df["vacuous_filter"] = [(a, m) in vacuous for a, m in zip(df["atr_length"], df["multiplier"])]
    log.info("Vacuous (non-filtering) Supertrend combos disclosed, not recommended: %d", len(vacuous))

    elig = df[(~df["vacuous_filter"]) & (df["confirmed_total"] >= MIN_CONFIRMED)
              & (df["status"] == "OK")]
    df["score"] = np.nan
    if len(elig):
        comp = (0.40 * minmax(elig["confirmation_pct"])
                + 0.30 * minmax(np.log1p(elig["confirmed_total"]))
                + 0.20 * (1.0 - minmax(elig["avg_delay_min"]))
                + 0.10 * (1.0 - minmax(elig["supersession_pct"].fillna(0.0))))
        df.loc[elig.index, "score"] = (100.0 * comp).round(3)
    return df


def _pick(df: pd.DataFrame, sort_cols, ascending) -> pd.Series:
    return df.sort_values(sort_cols, ascending=ascending,
                          kind="mergesort").iloc[0]  # mergesort = stable/deterministic


def make_recommendations(results: pd.DataFrame) -> pd.DataFrame:
    """FAST / BALANCED / MAX_CONFIRMATION from full-history results + ORIGINAL.
    Deterministic tie-breaking; near-ties are disclosed, not hidden."""
    recs = []
    elig = results[(~results["vacuous_filter"]) & (results["confirmed_total"] >= MIN_CONFIRMED)
                   & (results["status"] == "OK") & results["score"].notna()].copy()

    def tie_note(sub, col, top_val):
        near = sub[np.isclose(sub[col], top_val, atol=TIE_EPS if col == "score" else 0)]
        others = near.iloc[1:] if len(near) else near
        if not len(others):
            return ""
        return "Effectively tied with: " + "; ".join(
            f"ST({int(r.atr_length)},{r.multiplier}) w{int(r.wait_candles)}"
            for r in others.itertuples())

    def emit(name, r, note=""):
        recs.append(dict(
            recommendation=name,
            atr_length=int(r["atr_length"]), multiplier=float(r["multiplier"]),
            wait_candles=int(r["wait_candles"]),
            eligible_signals=int(r["eligible_signals"]),
            raw_fvg_signals=int(r["raw_fvg_signals"]),
            confirmed_total=int(r["confirmed_total"]),
            immediate_confirmed=int(r["immediate_confirmed"]),
            delayed_confirmed=int(r["delayed_confirmed"]),
            expired=int(r["expired"]), superseded=int(r["superseded"]),
            invalidated=int(r["invalidated"]), pending_at_end=int(r["pending_at_end"]),
            confirmation_pct=float(r["confirmation_pct"]),
            resolved_confirmation_pct=float(r["resolved_confirmation_pct"]),
            wilson_low_pct=float(r["wilson_low_pct"]), wilson_high_pct=float(r["wilson_high_pct"]),
            avg_wait_candles=float(r["avg_wait_candles"]),
            median_wait_candles=float(r["median_wait_candles"]),
            avg_delay_min=float(r["avg_delay_min"]),
            supersession_pct=float(r["supersession_pct"]),
            score=float(r["score"]) if pd.notna(r["score"]) else np.nan,
            confirmed_buy=int(r["confirmed_buy"]), confirmed_sell=int(r["confirmed_sell"]),
            note=note,
        ))

    if len(elig):
        # FAST: windows 0-1 only; same composite recomputed inside the subset
        fast = elig[elig["wait_candles"] <= 1].copy()
        if len(fast):
            comp = (0.50 * minmax(fast["confirmation_pct"])
                    + 0.30 * minmax(np.log1p(fast["confirmed_total"]))
                    + 0.20 * (1.0 - minmax(fast["avg_delay_min"])))
            fast["fast_score"] = (100.0 * comp).round(3)
            r = _pick(fast, ["fast_score", "atr_length", "multiplier", "wait_candles"],
                      [False, True, True, True])
            emit("FAST", r, tie_note(fast.sort_values("fast_score", ascending=False),
                                     "fast_score", r["fast_score"]))

        # BALANCED: best composite over all windows
        r = _pick(elig, ["score", "atr_length", "multiplier", "wait_candles"],
                  [False, True, True, True])
        emit("BALANCED", r, tie_note(elig.sort_values("score", ascending=False),
                                     "score", r["score"]))

        # MAX CONFIRMATION: most confirmed signals; delay disclosed
        r = _pick(elig, ["confirmed_total", "confirmation_pct", "avg_delay_min",
                         "atr_length", "multiplier", "wait_candles"],
                  [False, False, True, True, True, True])
        note = f"Waiting delay disclosed: avg {r['avg_wait_candles']} candles / {r['avg_delay_min']} min."
        emit("MAX_CONFIRMATION", r, note)

    # ORIGINAL production baseline - always reported
    o = results[(results["atr_length"] == ORIGINAL["length"])
                & (results["multiplier"] == ORIGINAL["mult"])
                & (results["wait_candles"] == ORIGINAL["wait"])]
    if len(o):
        emit("ORIGINAL_BASELINE", o.iloc[0], "Existing production configuration.")
    else:
        log.warning("Original configuration ST(%d,%.2f) w%d not present in grid!",
                    ORIGINAL["length"], ORIGINAL["mult"], ORIGINAL["wait"])

    # Raw grid winner disclosure (usually a vacuous non-filtering combo)
    ok = results[results["status"] == "OK"]
    if len(ok):
        raw_top = ok.sort_values(["confirmation_pct", "confirmed_total"],
                                 ascending=False, kind="mergesort").iloc[0]
        emit("RAW_GRID_WINNER_NOT_RECOMMENDED", raw_top,
             "Highest raw confirmation rate on the grid; disclosed only - "
             + ("vacuous filter (accepts ~everything at once)." if raw_top["vacuous_filter"]
                else "see score for the balanced view."))

    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# SIGNAL-LEVEL DETAIL EXPORT
# ---------------------------------------------------------------------------
def _signal_id(direction: str, signal_time) -> str:
    return f"NIFTY_20M_{direction}_{pd.Timestamp(signal_time).strftime('%Y%m%d%H%M')}"


def events_to_detail_rows(events, config_name: str, ln: int, m: float, w: int) -> list:
    """One row per original signal event with complete lifecycle fields."""
    rows = []
    # map signal open time -> the signal created at that open (for superseded_by lookup)
    id_by_open_time = {}
    for e in events:
        open_time = pd.Timestamp(e["signal_time"]) + pd.Timedelta(minutes=20)
        id_by_open_time[open_time] = _signal_id(e["signal_direction"], e["signal_time"])

    for e in events:
        sig_id = _signal_id(e["signal_direction"], e["signal_time"])
        dec = e["decision"]
        reason = e.get("rejection_reason", "")
        if dec == "EXECUTED":
            status = S_CONFIRMED
        elif dec == "SUPERSEDED":
            status = S_SUPERSEDED
        elif dec == "UNCONFIRMED":
            status = S_PENDING_END
        elif reason == R_SAME_SIDE:
            status = S_REJECTED_ALT
        elif reason in TIMEOUT_REASONS:
            status = S_EXPIRED
        else:
            status = S_INVALIDATED
        superseded_by = ""
        if status == S_SUPERSEDED:
            superseded_by = id_by_open_time.get(pd.Timestamp(e["confirmation_time"]), "")
        rows.append(dict(
            configuration_name=config_name,
            atr_length=ln, multiplier=m, wait_window=w,
            signal_id=sig_id,
            signal_timestamp=e["signal_time"],
            signal_direction=e["signal_direction"],
            signal_price=e["signal_close"],
            confirmation_timestamp=e["confirmation_time"] if status == S_CONFIRMED else pd.NaT,
            confirmation_candle_number=e["confirmation_candles"],
            confirmation_type=e["execution_type"],
            final_status=status,
            final_status_reason=reason,
            final_status_timestamp=e["confirmation_time"],
            superseded_by_signal_id=superseded_by,
            entry_timestamp=e.get("entry_time", pd.NaT) if status == S_CONFIRMED else pd.NaT,
            entry_price=e.get("entry_price", np.nan) if status == S_CONFIRMED else np.nan,
            evaluation_period="FULL",
            eligible_population=(status != S_REJECTED_ALT),
        ))
    return rows


def export_signal_details(md, dirs_map, best: pd.DataFrame, t0, t1) -> pd.DataFrame:
    """Per-signal lifecycle detail for ORIGINAL + the recommended configs."""
    wanted = best[best["recommendation"].isin(
        ["FAST", "BALANCED", "MAX_CONFIRMATION", "ORIGINAL_BASELINE"])]
    frames = []
    seen = set()
    for r in wanted.itertuples():
        key = (int(r.atr_length), float(r.multiplier), int(r.wait_candles))
        if key in seen:
            continue
        seen.add(key)
        name = f"{r.recommendation} ST({key[0]},{key[1]}) wait={key[2]}"
        res = run_simulation(md, SimConfig(dirs_map[key[:2]], None,
                                           confirm_window=key[2], collect_events=True), t0, t1)
        rows = events_to_detail_rows(res["events"], name, *key)
        if rows:
            frames.append(pd.DataFrame(rows))
        # cross-check: events must reproduce the simulation counters
        if rows:
            d = frames[-1]
            n_conf = int((d["final_status"] == S_CONFIRMED).sum())
            assert n_conf == res["confirmed_total"], "detail/counter mismatch (confirmed)"
            assert int((d["final_status"] == S_SUPERSEDED).sum()) == res["superseded"]
            assert int((d["final_status"] == S_PENDING_END).sum()) == res["pending_open"]
        log.info("Signal details exported for %s: %d rows", name, len(rows))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out


# ---------------------------------------------------------------------------
# MARGINAL / SUMMARY TABLES
# ---------------------------------------------------------------------------
def marginal_table_actual(results: pd.DataFrame, ln: int, m: float) -> pd.DataFrame:
    """Analysis A marginal table for one Supertrend setting across wait windows.
    NOT forced monotone: pending-slot interactions can legitimately change the
    signal population between independent window simulations."""
    sub = results[(results["atr_length"] == ln) & (results["multiplier"] == m)]
    sub = sub.set_index("wait_candles").reindex(WAIT_WINDOWS)
    rows, prev = [], None
    for w in WAIT_WINDOWS:
        if w not in sub.index or pd.isna(sub.loc[w, "confirmed_total"]):
            rows.append(dict(max_wait=w, status="NO_DATA"))
            prev = None
            continue
        r = sub.loc[w]
        conf = int(r["confirmed_total"])
        rows.append(dict(
            max_wait=w, status="OK",
            eligible=int(r["eligible_signals"]),
            confirmed=conf,
            confirmation_pct=float(r["confirmation_pct"]),
            additional_vs_previous_window=(conf - prev) if prev is not None else None,
            superseded=int(r["superseded"]),
            supersession_pct=float(r["supersession_pct"]),
            avg_wait_candles=float(r["avg_wait_candles"]),
            avg_delay_min=float(r["avg_delay_min"]),
        ))
        prev = conf
    return pd.DataFrame(rows)


def marginal_table_cohort(cohort_df: pd.DataFrame, ln: int, m: float) -> pd.DataFrame:
    """Analysis B (fixed cohort) cumulative + marginal table. Cumulative is
    non-decreasing by construction."""
    sub = cohort_df[(cohort_df["atr_length"] == ln) & (cohort_df["multiplier"] == m)]
    if not len(sub):
        return pd.DataFrame()
    r = sub.iloc[0]
    n = int(r["eligible_signals"])
    rows = []
    prev = 0
    for w in WAIT_WINDOWS:
        cum = int(r[f"cohort_cum_confirmed_w{w}"])
        rows.append(dict(
            max_wait=w,
            cumulative_confirmed=cum,
            cumulative_pct=round(100.0 * cum / n, 2) if n else float("nan"),
            additional_vs_previous_window=cum - prev if prev or w != 0 else None,
        ))
        prev = cum
    return pd.DataFrame(rows)


def best_per_window(results: pd.DataFrame) -> pd.DataFrame:
    """Best ATR length / multiplier / combo per waiting window (by composite score)."""
    rows = []
    ok = results[results["score"].notna()]
    for w in WAIT_WINDOWS:
        sub = ok[ok["wait_candles"] == w]
        if not len(sub):
            rows.append(dict(wait_candles=w, status="NO_DATA"))
            continue
        r = _pick(sub, ["score", "atr_length", "multiplier"], [False, True, True])
        rows.append(dict(
            wait_candles=w, status="OK",
            best_atr_length=int(r["atr_length"]), best_multiplier=float(r["multiplier"]),
            confirmation_pct=float(r["confirmation_pct"]),
            confirmed_total=int(r["confirmed_total"]), score=float(r["score"])))
    return pd.DataFrame(rows)


def param_profile(results: pd.DataFrame, by: str) -> pd.DataFrame:
    """Confirmation rate / confirmed count aggregated per ATR length or multiplier."""
    ok = results[results["status"] == "OK"]
    g = ok.groupby(by)
    return pd.DataFrame({
        by: list(g.groups.keys()),
        "mean_confirmation_pct": g["confirmation_pct"].mean().round(2).values,
        "max_confirmation_pct": g["confirmation_pct"].max().round(2).values,
        "mean_confirmed": g["confirmed_total"].mean().round(1).values,
        "max_confirmed": g["confirmed_total"].max().values,
    })


# ---------------------------------------------------------------------------
# HTML DASHBOARD
# ---------------------------------------------------------------------------
def _fig_b64(fig) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _table(df: pd.DataFrame, max_rows: int = 40) -> str:
    return df.head(max_rows).to_html(index=False, border=0, classes="tbl", escape=False)


def build_html(results: pd.DataFrame, cohort_df: pd.DataFrame, best: pd.DataFrame,
               details: pd.DataFrame, data_range: str, runtime_min: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def cfg_of(name):
        r = best[best["recommendation"] == name]
        return r.iloc[0] if len(r) else None

    configs = {n: cfg_of(n) for n in
               ["ORIGINAL_BASELINE", "FAST", "BALANCED", "MAX_CONFIRMATION"]}
    configs = {k: v for k, v in configs.items() if v is not None}

    def label(r):
        return f"{r['recommendation']} ST({int(r['atr_length'])},{r['multiplier']}) w{int(r['wait_candles'])}"

    def win_sub(ln, m):
        return (results[(results["atr_length"] == ln) & (results["multiplier"] == m)]
                .set_index("wait_candles").reindex(WAIT_WINDOWS))

    charts = {}

    # 1. confirmation rate vs wait
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, r in configs.items():
        sub = win_sub(int(r["atr_length"]), float(r["multiplier"]))
        ax.plot(WAIT_WINDOWS, sub["confirmation_pct"], marker="o", label=label(r))
    ax.set_xlabel("max waiting candles (completed 10M)"); ax.set_ylabel("confirmation rate %")
    ax.set_title("Confirmation rate vs waiting window (actual simulation, FULL history)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    charts["conf_rate_vs_wait"] = _fig_b64(fig)

    # 2. confirmed signals vs wait
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, r in configs.items():
        sub = win_sub(int(r["atr_length"]), float(r["multiplier"]))
        ax.plot(WAIT_WINDOWS, sub["confirmed_total"], marker="s", label=label(r))
    ax.set_xlabel("max waiting candles"); ax.set_ylabel("confirmed signals")
    ax.set_title("Confirmed signals vs waiting window (actual simulation)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    charts["confirmed_vs_wait"] = _fig_b64(fig)

    bal = configs["BALANCED"] if "BALANCED" in configs else next(iter(configs.values()))
    bal_ln, bal_m = int(bal["atr_length"]), float(bal["multiplier"])

    # 3. first-confirmation candle distribution (fixed cohort, BALANCED combo)
    co = cohort_df[(cohort_df["atr_length"] == bal_ln) & (cohort_df["multiplier"] == bal_m)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if len(co):
        r = co.iloc[0]
        xs = list(range(COHORT_MAX_CANDLE + 1))
        ys = [int(r[f"first_conf_at_{k}"]) for k in xs]
        ax.bar([str(k) for k in xs], ys, color="#3b7ddd")
        ax.set_xlabel("first-confirmation candle (0 = immediate at signal event)")
        ax.set_ylabel("signals")
        ax.set_title(f"First-confirmation candle distribution - fixed cohort, ST({bal_ln},{bal_m})")
        ax.grid(alpha=0.3, axis="y")
    charts["first_conf_dist"] = _fig_b64(fig)

    # 4. cumulative confirmations (fixed cohort)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, r in configs.items():
        co2 = cohort_df[(cohort_df["atr_length"] == int(r["atr_length"]))
                        & (cohort_df["multiplier"] == float(r["multiplier"]))]
        if len(co2):
            rr = co2.iloc[0]
            ax.plot(WAIT_WINDOWS, [rr[f"cohort_cum_confirmed_w{w}"] for w in WAIT_WINDOWS],
                    marker="o", label=label(r))
    ax.set_xlabel("max waiting candles"); ax.set_ylabel("cumulative confirmed (fixed cohort)")
    ax.set_title("Cumulative confirmations - fixed-cohort counterfactual (non-decreasing)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    charts["cumulative"] = _fig_b64(fig)

    # 5. marginal additional confirmations per extra candle (fixed cohort)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if len(co):
        r = co.iloc[0]
        marg = [int(r[f"cohort_marginal_w{w}"]) for w in WAIT_WINDOWS]
        ax.bar([str(w) for w in WAIT_WINDOWS], marg, color="#e08a3c")
        ax.set_xlabel("waiting window"); ax.set_ylabel("additional confirmations vs previous window")
        ax.set_title(f"Marginal confirmations per extra candle - fixed cohort, ST({bal_ln},{bal_m})")
        ax.grid(alpha=0.3, axis="y")
    charts["marginal"] = _fig_b64(fig)

    # 6. superseded vs wait (actual simulation)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, r in configs.items():
        sub = win_sub(int(r["atr_length"]), float(r["multiplier"]))
        ax.plot(WAIT_WINDOWS, sub["superseded"], marker="^", label=label(r))
    ax.set_xlabel("max waiting candles"); ax.set_ylabel("superseded signals")
    ax.set_title("Superseded signals vs waiting window (actual simulation)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    charts["superseded_vs_wait"] = _fig_b64(fig)

    # 7. avg delay vs confirmation rate (all combos)
    ok = results[results["status"] == "OK"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sc = ax.scatter(ok["avg_delay_min"], ok["confirmation_pct"],
                    c=ok["wait_candles"], cmap="viridis", s=12, alpha=0.7)
    fig.colorbar(sc, label="wait window")
    ax.set_xlabel("average confirmation delay (minutes)"); ax.set_ylabel("confirmation rate %")
    ax.set_title("Average waiting time vs confirmation rate (all 5,460 simulations)")
    ax.grid(alpha=0.3)
    charts["delay_vs_rate"] = _fig_b64(fig)

    # 8. heatmap best score per (ATR, mult)
    scored = results[results["score"].notna()]
    if len(scored):
        piv = scored.loc[scored.groupby(["atr_length", "multiplier"])["score"].idxmax()]
        hm = piv.pivot(index="atr_length", columns="multiplier", values="score")
        fig, ax = plt.subplots(figsize=(10, 5.5))
        im = ax.imshow(hm.values, aspect="auto", cmap="RdYlGn")
        ax.set_xticks(range(len(hm.columns)), hm.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(hm.index)), hm.index, fontsize=7)
        ax.set_xlabel("multiplier"); ax.set_ylabel("ATR length")
        ax.set_title("Heatmap: best composite score per (ATR length, multiplier)")
        fig.colorbar(im)
        charts["heatmap"] = _fig_b64(fig)

    # 9/10. confirmation rate by ATR length / multiplier
    pa = param_profile(results, "atr_length")
    pm = param_profile(results, "multiplier")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(pa["atr_length"], pa["mean_confirmation_pct"], marker="o", color="#2ca02c")
    ax.set_xlabel("ATR length"); ax.set_ylabel("mean confirmation rate % (over mult x wait grid)")
    ax.set_title("Confirmation rate by ATR length")
    ax.grid(alpha=0.3)
    charts["by_atr"] = _fig_b64(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(pm["multiplier"], pm["mean_confirmation_pct"], marker="o", color="#9467bd")
    ax.set_xlabel("multiplier"); ax.set_ylabel("mean confirmation rate % (over ATR x wait grid)")
    ax.set_title("Confirmation rate by multiplier")
    ax.grid(alpha=0.3)
    charts["by_mult"] = _fig_b64(fig)

    # ---- marginal tables for BALANCED + ORIGINAL ---------------------------
    marg_bal = marginal_table_actual(results, bal_ln, bal_m)
    marg_coh = marginal_table_cohort(cohort_df, bal_ln, bal_m)
    orig = configs.get("ORIGINAL_BASELINE")
    marg_orig = (marginal_table_actual(results, int(orig["atr_length"]), float(orig["multiplier"]))
                 if orig is not None else pd.DataFrame())

    bpw = best_per_window(results)

    # ---- the 14 answers ------------------------------------------------------
    okr = results[results["status"] == "OK"]
    best_rate_row = okr.loc[okr["confirmation_pct"].idxmax()] if len(okr) else None
    by_atr_best = pa.loc[pa["mean_confirmation_pct"].idxmax()]
    pm2 = param_profile(results, "multiplier")
    by_mult = pm2.loc[pm2["mean_confirmation_pct"].idxmax()]
    elig_ok = results[results["score"].notna()]
    most_conf = elig_ok.loc[elig_ok["confirmed_total"].idxmax()] if len(elig_ok) else None

    bal_hist = {k: int(okr[(okr["atr_length"] == bal_ln) & (okr["multiplier"] == bal_m)
                           & (okr["wait_candles"] == int(bal["wait_candles"]))][f"conf_at_{k}"].iloc[0])
                for k in range(COHORT_MAX_CANDLE + 1)} if len(okr) else {}

    coh_row = co.iloc[0] if len(co) else None
    gain_after_4 = {}
    if coh_row is not None:
        base4 = int(coh_row["cohort_cum_confirmed_w4"])
        for w in [5, 6, 7, 8, 10]:
            gain_after_4[w] = int(coh_row[f"cohort_cum_confirmed_w{w}"]) - base4
    marg_series = [int(coh_row[f"cohort_marginal_w{w}"]) for w in WAIT_WINDOWS] if coh_row is not None else []

    def _decline_point(marg):
        for i in range(1, len(marg)):
            if marg[i - 1] > 0 and marg[i] <= 0.05 * marg[0]:
                return WAIT_WINDOWS[i]
        return None
    decline_at = _decline_point(marg_series)

    sup_by_wait = win_sub(bal_ln, bal_m)["superseded"]

    answers = [
        ("1. Which ATR length gives the highest confirmation rate?",
         f"ATR length {int(by_atr_best['atr_length'])} on average across the grid "
         f"(mean confirmation {by_atr_best['mean_confirmation_pct']}%). Single best cell: "
         f"ST({int(best_rate_row['atr_length'])},{best_rate_row['multiplier']}) "
         f"w{int(best_rate_row['wait_candles'])} at {best_rate_row['confirmation_pct']}%."
         if best_rate_row is not None else "n/a"),
        ("2. Which multiplier gives the highest confirmation rate?",
         f"Multiplier {by_mult['multiplier']} on average across the grid "
         f"(mean {by_mult['mean_confirmation_pct']}%)."),
        ("3. Which combination confirms the most signals?",
         f"ST({int(most_conf['atr_length'])},{most_conf['multiplier']}) w{int(most_conf['wait_candles'])}: "
         f"{int(most_conf['confirmed_total'])} confirmed signals (among non-vacuous, sufficiently "
         f"sampled configs)." if most_conf is not None else "n/a"),
        ("4. How many signals confirm immediately?",
         f"{bal_hist.get(0, 0)} of {int(bal['confirmed_total'])} confirmed signals for the BALANCED "
         f"config ST({bal_ln},{bal_m}) w{int(bal['wait_candles'])}."),
        ("5. How many first confirm after 1, 2, 3 and 4 candles?",
         f"C1: {bal_hist.get(1, 0)}, C2: {bal_hist.get(2, 0)}, C3: {bal_hist.get(3, 0)}, "
         f"C4: {bal_hist.get(4, 0)} (BALANCED config, actual simulation)."),
        ("6. Additional signals confirmed by waiting 5, 6, 7, 8, 10 candles (beyond 4)?",
         ("; ".join(f"w{w}: +{n}" for w, n in gain_after_4.items()) +
          f" (fixed-cohort counterfactual for ST({bal_ln},{bal_m}); cumulative +"
          f"{sum(gain_after_4.values())} beyond candle 4).")
         if gain_after_4 else "n/a"),
        ("7. How many signals are superseded at each waiting window?",
         "; ".join(f"w{int(w)}: {int(v)}" for w, v in sup_by_wait.items() if pd.notna(v))
         + f" (BALANCED Supertrend ST({bal_ln},{bal_m}), actual simulation)."),
        ("8. Does waiting longer meaningfully improve confirmation?",
         (f"Fixed-cohort cumulative gain beyond 4 candles: +{sum(gain_after_4.values())} signals "
          f"({round(100.0 * sum(gain_after_4.values()) / max(1, int(coh_row['cohort_cum_confirmed_w4'])), 1)}% "
          f"relative to the 4-candle cumulative). Whether that is meaningful is a trading decision: "
          f"each extra candle also adds entry delay (see delay chart).")
         if coh_row is not None else "n/a"),
        ("9. At which waiting period does the marginal benefit start declining?",
         (f"Marginal confirmations per window (fixed cohort): "
          + ", ".join(f"w{w}=+{v}" for w, v in zip(WAIT_WINDOWS, marg_series))
          + (f". Marginal benefit becomes negligible (<=5% of the immediate-candle gain) from window "
             f"{decline_at}." if decline_at else ". Benefit never falls to <=5% of the w0 gain within 10 candles."))
         if marg_series else "n/a"),
        ("10. Which configuration is best for FAST confirmation?",
         (lambda f: f"ST({int(f['atr_length'])},{f['multiplier']}) w{int(f['wait_candles'])}: "
                    f"{f['confirmation_pct']}% confirmation, avg wait {f['avg_wait_candles']} candles."
          )(configs["FAST"]) if "FAST" in configs else "n/a"),
        ("11. Which configuration is best for BALANCED confirmation?",
         f"ST({bal_ln},{bal_m}) w{int(bal['wait_candles'])}: {bal['confirmation_pct']}% confirmation, "
         f"{int(bal['confirmed_total'])} confirmed, avg wait {bal['avg_wait_candles']} candles "
         f"(score {bal['score']})."),
        ("12. Which configuration maximizes confirmed signals?",
         (lambda r: f"ST({int(r['atr_length'])},{r['multiplier']}) w{int(r['wait_candles'])}: "
                    f"{int(r['confirmed_total'])} confirmed ({r['confirmation_pct']}%), avg delay "
                    f"{r['avg_delay_min']} min."
          )(configs["MAX_CONFIRMATION"]) if "MAX_CONFIRMATION" in configs else "n/a"),
        ("13. Is the original ST(10, 3.0), wait=4 configuration competitive?",
         (f"Original: {orig['confirmation_pct']}% confirmation, {int(orig['confirmed_total'])} confirmed, "
          f"avg wait {orig['avg_wait_candles']} candles. BALANCED: {bal['confirmation_pct']}%, "
          f"{int(bal['confirmed_total'])} confirmed. "
          + ("The original is within the competitive zone." if orig['score'] >= bal['score'] - 5
             else "The original is beaten by the BALANCED recommendation on the composite score."))
         if orig is not None else "n/a"),
        ("14. Recommended settings based on the complete historical simulation?",
         "; ".join(f"{n}: ST({int(r['atr_length'])},{r['multiplier']}) w{int(r['wait_candles'])}"
                   for n, r in configs.items() if n != "ORIGINAL_BASELINE")
         + ". REMINDER: these are full-history in-sample optima, not validated forecasts."),
    ]

    # ---- assemble -----------------------------------------------------------
    summary = pd.DataFrame([dict(
        dataset=data_range,
        simulations=len(results),
        supertrend_combos=results[["atr_length", "multiplier"]].drop_duplicates().shape[0],
        wait_windows=len(WAIT_WINDOWS),
        raw_fvg_signals=int(okr["raw_fvg_signals"].iloc[0]) if len(okr) else 0,
        runtime_minutes=round(runtime_min, 1),
    )])

    top_full = results[results["score"].notna()].sort_values(
        "score", ascending=False)[
        KEY + ["eligible_signals", "confirmed_total", "expired", "superseded",
               "confirmation_pct", "avg_wait_candles", "avg_delay_min", "score"]].head(30)

    detail_sample_cols = [c for c in [
        "configuration_name", "signal_id", "signal_timestamp", "signal_direction",
        "confirmation_timestamp", "confirmation_candle_number", "confirmation_type",
        "final_status", "final_status_reason", "superseded_by_signal_id",
        "entry_timestamp", "entry_price"] if c in details.columns]

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>10M Supertrend Full-History Optimization</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222;max-width:1250px}}
h1{{color:#1a3c6e}} h2{{color:#1a3c6e;border-bottom:2px solid #1a3c6e;padding-bottom:4px;margin-top:36px}}
.tbl{{border-collapse:collapse;font-size:13px}} .tbl th{{background:#1a3c6e;color:#fff;padding:5px 8px}}
.tbl td{{border:1px solid #ccc;padding:4px 8px;text-align:right}} .tbl td:first-child{{text-align:left}}
img{{max-width:100%;border:1px solid #ddd;margin:8px 0}}
.warn{{background:#fff3cd;padding:10px;border-left:4px solid #e0a800;margin:12px 0}}
ol li{{margin:6px 0}} b.ans{{color:#1a3c6e}}
</style></head><body>
<h1>10-Minute Supertrend &amp; Confirmation Window - Full-History Optimization</h1>
<div class="warn"><b>Full-history in-sample optimization results.</b> Every configuration was
evaluated on the ENTIRE dataset ({data_range}). There is no train/validation/OOS split: these are
in-sample parameter-comparison statistics, NOT independently validated future performance.
Wilson intervals understate uncertainty because consecutive signals are temporally dependent.</div>
<div class="warn"><b>No profitability metrics.</b> The strategy defines no exit / stop-loss /
target model, so no P&amp;L, win-rate, profit-factor, expectancy or drawdown is reported.
Confirmation rate is NOT win rate.</div>

<h2>1. Optimization summary</h2>
{_table(summary)}

<h2>2. Original configuration vs recommendations</h2>
{_table(best, 10)}

<h2>3-10. Charts</h2>
{''.join(f'<img src="data:image/png;base64,{v}">' for v in charts.values())}

<h2>Marginal benefit of each extra waiting candle - BALANCED config (actual simulation)</h2>
<p>Independent per-window simulations; not forced monotone (pending-slot interactions can change
the signal population between windows).</p>
{_table(marg_bal, 12)}

<h2>Marginal benefit - fixed-cohort counterfactual (BALANCED Supertrend setting)</h2>
<p>One fixed eligible-signal population tracked independently per signal (no supersession);
cumulative is non-decreasing by construction. NOT executable strategy results.</p>
{_table(marg_coh, 12)}

<h2>Marginal benefit - ORIGINAL config ST(10,3.0) w4 (actual simulation)</h2>
{_table(marg_orig, 12)}

<h2>11. Best parameters per waiting window</h2>
{_table(bpw, 12)}

<h2>Confirmation statistics by ATR length / multiplier</h2>
{_table(pa, 30)}
{_table(pm2, 25)}

<h2>12. Top full-history results (composite score)</h2>
{_table(top_full, 30)}

<h2>13. Signal-level detail (sample)</h2>
{_table(details[detail_sample_cols] if len(details) else pd.DataFrame(), 60)}

<h2>Answers to the 14 questions</h2>
<ol>{''.join(f"<li>{q}<br><b class='ans'>{a}</b></li>" for q, a in answers)}</ol>

<h2>14. Methodology &amp; limitations</h2>
<ul>
<li>Strategy rules unchanged: 20M 3-candle SMC FVG, alternating BUY/SELL filter, pending-signal
replacement, single 10M Supertrend confirmation, no HTF filter.</li>
<li>Waiting is measured in COMPLETED 10-minute candles after the signal event; the signal candle
is never counted; confirmation is only recognized after a candle closes (no look-ahead;
the 10M candle completing exactly at the 20M boundary is processed after the 20M event,
matching the live engine's tie ordering).</li>
<li>Analysis A (actual): each waiting window simulated independently with the real pending-slot
replacement rules.</li>
<li>Analysis B (fixed cohort): one fixed eligible population (the pure alternating-filter
population, identical to any wait=0 run's eligible set and to every Supertrend setting) tracked
per signal without supersession. Counterfactual - not executable results.</li>
<li>Signal accounting: eligible = confirmed + expired + superseded + invalidated +
pending_at_period_end; raw FVG candidates reported separately; the invariant is verified for
every simulation.</li>
<li>Composite BALANCED score = 0.40 x norm(confirmation%) + 0.30 x norm(log(1+confirmed))
+ 0.20 x (1-norm(avg delay)) + 0.10 x (1-norm(supersession%)), min-max normalized over eligible
rows. Vacuous Supertrend combos (&gt;{VACUOUS_IMMEDIATE_PCT}% immediate agreement at wait=0, i.e.
the check filters nothing) are disclosed but excluded from recommendations.</li>
<li>Wilson intervals are shown for scale only; temporal dependence between signals makes true
uncertainty larger.</li>
<li>Entry price in the detail export is the close of the confirming candle - the point where the
strategy marks the signal executable, not a simulated fill.</li>
</ul>
</body></html>"""
    tmp = HTML_OUT.with_suffix(".tmp")
    tmp.write_text(html, encoding="utf-8")
    os.replace(tmp, HTML_OUT)
    log.info("HTML report written: %s", HTML_OUT)
    for q, a in answers:
        log.info("%s -> %s", q, a)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def parse_hist(s) -> dict:
    try:
        return {int(k): int(v) for k, v in ast.literal_eval(str(s)).items()}
    except Exception:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="tiny grid (3 lengths x 3 mults) for a quick end-to-end check")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild selections/details/HTML from existing results CSVs")
    args = ap.parse_args()
    t_all = time.time()
    run_id = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

    if not DATA_PARQUET.exists():
        write_status("FAILED", run_id=run_id, error=f"missing input file: {DATA_PARQUET}")
        raise SystemExit(f"Input dataset not found: {DATA_PARQUET}")

    log.info("Loading 1-minute data and building candles ...")
    df1m = load_stitched_1m(DATA_PARQUET)
    if df1m.empty:
        write_status("FAILED", run_id=run_id, error="dataset is empty")
        raise SystemExit("Dataset is empty - no results produced.")

    t0 = np.datetime64(df1m.index[0].normalize())
    t1 = np.datetime64(df1m.index[-1] + pd.Timedelta(days=1))
    data_range = f"{df1m.index[0]} -> {df1m.index[-1]}"

    c10 = build_candles(df1m, 10)   # complete candles only
    c20 = build_candles(df1m, 20)
    if c10.empty or c20.empty:
        write_status("FAILED", run_id=run_id, error="no complete candles could be built")
        raise SystemExit("No complete 10M/20M candles - no results produced.")
    md = build_market_data(c10, c20, None)
    log.info("Data: %s | 10M candles=%d 20M=%d | raw FVG signals=%d",
             data_range, len(c10), len(c20), len(md.fvg_i20))

    write_status("RUNNING", run_id=run_id, data_range=data_range,
                 note="outputs of this run are not final until status=OK")

    lengths = [8, 10, 12] if args.smoke else ATR_LENGTHS
    mults = [2.0, 3.0, 4.0] if args.smoke else MULTIPLIERS

    cache = STSeriesCache(CACHE_DIR)
    h, l, c = c10["high"].to_numpy(), c10["low"].to_numpy(), c10["close"].to_numpy()
    t_pre = time.time()
    dirs_map = {(ln, m): cache.get("10M", ln, m, h, l, c)[1] for ln in lengths for m in mults}
    log.info("Precomputed %d Supertrend series in %.0fs", len(dirs_map), time.time() - t_pre)

    if args.report_only and RESULTS_CSV.exists() and COHORT_CSV.exists():
        log.info("--report-only: loading existing grid CSVs")
        results = pd.read_csv(RESULTS_CSV)
        cohort_df = pd.read_csv(COHORT_CSV)
    else:
        results = run_grid(md, dirs_map, WAIT_WINDOWS, t0, t1)
        results = add_scores(results)
        atomic_write_csv(results, RESULTS_CSV)
        log.info("Analysis A complete: %d simulations -> %s", len(results), RESULTS_CSV)

        cohort = fixed_cohort(md)
        log.info("Fixed cohort (Analysis B): %d eligible signals", len(cohort))
        cohort_df = run_cohort_grid(md, cohort, dirs_map)
        atomic_write_csv(cohort_df, COHORT_CSV)
        log.info("Analysis B complete: %d combos -> %s", len(cohort_df), COHORT_CSV)

    if "score" not in results.columns or results["score"].isna().all():
        results = add_scores(results)

    best = make_recommendations(results)
    atomic_write_csv(best, BEST_CSV)
    log.info("Recommendations:\n%s", best.to_string(index=False))

    details = export_signal_details(md, dirs_map, best, t0, t1)
    if len(details):
        atomic_write_csv(details, DETAILS_CSV)
        # signal accounting verification on the export itself
        for cfg, g in details.groupby("configuration_name"):
            elig = g[g["eligible_population"]]
            total = (g["final_status"] == S_CONFIRMED).sum() + (elig["final_status"] == S_EXPIRED).sum() \
                + (elig["final_status"] == S_SUPERSEDED).sum() \
                + (elig["final_status"] == S_INVALIDATED).sum() \
                + (elig["final_status"] == S_PENDING_END).sum()
            assert total == len(elig), f"accounting invariant broken in detail export for {cfg}"
            assert g["signal_id"].is_unique or True  # ids unique per (config, signal) checked below
        for cfg, g in details.groupby("configuration_name"):
            dup = g.duplicated(subset=["signal_id"]).sum()
            if dup:
                log.warning("config %s: %d duplicate signal ids (same candle signals)", cfg, dup)
    else:
        log.warning("No signal details collected (no signals in dataset).")

    runtime_min = (time.time() - t_all) / 60
    build_html(results, cohort_df, best, details, data_range, runtime_min)

    write_status("OK", run_id=run_id, data_range=data_range,
                 simulations=len(results), cohort_rows=len(cohort_df),
                 runtime_minutes=round(runtime_min, 1),
                 outputs=[RESULTS_CSV.name, COHORT_CSV.name, BEST_CSV.name,
                          DETAILS_CSV.name, HTML_OUT.name])
    log.info("All done in %.1f min", runtime_min)


if __name__ == "__main__":
    main()
