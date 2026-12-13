#!/usr/bin/env python3
"""
optimizer.py

Dual-Supertrend (fast + slow) parameter optimizer for the 20M FVG strategy.

Pipeline per experiment:
  Stage 1 (per timeframe): score all fast x slow combos (42 x 63 = 2646) with a
           cheap proxy metric (next-candle directional agreement with coverage
           and flip penalties) and keep the top-K.
  Stage 2 (per experiment): full event-driven backtest of the K x K joint grid
           on the TRAIN period only.

Walk-forward:
  TRAIN      2021-01-01 -> 2024-01-01   (optimization)
  VALIDATION 2024-01-01 -> 2025-01-01   (stability selection)
  OOS        2025-01-01 -> end          (final evaluation, parameters frozen)

All Supertrend series are computed once per (timeframe, length, multiplier)
and cached on disk (supertrend.STSeriesCache) - experiments never recompute
each other's or their own indicator series.

No P&L metrics: the strategy defines no exits. Ranking uses signal quality:
confirmation rate balanced against signal frequency, plus confirmation delay.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from nifty_resample_engine import build_candles, load_stitched_1m, day_gap_report
from supertrend import STSeriesCache, classify_dual, INT_TO_COLOR
from backtester import MarketData, SimConfig, build_market_data, run_simulation

FAST_LENGTHS = [5, 7, 9, 10, 12, 14]
FAST_MULTS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
SLOW_LENGTHS = [10, 12, 14, 16, 20, 25, 30]
SLOW_MULTS = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]

ALL_LENGTHS = sorted(set(FAST_LENGTHS) | set(SLOW_LENGTHS))
ALL_MULTS = sorted(set(FAST_MULTS) | set(SLOW_MULTS))

TOP_K = 15               # stage-1 survivors per timeframe
STAGE2_VALIDATION_POOL = 10
MIN_TRAIN_CONFIRMED = 20
MIN_VAL_CONFIRMED = 8

TRAIN = (np.datetime64("2021-01-01"), np.datetime64("2024-01-01"))
VAL = (np.datetime64("2024-01-01"), np.datetime64("2025-01-01"))
OOS = (np.datetime64("2025-01-01"), np.datetime64("2026-10-22"))
FULL = (np.datetime64("2021-01-01"), np.datetime64("2026-10-22"))

EXPERIMENTS = {"A_10M_30M": 30, "B_10M_45M": 45, "C_10M_60M": 60}

BASE = Path(__file__).resolve().parent
DATA_PARQUET = BASE / "NIFTY_1M_STITCHED_2021_2026.parquet"
CACHE_DIR = BASE / "st_cache"


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
@dataclass
class CandleSet:
    c10: pd.DataFrame
    c20: pd.DataFrame
    htf: Dict[int, pd.DataFrame]   # tf_min -> candles
    gaps: pd.DataFrame


def load_candles() -> CandleSet:
    df1m = load_stitched_1m(DATA_PARQUET)
    c10 = build_candles(df1m, 10)
    c20 = build_candles(df1m, 20)
    htf = {tf: build_candles(df1m, tf) for tf in (30, 45, 60)}
    gaps = day_gap_report(df1m)
    return CandleSet(c10=c10, c20=c20, htf=htf, gaps=gaps)


# ---------------------------------------------------------------------------
# STAGE 1 - PROXY SCORING OF DUAL-ST COMBOS PER TIMEFRAME
# ---------------------------------------------------------------------------
def stage1_proxy_scores(df: pd.DataFrame, tf_name: str, cache: STSeriesCache,
                        fast_list: List[Tuple[int, float]],
                        slow_list: List[Tuple[int, float]]) -> pd.DataFrame:
    """
    Scores every fast x slow dual combination on one timeframe.
    Proxy = next-candle directional hit-rate x coverage - flip penalty.
    Used ONLY to prune the grid; final selection uses the real backtest.
    """
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()

    fast_dirs = {fp: cache.get(tf_name, fp[0], fp[1], h, l, c)[1] for fp in fast_list}
    slow_dirs = {sp: cache.get(tf_name, sp[0], sp[1], h, l, c)[1] for sp in slow_list}

    next_ret = np.empty(len(c))
    next_ret[:-1] = c[1:] - c[:-1]
    next_ret[-1] = 0.0
    ret_sign = np.sign(next_ret)

    rows = []
    for fp, sp in itertools.product(fast_list, slow_list):
        if fp == sp:
            continue  # degenerate: identical legs make the dual filter meaningless
        color = classify_dual(fast_dirs[fp], slow_dirs[sp])
        mask = color != 0
        coverage = float(mask.mean())
        if coverage < 0.2:
            continue
        hits = float((ret_sign[mask] * color[mask] > 0).mean())
        flips = float((np.diff(color) != 0).mean())
        score = hits * coverage - 0.1 * flips
        rows.append(dict(fast_len=fp[0], fast_mult=fp[1], slow_len=sp[0], slow_mult=sp[1],
                         proxy_score=score, hit_rate=hits, coverage=coverage, flip_rate=flips))
    out = pd.DataFrame(rows).sort_values("proxy_score", ascending=False).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# STAGE 2 - FULL BACKTEST OVER JOINT GRID (TRAIN PERIOD)
# ---------------------------------------------------------------------------
def combo_key(fl, fm, sl, sm) -> Tuple:
    return (int(fl), round(float(fm), 2), int(sl), round(float(sm), 2))


def dual_dirs(df: pd.DataFrame, tf_name: str, cache: STSeriesCache,
              fast: Tuple[int, float], slow: Tuple[int, float]) -> np.ndarray:
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    fd = cache.get(tf_name, fast[0], fast[1], h, l, c)[1]
    sd = cache.get(tf_name, slow[0], slow[1], h, l, c)[1]
    return classify_dual(fd, sd)


def composite_score(res: Dict) -> float:
    """Confirmation quality balanced against frequency; degenerate configs sink."""
    if res["confirmed_total"] < MIN_TRAIN_CONFIRMED:
        return -1.0
    return res["confirmation_pct"] * np.log1p(res["confirmed_total"]) - 0.05 * res["avg_delay_min"]


def stage2_grid(md: MarketData, dirs10: Dict[Tuple, np.ndarray], dirs_htf: Dict[Tuple, np.ndarray],
                top10: pd.DataFrame, tophtf: pd.DataFrame,
                wait_for_alignment: bool, period=TRAIN) -> pd.DataFrame:
    rows = []
    c10_combos = [combo_key(r.fast_len, r.fast_mult, r.slow_len, r.slow_mult) for r in top10.itertuples()]
    htf_combos = [combo_key(r.fast_len, r.fast_mult, r.slow_len, r.slow_mult) for r in tophtf.itertuples()]
    for ck, hk in itertools.product(c10_combos, htf_combos):
        cfg = SimConfig(st10_dirs=dirs10[ck], htf_dirs=dirs_htf[hk],
                        wait_for_alignment=wait_for_alignment)
        res = run_simulation(md, cfg, *period)
        rows.append(dict(
            st10_fast_len=ck[0], st10_fast_mult=ck[1], st10_slow_len=ck[2], st10_slow_mult=ck[3],
            htf_fast_len=hk[0], htf_fast_mult=hk[1], htf_slow_len=hk[2], htf_slow_mult=hk[3],
            score=composite_score(res),
            confirmed=res["confirmed_total"], rejected=res["rejected_total"],
            confirmation_pct=res["confirmation_pct"], avg_delay_min=res["avg_delay_min"],
            raw_total=res["raw_total"],
        ))
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
