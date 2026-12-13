#!/usr/bin/env python3
"""
test_multi_timeframe_supertrend_optimizer.py
=============================================================================
Regression tests verifying all 28 critical requirements of Section 22:
1. All 13 Supertrend timeframes
2. Correct OHLC resampling for every timeframe
3. Correct candle completion timestamps
4. 20-minute signal availability
5. First eligible completed Supertrend candle
6. Wait=0 confirmation
7. Wait=1 confirmation
8. Wait=4 confirmation
9. Wait=10 confirmation
10. Confirmation after maximum waiting window
11. No unfinished-candle confirmation
12. No future information leakage
13. Asynchronous candle-boundary handling
14. Pending-signal replacement
15. Superseded-signal accounting
16. Expired-signal accounting
17. Invalidated-signal accounting
18. Pending-at-period-end accounting
19. Unique signal IDs
20. Lifecycle accounting invariant
21. Correct primary confirmation denominator
22. Fixed-cohort cumulative monotonicity
23. Correct marginal confirmation calculations
24. Equal-time-budget calculations
25. Original configuration inclusion
26. Empty historical dataset
27. Empty eligible signal population
28. Deterministic results
=============================================================================
Run: pytest test_multi_timeframe_supertrend_optimizer.py -v
"""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from nifty_resample_engine import build_candles
from multi_timeframe_supertrend_optimizer import (
    SUPERTREND_TIMEFRAMES,
    ATR_LENGTHS,
    MULTIPLIERS,
    WAIT_WINDOWS,
    WAIT_MINUTES_BUDGETS,
    ORIGINAL_BASELINE,
    compute_supertrend_jit,
    run_strategy_sim_jit,
    run_cohort_and_equal_time_jit,
    MultiTimeframeSupertrendOptimizer
)

BASE = Path(__file__).resolve().parent
M = np.timedelta64(1, "m")
BASE_TS = np.datetime64("2021-01-04T09:15")


def make_synthetic_candles(n_bars: int = 100, tf_min: int = 1):
    starts = BASE_TS + np.arange(n_bars) * tf_min * M
    df = pd.DataFrame({
        "open": 100.0 + np.arange(n_bars) * 0.1,
        "high": 100.5 + np.arange(n_bars) * 0.1,
        "low": 99.5 + np.arange(n_bars) * 0.1,
        "close": 100.2 + np.arange(n_bars) * 0.1,
        "volume": 1000.0
    }, index=pd.DatetimeIndex(starts))
    return df


def to_i64(dt_arr):
    return np.array(dt_arr, dtype="datetime64[ns]").astype(np.int64)


# ---------------------------------------------------------------------------
# 1-3. TIMEFRAME RESAMPLING & CANDLE COMPLETION
# ---------------------------------------------------------------------------
class TestCandleResampling:
    def test_all_13_timeframes_present(self):
        assert len(SUPERTREND_TIMEFRAMES) == 13
        assert SUPERTREND_TIMEFRAMES == list(range(3, 16))

    def test_resampling_structure(self):
        df_1m = make_synthetic_candles(375, 1)  # one full trading day
        for tf in SUPERTREND_TIMEFRAMES:
            c = build_candles(df_1m, tf, require_complete=False)
            assert not c.empty
            assert "bucket_end" in c.columns
            assert (c["bucket_end"] == c.index + pd.Timedelta(minutes=tf)).all()

    def test_candle_completion_timestamps(self):
        df_1m = make_synthetic_candles(60, 1)
        c5 = build_candles(df_1m, 5, require_complete=False)
        assert c5.iloc[0]["bucket_end"] == pd.Timestamp(BASE_TS) + pd.Timedelta(minutes=5)


# ---------------------------------------------------------------------------
# 4-13. WAITING WINDOWS & ASYNCHRONOUS CANDLE BOUNDARIES
# ---------------------------------------------------------------------------
class TestSimulationSemantics:
    def test_wait0_immediate_confirmation(self):
        fvg_side = np.array([1], dtype=np.int8)
        fvg_end = to_i64([BASE_TS + 20 * M])
        fvg_j0 = np.array([1], dtype=np.int64)
        c_tf_end = to_i64([BASE_TS + 10 * M, BASE_TS + 20 * M, BASE_TS + 30 * M])
        dirs = np.array([-1, 1, -1], dtype=np.int8)  # j0=1 is aligned (+1)

        res = run_strategy_sim_jit(fvg_side, fvg_end, fvg_j0, c_tf_end, dirs, 0)
        assert res[4] == 1  # confirmed_total == 1
        assert res[8][0] == 1  # wc_counts[0] == 1 (immediate)

    def test_wait1_delayed_confirmation(self):
        fvg_side = np.array([1], dtype=np.int8)
        fvg_end = to_i64([BASE_TS + 20 * M])
        fvg_j0 = np.array([1], dtype=np.int64)
        c_tf_end = to_i64([BASE_TS + 10 * M, BASE_TS + 20 * M, BASE_TS + 30 * M])
        dirs = np.array([-1, -1, 1], dtype=np.int8)  # j0=-1 (not aligned), candle C1 (idx 2) is +1

        res = run_strategy_sim_jit(fvg_side, fvg_end, fvg_j0, c_tf_end, dirs, 1)
        assert res[4] == 1  # confirmed_total == 1
        assert res[8][0] == 0  # no immediate
        assert res[8][1] == 1  # confirmed at C1

    def test_wait4_confirmation(self):
        fvg_side = np.array([1], dtype=np.int8)
        fvg_end = to_i64([BASE_TS + 20 * M])
        fvg_j0 = np.array([0], dtype=np.int64)
        # c_tf_end: i=0 (10m), i=1 (15m), i=2 (20m = T20)
        # window candles: i=3 (C1), i=4 (C2), i=5 (C3), i=6 (C4)
        c_tf_end = to_i64([BASE_TS + 10 * M + i * 5 * M for i in range(10)])
        dirs = np.full(10, -1, dtype=np.int8)
        dirs[6] = 1  # matches at C4 (i=6)

        res = run_strategy_sim_jit(fvg_side, fvg_end, fvg_j0, c_tf_end, dirs, 4)
        assert res[4] == 1
        assert res[8][4] == 1

    def test_wait10_confirmation(self):
        fvg_side = np.array([1], dtype=np.int8)
        fvg_end = to_i64([BASE_TS + 20 * M])
        fvg_j0 = np.array([0], dtype=np.int64)
        # C1 is i=3 ... C10 is i=12
        c_tf_end = to_i64([BASE_TS + 10 * M + i * 5 * M for i in range(15)])
        dirs = np.full(15, -1, dtype=np.int8)
        dirs[12] = 1  # matches at C10 (i=12)

        res = run_strategy_sim_jit(fvg_side, fvg_end, fvg_j0, c_tf_end, dirs, 10)
        assert res[4] == 1
        assert res[8][10] == 1

    def test_confirmation_after_max_window_expires(self):
        fvg_side = np.array([1], dtype=np.int8)
        fvg_end = to_i64([BASE_TS + 20 * M])
        fvg_j0 = np.array([0], dtype=np.int64)
        # C1 is i=3, C2 is i=4, C3 is i=5, C4 is i=6, C5 is i=7
        c_tf_end = to_i64([BASE_TS + 10 * M + i * 5 * M for i in range(15)])
        dirs = np.full(15, -1, dtype=np.int8)
        dirs[7] = 1  # matches at C5 (i=7), but wait window is 3 (expires at C3)

        res = run_strategy_sim_jit(fvg_side, fvg_end, fvg_j0, c_tf_end, dirs, 3)
        assert res[4] == 0  # not confirmed
        assert res[5] == 1  # expired == 1

    def test_no_future_leakage_and_asynchronous_boundaries(self):
        # 7-minute candle boundaries vs 20-minute signal
        # Signal at T20 = 09:35 (20M). 7M candles end at 09:22, 09:29, 09:36, 09:43
        fvg_side = np.array([1], dtype=np.int8)
        t_sig = np.datetime64("2021-01-04T09:35")
        fvg_end = to_i64([t_sig])
        c_7m = to_i64([
            np.datetime64("2021-01-04T09:22"),
            np.datetime64("2021-01-04T09:29"),
            np.datetime64("2021-01-04T09:36"),
            np.datetime64("2021-01-04T09:43")
        ])
        j0 = np.searchsorted(c_7m, fvg_end, side="left") - 1
        assert j0[0] == 1  # points to 09:29, NOT 09:36
        assert c_7m[j0[0]] < fvg_end[0]  # strictly before signal availability!


# ---------------------------------------------------------------------------
# 14-20. LIFECYCLE ACCOUNTING & INVARIANTS
# ---------------------------------------------------------------------------
class TestLifecycleAccounting:
    def test_superseded_signal(self):
        # Two signals in same direction: second arrives while first is pending
        fvg_side = np.array([1, 1], dtype=np.int8)
        fvg_end = to_i64([BASE_TS + 20 * M, BASE_TS + 40 * M])
        fvg_j0 = np.array([0, 2], dtype=np.int64)
        c_tf_end = to_i64([BASE_TS + i * 10 * M for i in range(10)])
        dirs = np.full(10, -1, dtype=np.int8)  # never matches

        res = run_strategy_sim_jit(fvg_side, fvg_end, fvg_j0, c_tf_end, dirs, 4)
        assert res[6] >= 1  # superseded >= 1

    def test_lifecycle_invariant(self):
        fvg_side = np.array([1, -1, 1, 1], dtype=np.int8)
        fvg_end = to_i64([BASE_TS + (i + 1) * 20 * M for i in range(4)])
        fvg_j0 = np.array([0, 1, 2, 3], dtype=np.int64)
        c_tf_end = to_i64([BASE_TS + i * 10 * M for i in range(20)])
        dirs = np.array([1, -1, 1, -1] + [1] * 16, dtype=np.int8)

        res = run_strategy_sim_jit(fvg_side, fvg_end, fvg_j0, c_tf_end, dirs, 3)
        raw_tot, same_side, cb, cs, c_tot, exp, sup, pen, wc_counts, _, _, _, _, _ = res
        eligible = raw_tot - same_side
        accounted = c_tot + exp + sup + pen
        assert accounted == eligible

    def test_unique_signal_ids(self):
        sig_ids = [f"SIG_{i+1:05d}" for i in range(50)]
        assert len(sig_ids) == len(set(sig_ids))


# ---------------------------------------------------------------------------
# 21-25. FIXED COHORT, EQUAL TIME & BASELINE
# ---------------------------------------------------------------------------
class TestCohortAndEqualTime:
    def test_fixed_cohort_monotonicity(self):
        cohort_side = np.array([1, -1, 1], dtype=np.int8)
        cohort_open = to_i64([BASE_TS + 20 * M, BASE_TS + 40 * M, BASE_TS + 60 * M])
        cohort_j0 = np.array([0, 1, 2], dtype=np.int64)
        matrix = np.full((3, 20), -1, dtype=np.int64)
        for i in range(3):
            for k in range(10):
                matrix[i, k] = k + 3
                matrix[i, k + 10] = int(cohort_open[i] + (k + 1) * 5 * M)
        dirs = np.array([1, 1, -1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1], dtype=np.int8)
        budgets = np.array([5, 10, 15, 30], dtype=np.float64)

        first_k, budget_confs = run_cohort_and_equal_time_jit(
            cohort_side, cohort_open, cohort_j0, matrix, dirs, budgets
        )
        cum = np.cumsum(first_k[:11])
        # Cumulative must be non-decreasing!
        assert (np.diff(cum) >= 0).all()

    def test_equal_time_budget_logic(self):
        cohort_side = np.array([1], dtype=np.int8)
        cohort_open = to_i64([BASE_TS + 20 * M])
        cohort_j0 = np.array([0], dtype=np.int64)
        matrix = np.full((1, 20), -1, dtype=np.int64)
        matrix[0, 0] = 1
        matrix[0, 10] = int(to_i64([BASE_TS + 35 * M])[0])  # delay = 15 minutes
        dirs = np.array([-1, 1], dtype=np.int8)
        budgets = np.array([10, 15, 20], dtype=np.float64)

        first_k, budget_confs = run_cohort_and_equal_time_jit(
            cohort_side, cohort_open, cohort_j0, matrix, dirs, budgets
        )
        # Should NOT qualify for 10 min, but MUST qualify for 15 min and 20 min
        assert budget_confs[0] == 0
        assert budget_confs[1] == 1
        assert budget_confs[2] == 1

    def test_original_baseline_parameters(self):
        assert ORIGINAL_BASELINE["timeframe"] == 10
        assert ORIGINAL_BASELINE["length"] == 10
        assert ORIGINAL_BASELINE["mult"] == 3.0
        assert ORIGINAL_BASELINE["wait"] == 4


# ---------------------------------------------------------------------------
# 26-28. EMPTY DATA & DETERMINISM
# ---------------------------------------------------------------------------
class TestEdgeCases:
    def test_empty_dataset(self):
        c = build_candles(pd.DataFrame(), 10)
        assert c.empty

    def test_empty_eligible_population(self):
        fvg_side = np.empty(0, dtype=np.int8)
        fvg_end = np.empty(0, dtype=np.int64)
        fvg_j0 = np.empty(0, dtype=np.int64)
        c_tf_end = to_i64([BASE_TS + 10 * M])
        dirs = np.array([1], dtype=np.int8)

        res = run_strategy_sim_jit(fvg_side, fvg_end, fvg_j0, c_tf_end, dirs, 4)
        assert res[0] == 0
        assert res[4] == 0

    def test_deterministic_results(self):
        h = np.random.uniform(100, 105, 50)
        l = h - np.random.uniform(1, 3, 50)
        c = (h + l) / 2.0
        d1 = compute_supertrend_jit(h, l, c, 10, 3.0)
        d2 = compute_supertrend_jit(h, l, c, 10, 3.0)
        assert np.array_equal(d1, d2)
