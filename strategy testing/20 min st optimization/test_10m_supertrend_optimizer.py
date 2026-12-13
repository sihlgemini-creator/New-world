#!/usr/bin/env python3
"""
test_10m_supertrend_optimizer.py

Regression tests for 10m_supertrend_optimizer_fixed.py and its use of
backtester.run_simulation. Synthetic MarketData is constructed directly so
Supertrend direction series and FVG positions are fully controlled.

Run:  python -m pytest test_10m_supertrend_optimizer.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# module name starts with a digit -> import via importlib
import importlib.util
from pathlib import Path

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("opt10m_fixed", BASE / "10m_supertrend_optimizer_fixed.py")
opt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(opt)

from backtester import MarketData, SimConfig, run_simulation, R_SAME_SIDE, R_BASELINE_TIMEOUT
from nifty_resample_engine import build_candles
from supertrend import STSeriesCache, data_fingerprint

M = np.timedelta64(1, "m")
BASE_TS = np.datetime64("2021-01-04T09:15")


# ---------------------------------------------------------------------------
# SYNTHETIC MARKET DATA
# ---------------------------------------------------------------------------
def make_md(n20: int = 8, n10_extra: int = 30, fvg=((2, 1),)) -> MarketData:
    """Synthetic candles: 10M candles at 09:15+10i; 20M candle i ends with
    10M candle 2i+1. FVG signals are placed at the given 20M indices/directions
    (MarketData is constructed directly - detect_fvg_events is not involved)."""
    n10 = 2 * n20 + n10_extra
    c10_start = BASE_TS + np.arange(n10) * 10 * M
    c10_end = c10_start + 10 * M
    c10_close = 100.0 + np.arange(n10) * 0.1

    c20_start = c10_start[0:2 * n20:2]
    c20_end = c10_end[1:2 * n20:2]
    ones = np.full(n20, 100.0)

    fvg_i20 = np.array([i for i, _ in fvg], dtype=np.int64)
    fvg_dir = np.array([d for _, d in fvg], dtype=np.int8)
    fvg_open_time = c20_end[fvg_i20] if len(fvg_i20) else np.array([], dtype="datetime64[ns]")

    idx10_before = (np.searchsorted(c10_end, fvg_open_time, side="left") - 1).astype(np.int64)
    idx10_after = np.searchsorted(c10_end, fvg_open_time, side="left").astype(np.int64)

    return MarketData(
        c10_start=c10_start, c10_end=c10_end, c10_close=c10_close,
        c20_start=c20_start, c20_end=c20_end,
        c20_open=ones.copy(), c20_high=ones.copy(), c20_low=ones.copy(), c20_close=ones.copy(),
        htf_end=np.array([], dtype="datetime64[ns]"),
        fvg_i20=fvg_i20, fvg_dir=fvg_dir,
        idx10_before_fvg=idx10_before, idx10_at_or_after_fvg=idx10_after,
        idx_htf_at_fvg=np.full(len(fvg_i20), -1, dtype=np.int64),
        idx_htf_at_c10=np.full(n10, -1, dtype=np.int64),
    )


def run(md, dirs, wait, collect=False, t0=None, t1=None):
    t0 = t0 if t0 is not None else md.c20_start[0] if len(md.c20_start) else BASE_TS
    t1 = t1 if t1 is not None else (md.c10_end[-1] + 10 * M if len(md.c10_end) else BASE_TS + 10 * M)
    return run_simulation(md, SimConfig(np.asarray(dirs, dtype=np.int8), None,
                                        confirm_window=wait, collect_events=collect), t0, t1)


def j0_of(md, fp=0):
    """Index of the last completed 10M candle strictly before the signal open."""
    return int(md.idx10_before_fvg[fp])


def ck_of(md, fp, k):
    """Index of window candle Ck (k>=1) for signal fp: first 10M candle whose
    end is strictly after the signal open, plus k-1."""
    t20 = md.c20_end[md.fvg_i20[fp]]
    return int(np.searchsorted(md.c10_end, t20, side="right")) + (k - 1)


# ---------------------------------------------------------------------------
# 1-5. WAITING WINDOW SEMANTICS
# ---------------------------------------------------------------------------
class TestWaitWindows:
    def test_wait0_immediate_confirmation(self):
        md = make_md(fvg=((2, 1),))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        dirs[j0_of(md)] = 1                       # aligned at the signal event
        res = run(md, dirs, 0)
        assert res["confirmed_total"] == 1
        assert res["confirm_wc_hist"] == {0: 1}
        assert res["rejection_reasons"].get(R_BASELINE_TIMEOUT, 0) == 0

    def test_wait0_misaligned_expires_at_once(self):
        md = make_md(fvg=((2, 1),))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)   # never aligned
        res = run(md, dirs, 0)
        assert res["confirmed_total"] == 0
        assert res["rejection_reasons"].get(R_BASELINE_TIMEOUT) == 1
        assert res["pending_open"] == 0            # no pending state with W=0

    def test_wait1_allows_exactly_one_additional_candle(self):
        md = make_md(fvg=((2, 1),))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        dirs[ck_of(md, 0, 1)] = 1                  # aligned on C1
        res = run(md, dirs, 1)
        assert res["confirmed_total"] == 1 and res["confirm_wc_hist"] == {1: 1}

    def test_wait1_does_not_allow_candle_2(self):
        md = make_md(fvg=((2, 1),))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        dirs[ck_of(md, 0, 2)] = 1                  # aligned only on C2
        res = run(md, dirs, 1)
        assert res["confirmed_total"] == 0
        assert res["rejection_reasons"].get(R_BASELINE_TIMEOUT) == 1

    def test_wait4_allows_exactly_four_additional_candles(self):
        md = make_md(fvg=((2, 1),))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        dirs[ck_of(md, 0, 4)] = 1                  # aligned on C4
        assert run(md, dirs, 4)["confirm_wc_hist"] == {4: 1}
        # same setup with window 3 must expire
        assert run(md, dirs, 3)["confirmed_total"] == 0

    def test_wait10_allows_exactly_ten_additional_candles(self):
        md = make_md(fvg=((2, 1),))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        dirs[ck_of(md, 0, 10)] = 1                 # aligned on C10
        assert run(md, dirs, 10)["confirm_wc_hist"] == {10: 1}
        # C11 is beyond the window even with W=10
        dirs2 = np.full(len(md.c10_end), -1, dtype=np.int8)
        dirs2[ck_of(md, 0, 11)] = 1
        assert run(md, dirs2, 10)["confirmed_total"] == 0

    def test_signal_boundary_candle_not_counted(self):
        """The 10M candle completing exactly at the 20M boundary is not yet
        processed at signal time (20M-before-10M tie ordering) and must NOT be
        used - neither for the immediate check nor as window candle C1."""
        md = make_md(fvg=((2, 1),))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        t20 = md.c20_end[md.fvg_i20[0]]
        boundary_idx = int(np.searchsorted(md.c10_end, t20, side="left"))  # end == T20
        assert md.c10_end[boundary_idx] == t20
        dirs[boundary_idx] = 1                     # aligned ONLY on the boundary candle
        res = run(md, dirs, 1, collect=True)
        assert res["confirmed_total"] == 0         # must not confirm from it


# ---------------------------------------------------------------------------
# 6. NO UNFINISHED CANDLES
# ---------------------------------------------------------------------------
class TestCompletedCandlesOnly:
    def test_incomplete_bucket_excluded_by_resampler(self):
        idx = pd.date_range("2021-01-04 09:15", periods=375, freq="1min")
        df = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
                          index=idx)
        df_missing = df.drop(index=idx[37])        # one missing 1-min bar
        c10_full = build_candles(df, 10)
        c10_gap = build_candles(df_missing, 10)
        assert len(c10_gap) == len(c10_full) - 1   # the damaged bucket is dropped
        damaged_start = idx[30]                    # bucket 09:45 (bars 30..39)
        assert damaged_start not in c10_gap.index

    def test_confirmations_only_at_completed_candle_ends(self):
        md = make_md(fvg=((2, 1), (4, -1), (6, 1)))
        rng = np.random.RandomState(7)
        dirs = rng.choice([-1, 1], size=len(md.c10_end)).astype(np.int8)
        res = run(md, dirs, 10, collect=True)
        c10_ends = set(md.c10_end.tolist())
        c20_ends = set(md.c20_end.tolist())
        for e in res["events"]:
            if e["decision"] == "EXECUTED":
                if e["execution_type"] == "IMMEDIATE":
                    assert e["confirmation_time"] in c20_ends  # at the signal event
                else:
                    assert e["confirmation_time"] in c10_ends  # at a completed 10M close


# ---------------------------------------------------------------------------
# 7. IMMEDIATE / DELAYED CLASSIFICATION
# ---------------------------------------------------------------------------
class TestClassification:
    def test_immediate_vs_delayed_labels(self):
        md = make_md(fvg=((2, 1), (5, -1)))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        dirs[j0_of(md, 0)] = 1                     # signal 0: immediate
        dirs[j0_of(md, 1)] = 1                     # signal 1 (SELL): misaligned at event
        dirs[ck_of(md, 1, 1)] = 1                  # still misaligned on C1
        dirs[ck_of(md, 1, 2)] = -1                 # signal 1: delayed at C2
        res = run(md, dirs, 4, collect=True)
        execs = [e for e in res["events"] if e["decision"] == "EXECUTED"]
        assert len(execs) == 2
        by_time = sorted(execs, key=lambda e: e["signal_time"])
        assert by_time[0]["execution_type"] == "IMMEDIATE" and by_time[0]["confirmation_candles"] == 0
        assert by_time[1]["execution_type"] == "DELAYED" and by_time[1]["confirmation_candles"] == 2

    def test_expired_classification(self):
        md = make_md(fvg=((2, 1),))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        res = run(md, dirs, 4, collect=True)
        ev = [e for e in res["events"] if e["decision"] == "REJECTED"]
        assert len(ev) == 1 and ev[0]["rejection_reason"] == R_BASELINE_TIMEOUT
        rows = opt.events_to_detail_rows(res["events"], "T", 10, 3.0, 4)
        assert rows[0]["final_status"] == opt.S_EXPIRED


# ---------------------------------------------------------------------------
# 8-9. PENDING REPLACEMENT / SUPERSESSION
# ---------------------------------------------------------------------------
class TestSupersession:
    def test_opposite_signal_supersedes_pending(self):
        md = make_md(fvg=((2, 1), (3, -1)))
        dirs = np.full(len(md.c10_end), 1, dtype=np.int8)   # BUY-friendly: first pends? no...
        # make first signal misaligned at its event so it goes pending
        dirs[j0_of(md, 0)] = -1
        dirs[ck_of(md, 0, 1)] = -1                 # stays misaligned until superseded
        res = run(md, dirs, 4, collect=True)
        assert res["superseded"] == 1
        sup = [e for e in res["events"] if e["decision"] == "SUPERSEDED"]
        assert len(sup) == 1
        assert "Superseded by newer SELL FVG signal" in sup[0]["rejection_reason"]

    def test_same_side_refresh_supersedes_too(self):
        md = make_md(fvg=((2, 1), (3, 1)))         # same side while pending -> refresh
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        res = run(md, dirs, 4, collect=True)
        assert res["superseded"] == 1              # old pending replaced, never dropped
        assert res["confirmed_total"] == 0

    def test_superseded_accounting_in_detail_rows(self):
        md = make_md(fvg=((2, 1), (3, -1)))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        res = run(md, dirs, 4, collect=True)
        rows = opt.events_to_detail_rows(res["events"], "T", 10, 3.0, 4)
        sup = [r for r in rows if r["final_status"] == opt.S_SUPERSEDED]
        assert len(sup) == 1
        assert sup[0]["superseded_by_signal_id"].startswith("NIFTY_20M_SELL_")


# ---------------------------------------------------------------------------
# 10-11. EXPIRY AND PENDING-AT-PERIOD-END
# ---------------------------------------------------------------------------
class TestTerminalStates:
    def test_pending_at_period_end(self):
        md = make_md(fvg=((2, 1),))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        t1 = md.c20_end[md.fvg_i20[0]] + 15 * M    # cut period mid-window
        res = run(md, dirs, 10, collect=True, t1=t1)
        assert res["pending_open"] == 1
        assert res["confirmed_total"] == 0
        unc = [e for e in res["events"] if e["decision"] == "UNCONFIRMED"]
        assert len(unc) == 1
        rows = opt.events_to_detail_rows(res["events"], "T", 10, 3.0, 10)
        assert rows[0]["final_status"] == opt.S_PENDING_END

    def test_expired_accounting(self):
        md = make_md(fvg=((2, 1),))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        res = run(md, dirs, 4)
        row = opt.accounting_row(10, 3.0, 4, res)
        assert row["expired"] == 1 and row["confirmed_total"] == 0
        assert row["eligible_signals"] == 1


# ---------------------------------------------------------------------------
# 12-14. IDS, INVARIANT, DENOMINATOR
# ---------------------------------------------------------------------------
class TestAccounting:
    def test_unique_signal_ids(self):
        md = make_md(n20=30, fvg=tuple((i, 1 if i % 2 == 0 else -1) for i in range(2, 28)))
        rng = np.random.RandomState(3)
        dirs = rng.choice([-1, 1], size=len(md.c10_end)).astype(np.int8)
        res = run(md, dirs, 10, collect=True)
        rows = opt.events_to_detail_rows(res["events"], "T", 10, 3.0, 10)
        ids = [r["signal_id"] for r in rows]
        assert len(ids) == len(set(ids))

    @pytest.mark.parametrize("wait", opt.WAIT_WINDOWS)
    def test_accounting_invariant_all_windows(self, wait):
        md = make_md(n20=40, n10_extra=25,
                     fvg=tuple((i, 1 if i % 2 == 0 else -1) for i in range(2, 38)))
        rng = np.random.RandomState(11)
        dirs = rng.choice([-1, 1], size=len(md.c10_end)).astype(np.int8)
        res = run(md, dirs, wait)
        row = opt.accounting_row(10, 3.0, wait, res)
        assert row["accounting_invariant_ok"]
        assert (row["confirmed_total"] + row["expired"] + row["superseded"]
                + row["invalidated"] + row["pending_at_end"]) == row["eligible_signals"]
        assert row["eligible_signals"] + row["rejected_alternating"] == row["raw_fvg_signals"]

    def test_confirmation_denominator_is_eligible(self):
        md = make_md(fvg=((2, 1), (3, -1)))
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        dirs[j0_of(md, 1)] = -1                    # second signal confirms immediately
        res = run(md, dirs, 4)
        row = opt.accounting_row(10, 3.0, 4, res)
        # eligible = confirmed(1) + superseded(1); expired = 0
        assert row["eligible_signals"] == 2
        assert row["confirmation_pct"] == pytest.approx(50.0)
        assert row["resolved_confirmation_pct"] == pytest.approx(100.0)

    def test_optimizer_backtester_count_agreement(self):
        """Detail export derived from events must reproduce the simulation counters."""
        md = make_md(n20=40, n10_extra=25,
                     fvg=tuple((i, 1 if i % 2 == 0 else -1) for i in range(2, 38)))
        rng = np.random.RandomState(5)
        dirs = rng.choice([-1, 1], size=len(md.c10_end)).astype(np.int8)
        res = run(md, dirs, 6, collect=True)
        rows = opt.events_to_detail_rows(res["events"], "T", 10, 3.0, 6)
        d = pd.DataFrame(rows)
        assert int((d["final_status"] == opt.S_CONFIRMED).sum()) == res["confirmed_total"]
        assert int((d["final_status"] == opt.S_SUPERSEDED).sum()) == res["superseded"]
        assert int((d["final_status"] == opt.S_PENDING_END).sum()) == res["pending_open"]
        n_expired = int((d["final_status"] == opt.S_EXPIRED).sum())
        assert n_expired == res["rejection_reasons"].get(R_BASELINE_TIMEOUT, 0)
        n_alt = int((d["final_status"] == opt.S_REJECTED_ALT).sum())
        assert n_alt == res["rejected_same_side"]


# ---------------------------------------------------------------------------
# 15-16. FIXED-COHORT ANALYSIS
# ---------------------------------------------------------------------------
class TestFixedCohort:
    def _cohort_md(self):
        # alternating signals -> all kept by the pure alternating filter
        return make_md(n20=8, n10_extra=30, fvg=((2, 1), (3, -1), (5, 1)))

    def test_cohort_equals_wait0_eligible_population(self):
        md = make_md(n20=30, fvg=tuple((i, 1 if i % 3 else -1) for i in range(2, 28)))
        cohort = opt.fixed_cohort(md)
        res = run(md, np.full(len(md.c10_end), -1, dtype=np.int8), 0)
        eligible_w0 = res["raw_total"] - res["rejected_same_side"]
        assert len(cohort) == eligible_w0

    def test_first_confirmation_distribution_exact(self):
        md = self._cohort_md()
        dirs = np.full(len(md.c10_end), 1, dtype=np.int8)
        # signal0 BUY i20=2: immediate at j0
        # signal1 SELL i20=3: first match at C3
        dirs[j0_of(md, 1)] = 1
        dirs[ck_of(md, 1, 1)] = 1
        dirs[ck_of(md, 1, 2)] = 1
        dirs[ck_of(md, 1, 3)] = -1
        # signal2 BUY i20=5: never matches (all its window candles forced to -1)
        for k in range(1, 11):
            dirs[ck_of(md, 2, k)] = -1
        dirs[j0_of(md, 2)] = -1
        cohort = opt.fixed_cohort(md)
        dist = opt.cohort_analysis_for_dirs(md, cohort, dirs)
        assert dist["first_conf_at_0"] == 1
        assert dist["first_conf_at_3"] == 1
        assert dist["never_confirmed"] == 1
        assert dist["insufficient_future_candles"] == 0

    def test_censoring_when_insufficient_future_candles(self):
        md = make_md(n20=8, n10_extra=2, fvg=((7, 1),))   # signal near data end
        dirs = np.full(len(md.c10_end), -1, dtype=np.int8)
        cohort = opt.fixed_cohort(md)
        dist = opt.cohort_analysis_for_dirs(md, cohort, dirs)
        assert dist["insufficient_future_candles"] == 1
        assert dist["never_confirmed"] == 0

    def test_cumulative_monotonicity(self):
        md = make_md(n20=30, fvg=tuple((i, 1 if i % 2 == 0 else -1) for i in range(2, 28)))
        rng = np.random.RandomState(21)
        dirs = rng.choice([-1, 1], size=len(md.c10_end)).astype(np.int8)
        df = opt.run_cohort_grid(md, opt.fixed_cohort(md), {(10, 3.0): dirs})
        r = df.iloc[0]
        cums = [int(r[f"cohort_cum_confirmed_w{w}"]) for w in opt.WAIT_WINDOWS]
        assert all(b >= a for a, b in zip(cums, cums[1:]))

    def test_marginal_counts_correct(self):
        md = self._cohort_md()
        dirs = np.full(len(md.c10_end), 1, dtype=np.int8)
        dirs[j0_of(md, 1)] = 1
        dirs[ck_of(md, 1, 1)] = 1
        dirs[ck_of(md, 1, 2)] = 1
        dirs[ck_of(md, 1, 3)] = -1
        for k in range(1, 11):
            dirs[ck_of(md, 2, k)] = -1
        dirs[j0_of(md, 2)] = -1
        df = opt.run_cohort_grid(md, opt.fixed_cohort(md), {(10, 3.0): dirs})
        r = df.iloc[0]
        assert r["cohort_cum_confirmed_w0"] == 1
        assert r["cohort_cum_confirmed_w3"] == 2
        assert r["cohort_cum_confirmed_w10"] == 2
        assert r["cohort_marginal_w1"] == 0
        assert r["cohort_marginal_w3"] == 1
        assert r["cohort_marginal_w4"] == 0


# ---------------------------------------------------------------------------
# 17. ORIGINAL CONFIG / RECOMMENDATIONS
# ---------------------------------------------------------------------------
def fake_row(ln, m, w, eligible=200, confirmed=100, expired=60, superseded=40,
             immediate=80, delay=10.0, status="OK"):
    conf_pct = round(100.0 * confirmed / eligible, 2) if eligible else float("nan")
    res_pct = round(100.0 * confirmed / max(1, confirmed + expired), 2)
    wl, wh = opt.wilson_interval(confirmed, eligible)
    row = dict(
        period="FULL", atr_length=ln, multiplier=m, wait_candles=w,
        raw_fvg_signals=eligible + 20, rejected_alternating=20,
        eligible_signals=eligible, confirmed_total=confirmed,
        immediate_confirmed=immediate, delayed_confirmed=confirmed - immediate,
        expired=expired, superseded=superseded, invalidated=0, pending_at_end=0,
        confirmation_pct=conf_pct, resolved_confirmation_pct=res_pct,
        wilson_low_pct=wl, wilson_high_pct=wh,
        avg_wait_candles=delay / 10.0, median_wait_candles=0.0, avg_delay_min=delay,
        confirmed_buy=confirmed // 2, confirmed_sell=confirmed - confirmed // 2,
        supersession_pct=round(100.0 * superseded / eligible, 2),
        first_conf_at="{}", accounting_invariant_ok=True, status=status,
    )
    for k in range(11):
        row[f"conf_at_{k}"] = 0
    return row


class TestRecommendations:
    def _grid(self):
        rows = []
        for ln in (8, 10, 12):
            for m in (2.0, 3.0):
                for w in opt.WAIT_WINDOWS:
                    conf = 100 + (ln - 8) * 5 + int(m) + w   # monotone in all params
                    rows.append(fake_row(ln, m, w, confirmed=conf,
                                         immediate=min(conf, 90), expired=60,
                                         superseded=200 - conf - 60, delay=float(w)))
        # original present with mid stats
        return opt.add_scores(pd.DataFrame(rows))

    def test_original_config_included(self):
        best = opt.make_recommendations(self._grid())
        o = best[best["recommendation"] == "ORIGINAL_BASELINE"]
        assert len(o) == 1
        assert (int(o.iloc[0]["atr_length"]), float(o.iloc[0]["multiplier"]),
                int(o.iloc[0]["wait_candles"])) == (10, 3.0, 4)

    def test_fast_uses_window_at_most_1(self):
        best = opt.make_recommendations(self._grid())
        f = best[best["recommendation"] == "FAST"]
        assert len(f) == 1 and int(f.iloc[0]["wait_candles"]) <= 1

    def test_max_confirmation_picks_most_confirmed(self):
        best = opt.make_recommendations(self._grid())
        mx = best[best["recommendation"] == "MAX_CONFIRMATION"].iloc[0]
        assert int(mx["atr_length"]) == 12 and float(mx["multiplier"]) == 3.0
        assert int(mx["wait_candles"]) == 10
        assert "delay" in mx["note"].lower()

    def test_vacuous_combos_not_recommended(self):
        rows = self._grid()
        # make one combo vacuous: at wait=0 everything confirms immediately
        mask = (rows["atr_length"] == 12) & (rows["multiplier"] == 3.0)
        rows.loc[mask, "immediate_confirmed"] = rows.loc[mask, "eligible_signals"]
        rows.loc[mask, "confirmed_total"] = rows.loc[mask, "eligible_signals"]
        rows.loc[mask, "confirmation_pct"] = 100.0
        rows = opt.add_scores(rows.drop(columns=["vacuous_filter", "score"], errors="ignore"))
        assert rows.loc[mask, "vacuous_filter"].all()
        best = opt.make_recommendations(rows)
        for name in ("FAST", "BALANCED", "MAX_CONFIRMATION"):
            r = best[best["recommendation"] == name]
            if len(r):
                assert not (int(r.iloc[0]["atr_length"]) == 12
                            and float(r.iloc[0]["multiplier"]) == 3.0)

    def test_tie_is_disclosed(self):
        rows = pd.DataFrame([
            fake_row(8, 2.0, 4, confirmed=150, delay=5.0),
            fake_row(8, 2.0, 5, confirmed=150, delay=5.0),   # identical stats
        ])
        rows = opt.add_scores(rows)
        best = opt.make_recommendations(rows)
        b = best[best["recommendation"] == "BALANCED"].iloc[0]
        assert "tied" in b["note"].lower()


# ---------------------------------------------------------------------------
# 18-19. MISSING / EMPTY DATA
# ---------------------------------------------------------------------------
class TestMissingData:
    def test_empty_market_data(self):
        md = make_md(n20=0, n10_extra=0, fvg=())
        res = run(md, np.array([], dtype=np.int8), 4)
        assert res["raw_total"] == 0 and res["confirmed_total"] == 0
        row = opt.accounting_row(10, 3.0, 4, res)
        assert row["status"] == "NO_SIGNALS"
        assert row["eligible_signals"] == 0
        assert row["accounting_invariant_ok"]      # 0 == 0, nothing hidden
        assert pd.isna(row["confirmation_pct"])    # not a misleading zero

    def test_empty_events_detail_export(self):
        rows = opt.events_to_detail_rows([], "T", 10, 3.0, 4)
        assert rows == []

    def test_recommendations_with_no_eligible_candidates(self):
        rows = pd.DataFrame([fake_row(10, 3.0, 4, confirmed=1)])  # below MIN_CONFIRMED
        rows = opt.add_scores(rows)
        best = opt.make_recommendations(rows)
        # original baseline still reported even when nothing is recommendable
        assert "ORIGINAL_BASELINE" in set(best["recommendation"])
        assert "BALANCED" not in set(best["recommendation"])

    def test_wilson_interval_edge_cases(self):
        lo, hi = opt.wilson_interval(0, 0)
        assert pd.isna(lo) and pd.isna(hi)
        lo, hi = opt.wilson_interval(50, 100)
        assert lo < 50.0 < hi
        lo, hi = opt.wilson_interval(100, 100)
        assert hi <= 100.0 and lo > 90.0


# ---------------------------------------------------------------------------
# 20-21. DETERMINISM AND CACHE
# ---------------------------------------------------------------------------
class TestDeterminismAndCache:
    def test_grid_deterministic(self):
        md = make_md(n20=25, fvg=tuple((i, 1 if i % 2 == 0 else -1) for i in range(2, 23)))
        rng = np.random.RandomState(9)
        dirs_map = {(10, 3.0): rng.choice([-1, 1], size=len(md.c10_end)).astype(np.int8),
                    (12, 2.5): rng.choice([-1, 1], size=len(md.c10_end)).astype(np.int8)}
        t0, t1 = md.c20_start[0], md.c10_end[-1] + 10 * M
        a = opt.run_grid(md, dirs_map, [0, 1, 4], t0, t1)
        b = opt.run_grid(md, dirs_map, [0, 1, 4], t0, t1)
        pd.testing.assert_frame_equal(a, b)

    def test_recommendations_deterministic(self):
        grid = TestRecommendations()._grid()
        a = opt.make_recommendations(grid)
        b = opt.make_recommendations(grid)
        pd.testing.assert_frame_equal(a, b)

    def test_cache_invalidation_on_data_change(self, tmp_path):
        rng = np.random.RandomState(1)
        n = 200
        close = 100 + np.cumsum(rng.randn(n))
        high = close + 1.0
        low = close - 1.0
        cache = STSeriesCache(tmp_path)
        v1, d1 = cache.get("10M", 10, 3.0, high, low, close)
        close2 = close.copy()
        close2[100] += 50.0                          # change the underlying data
        v2, d2 = cache.get("10M", 10, 3.0, high, low, close2)
        assert not np.array_equal(np.nan_to_num(v1), np.nan_to_num(v2)) \
            or not np.array_equal(d1, d2)            # stale cache NOT served

    def test_data_fingerprint_sensitive_and_stable(self):
        a = np.arange(10.0)
        f1 = data_fingerprint("10M", 10, 3.0, a, a, a)
        f2 = data_fingerprint("10M", 10, 3.0, a, a, a)
        b = a.copy(); b[5] = 999.0
        f3 = data_fingerprint("10M", 10, 3.0, a, a, b)
        assert f1 == f2 and f1 != f3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
