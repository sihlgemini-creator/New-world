#!/usr/bin/env python3
"""
test_strategy.py

Automated tests for the 20M FVG two-timeframe Supertrend strategy stack.

Run:  python test_strategy.py
"""

import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from supertrend import (IncrementalSupertrend, supertrend_vectorized, classify_dual,
                        GREEN, RED, MIXED, NA)
from nifty_resample_engine import align_session_bucket, build_candles
from backtester import (build_market_data, run_simulation, SimConfig, detect_fvg_events,
                        R_SAME_SIDE, R_TIMEOUT, R_HTF_OPPOSITE, R_BASELINE_TIMEOUT)
import importlib
import sys

BASE = Path(__file__).resolve().parent
PARQUET = BASE / "NIFTY_1M_STITCHED_2021_2026.parquet"

sys.path.insert(0, str(BASE))
strat = importlib.import_module("20m_strategy")


def make_ohlc(n=300, seed=7):
    rng = np.random.RandomState(7)
    close = 24000 + np.cumsum(rng.randn(n) * 5)
    high = close + rng.rand(n) * 8
    low = close - rng.rand(n) * 8
    return high, low, close


class TestSupertrend(unittest.TestCase):
    def test_incremental_matches_vectorized(self):
        high, low, close = make_ohlc(500)
        for length, mult in [(10, 3.0), (5, 1.5), (14, 2.0), (30, 6.0)]:
            inc = IncrementalSupertrend(length, mult)
            vals_i, dirs_i = [], []
            for i in range(len(close)):
                c = strat.CandleData(datetime(2024, 1, 1) + timedelta(minutes=10 * i),
                                     datetime(2024, 1, 1) + timedelta(minutes=10 * (i + 1)),
                                     close[i], high[i], low[i], close[i])
                r = inc.update(c)
                vals_i.append(r.st_value)
                dirs_i.append(r.st_direction)
            vals_v, dirs_v = supertrend_vectorized(high, low, close, length, mult)
            self.assertTrue(np.array_equal(np.array(dirs_i), dirs_v),
                            f"direction mismatch for ({length},{mult})")
            vi = np.array(vals_i, dtype=float)
            self.assertTrue(np.allclose(vi[length:], vals_v[length:], equal_nan=True),
                            f"value mismatch for ({length},{mult})")

    def test_warmup_period(self):
        high, low, close = make_ohlc(50)
        _, dirs = supertrend_vectorized(high, low, close, 10, 3.0)
        self.assertTrue((dirs[:9] == 0).all())
        self.assertTrue((np.abs(dirs[9:]) == 1).all())

    def test_dual_classifier(self):
        fast = np.array([1, 1, -1, -1, 0])
        slow = np.array([1, -1, -1, 1, 1])
        out = classify_dual(fast, slow)
        self.assertEqual(list(out), [1, 0, -1, 0, 0])


class TestResample(unittest.TestCase):
    def test_session_anchor_45m(self):
        # NSE session-anchored buckets start at 09:15: 10M -> :15/:25/:35...,
        # 20M -> :15/:35/:55..., 45M -> 09:15/10:00/10:45..., 60M -> 09:15/10:15...
        ts = pd.Timestamp("2024-03-05 10:37:00")
        self.assertEqual(align_session_bucket(ts, 45), datetime(2024, 3, 5, 10, 0))
        self.assertEqual(align_session_bucket(ts, 10), datetime(2024, 3, 5, 10, 35))
        self.assertEqual(align_session_bucket(ts, 20), datetime(2024, 3, 5, 10, 35))
        self.assertEqual(align_session_bucket(ts, 60), datetime(2024, 3, 5, 10, 15))

    def test_no_cross_session(self):
        # last 45M bucket of the day starts 15:15 and must not spill to next day
        ts = pd.Timestamp("2024-03-05 15:20:00")
        b = align_session_bucket(ts, 45)
        self.assertEqual(b, datetime(2024, 3, 5, 15, 15))
        self.assertEqual(b.date(), ts.date())

    @unittest.skipUnless(PARQUET.exists(), "stitched parquet not built yet")
    def test_matches_reference_30m_post_2024(self):
        df = pd.read_parquet(PARQUET)
        df = df.loc["2024-01-01":]
        mine = build_candles(df, 30)
        ref = pd.read_csv(BASE / "NIFTY_SPOT_30M_2021_LATEST.csv",
                          parse_dates=["Datetime"]).set_index("Datetime")
        ref = ref.loc["2024-01-01":]
        ref.columns = [c.lower() for c in ref.columns]
        common = ref.index.intersection(mine.index)
        self.assertEqual(len(common), len(ref))
        diff = (ref.loc[common, ["open", "high", "low", "close"]]
                - mine.loc[common, ["open", "high", "low", "close"]]).abs().max().max()
        self.assertEqual(diff, 0.0, "2024+ 30M candles must match reference exactly")


class TestFVG(unittest.TestCase):
    def test_bullish_and_bearish(self):
        def mk(ts, o, h, l, c):
            return strat.CandleData(ts, ts + timedelta(minutes=20), o, h, l, c)
        t0 = datetime(2024, 3, 5, 9, 15)
        fvg = strat.IncrementalFVG()
        # bullish: c0 high=100, c1 close=101>100, c2 low=101>100
        self.assertIsNone(fvg.update(mk(t0, 99, 100, 98, 99.5)))
        self.assertIsNone(fvg.update(mk(t0 + timedelta(minutes=20), 99.5, 101, 99, 100.5)))
        e = fvg.update(mk(t0 + timedelta(minutes=40), 101, 103, 101, 102))
        self.assertIsNotNone(e)
        self.assertEqual(e.signal_direction, "BUY")
        # bearish: c0 low=100, c1 close=99<100, c2 high=99<100
        fvg2 = strat.IncrementalFVG()
        fvg2.update(mk(t0, 101, 102, 100, 100.5))
        fvg2.update(mk(t0 + timedelta(minutes=20), 100.5, 101, 98.5, 99))
        e2 = fvg2.update(mk(t0 + timedelta(minutes=40), 99, 99, 96, 97))
        self.assertIsNotNone(e2)
        self.assertEqual(e2.signal_direction, "SELL")


class TestAlternation(unittest.TestCase):
    def test_same_side_rejected_and_reset(self):
        f = strat.AlternatingSignalFilterEngine()
        e1 = strat.RawFVGEvent(datetime(2024, 1, 1), "BUY", 1, 2, 0.5, 1.5)
        ok, _ = f.process_signal(e1, is_any_pending=False)
        self.assertTrue(ok)
        e2 = strat.RawFVGEvent(datetime(2024, 1, 1, 0, 20), "BUY", 1, 2, 0.5, 1.5)
        ok, reason = f.process_signal(e2, is_any_pending=False)
        self.assertFalse(ok)
        self.assertEqual(reason, R_SAME_SIDE)
        # raw opposite resets the alternation even without confirmation
        e3 = strat.RawFVGEvent(datetime(2024, 1, 1, 0, 40), "SELL", 1, 2, 0.5, 1.5)
        ok, _ = f.process_signal(e3, is_any_pending=False)
        self.assertTrue(ok)
        f.on_signal_rejected()  # SELL expired unconfirmed
        e4 = strat.RawFVGEvent(datetime(2024, 1, 1, 1, 0), "BUY", 1, 2, 0.5, 1.5)
        ok, _ = f.process_signal(e4, is_any_pending=False)
        self.assertTrue(ok, "BUY must be allowed after raw SELL reset")


class TestEngineVsBacktester(unittest.TestCase):
    """The fast array backtester must reproduce the event-driven engine exactly."""

    @unittest.skipUnless(PARQUET.exists(), "stitched parquet not built yet")
    def _compare(self, htf_tf=None):
        df = pd.read_parquet(PARQUET).loc["2024-01-01":"2024-04-30"]
        c10 = build_candles(df, 10)
        c20 = build_candles(df, 20)
        chtf = build_candles(df, htf_tf) if htf_tf else None

        # --- engine (slow, event-driven) ---
        cfg = strat.Config(htf_timeframe_min=htf_tf,
                           st10_fast=(7, 2.0), st10_slow=(14, 3.0) if htf_tf else None,
                           htf_fast=(14, 3.0), htf_slow=(20, 4.0))
        engine = strat.StrategyEngine(cfg)
        timeline = []
        for ts, r in c10.iterrows():
            timeline.append((r["bucket_end"], 2, "10M",
                             strat.CandleData(ts, r["bucket_end"], r["open"], r["high"], r["low"], r["close"])))
        for ts, r in c20.iterrows():
            timeline.append((r["bucket_end"], 1, "20M",
                             strat.CandleData(ts, r["bucket_end"], r["open"], r["high"], r["low"], r["close"])))
        if chtf is not None:
            for ts, r in chtf.iterrows():
                timeline.append((r["bucket_end"], 0, "HTF",
                                 strat.CandleData(ts, r["bucket_end"], r["open"], r["high"], r["low"], r["close"])))
        timeline.sort(key=lambda x: (x[0], x[1]))
        eng_events = []
        for _, _, tf, candle in timeline:
            if tf == "HTF":
                engine.process_htf_candle(candle)
            elif tf == "20M":
                eng_events.extend(engine.process_20m_candle(candle))
            else:
                eng_events.extend(engine.process_10m_candle(candle))
        eng_decided = [(pd.Timestamp(e.signal_time), e.signal_direction,
                        e.decision, pd.Timestamp(e.confirmation_time))
                       for e in eng_events if e.decision in ("EXECUTED", "REJECTED")]

        # --- backtester (fast, array-based) on the same slice ---
        h, l, c = c10["high"].to_numpy(), c10["low"].to_numpy(), c10["close"].to_numpy()
        if htf_tf:
            _, fd = supertrend_vectorized(h, l, c, 7, 2.0)
            _, sd = supertrend_vectorized(h, l, c, 14, 3.0)
            d10 = classify_dual(fd, sd)
            hh, ll, cc = chtf["high"].to_numpy(), chtf["low"].to_numpy(), chtf["close"].to_numpy()
            _, hf = supertrend_vectorized(hh, ll, cc, 14, 3.0)
            _, hs = supertrend_vectorized(hh, ll, cc, 20, 4.0)
            dhtf = classify_dual(hf, hs)
        else:
            _, d10 = supertrend_vectorized(h, l, c, 10, 3.0)
            dhtf = None
        md = build_market_data(c10, c20, chtf)
        res = run_simulation(md, SimConfig(d10, dhtf, collect_events=True),
                             np.datetime64("2024-01-01"), np.datetime64("2024-05-01"))
        bt_decided = [(pd.Timestamp(e["signal_time"]), e["signal_direction"],
                       e["decision"], pd.Timestamp(e["confirmation_time"]))
                      for e in res["events"]]

        self.assertEqual(len(eng_decided), len(bt_decided),
                         f"event count mismatch (htf={htf_tf}): engine={len(eng_decided)} bt={len(bt_decided)}")
        for a, b in zip(eng_decided, bt_decided):
            self.assertEqual(a, b, f"event mismatch (htf={htf_tf}):\nengine={a}\nbacktester={b}")

    def test_baseline_parity(self):
        self._compare(htf_tf=None)

    def test_htf30_parity(self):
        self._compare(htf_tf=30)


class TestNoLookAhead(unittest.TestCase):
    def test_htf_index_mapping(self):
        """HTF color used at time t must come from a candle completed at or before t."""
        idx = pd.date_range("2024-03-05 09:15", periods=9, freq="45min")
        c10 = pd.DataFrame({
            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
            "bucket_end": pd.date_range("2024-03-05 09:25", periods=20, freq="10min"),
        }, index=pd.date_range("2024-03-05 09:15", periods=20, freq="10min"))
        c20 = pd.DataFrame({
            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
            "bucket_end": pd.date_range("2024-03-05 09:35", periods=10, freq="20min"),
        }, index=pd.date_range("2024-03-05 09:15", periods=10, freq="20min"))
        htf = pd.DataFrame({
            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
            "bucket_end": idx + pd.Timedelta(minutes=45),
        }, index=idx)
        md = build_market_data(c10, c20, htf)
        # first 10M candle completing after the HTF candle (10:00) -> HTF IS available
        j = list(c10["bucket_end"]).index(pd.Timestamp("2024-03-05 10:05"))
        self.assertEqual(md.idx_htf_at_c10[j], 0)
        # a 10M candle ending 09:55: HTF 09:15-10:00 still developing -> NOT available
        j2 = list(c10["bucket_end"]).index(pd.Timestamp("2024-03-05 09:55"))
        self.assertEqual(md.idx_htf_at_c10[j2], -1)


class TestPendingWindow(unittest.TestCase):
    def test_four_candle_timeout_reason(self):
        """Baseline: misaligned ST through 4 candles -> rejection at C4."""
        idx = pd.date_range("2024-03-05 09:15", periods=12, freq="20min")
        n20 = len(idx)
        # craft 20M candles with a bullish FVG at candle 2
        o = np.array([100., 100., 105., 106., 106., 106., 106., 106., 106., 106., 106., 106.])
        h = np.array([101., 105., 107., 107., 107., 107., 107., 107., 107., 107., 107., 107.])
        l = np.array([99., 100., 104.5, 105., 105., 105., 105., 105., 105., 105., 105., 105.])
        c = np.array([100., 104.5, 106., 106., 106., 106., 106., 106., 106., 106., 106., 106.])
        c20 = pd.DataFrame({"open": o, "high": h, "low": l, "close": c,
                            "bucket_end": idx + pd.Timedelta(minutes=20)}, index=idx)
        i10 = pd.date_range("2024-03-05 09:15", periods=24, freq="10min")
        c10 = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                            "bucket_end": i10 + pd.Timedelta(minutes=10)}, index=i10)
        md = build_market_data(c10, c20, None)
        self.assertGreaterEqual(len(md.fvg_i20), 1, "crafted candles must produce an FVG")
        st_dirs = -np.ones(len(c10), dtype=np.int8)  # RED everywhere: BUY never confirms
        res = run_simulation(md, SimConfig(st_dirs, None),
                             np.datetime64("2024-03-05"), np.datetime64("2024-03-06"))
        self.assertEqual(res["confirmed_total"], 0)
        self.assertEqual(res["rejection_reasons"].get(R_BASELINE_TIMEOUT, 0), 1)
        rej = [e for e in res["events"] if e["decision"] == "REJECTED"]
        self.assertTrue(len(res["events"]) == 0)  # collect_events=False
        res2 = run_simulation(md, SimConfig(st_dirs, None, collect_events=True),
                              np.datetime64("2024-03-05"), np.datetime64("2024-03-06"))
        rej = [e for e in res2["events"] if e["decision"] == "REJECTED"]
        self.assertEqual(rej[0]["confirmation_candles"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
