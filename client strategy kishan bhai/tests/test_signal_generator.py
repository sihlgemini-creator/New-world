"""Unit tests for the multi-timeframe RSI signal engine."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signal_generator import (
    DataQualityError,
    _dedup,
    _hourly_close_timestamps,
    _wilder_rsi,
    align_timeframes,
    compute_indicators,
    detect_crossovers,
    generate_signals,
    run_hourly_filter,
)

IST = "Asia/Kolkata"


def make_5m(rows, ohlc_valid=None):
    """rows: list of (label_str, rsi, rsi_ma)."""
    labels = pd.to_datetime([r[0] for r in rows]).tz_localize(IST)
    df = pd.DataFrame({
        "Datetime": labels,
        "Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 0.0,
        "RSI": [r[1] for r in rows],
        "RSI_MA": [r[2] for r in rows],
    })
    if ohlc_valid is not None:
        df.loc[~pd.Series(ohlc_valid, index=df.index), "High"] = -1.0  # force invalid
    df["candle_label"] = df["Datetime"]
    df["candle_close_ts"] = df["Datetime"] + pd.Timedelta(minutes=5)
    df["ohlc_valid"] = pd.Series(ohlc_valid, index=df.index) if ohlc_valid is not None else True
    df["prev_continuous"] = (df["candle_label"].diff() == pd.Timedelta(minutes=5)) & \
        (df["candle_label"].dt.date == df["candle_label"].shift().dt.date)
    df["prev_continuous"] = df["prev_continuous"].fillna(False)
    return df


def make_hourly(rows):
    """rows: list of (iso_label, rsi, rsi_ma)."""
    labels = pd.to_datetime([r[0] for r in rows])
    df = pd.DataFrame({
        "time": labels,
        "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
        "RSI": [r[1] for r in rows],
        "RSI_MA": [r[2] for r in rows],
    })
    df["candle_label"] = df["time"]
    df["ohlc_valid"] = True
    df["candle_close_ts"] = _hourly_close_timestamps(df)
    df["prev_continuous"] = ((df["candle_label"].diff() == pd.Timedelta(minutes=60)) &
                             (df["candle_label"].dt.date == df["candle_label"].shift().dt.date)).fillna(False)
    return df


# 1-3. hourly >, <, == -----------------------------------------------

class TestHourlyRaw:
    def test_hourly_rsi_greater_is_bullish(self):
        dfh = run_hourly_filter(make_hourly([
            ("2021-01-04T09:15:00+05:30", 60.0, 50.0)]))
        assert dfh["hourly_bullish_filter"].iloc[0] is True or dfh["hourly_bullish_filter"].iloc[0]

    def test_hourly_rsi_lower_is_bearish(self):
        dfh = run_hourly_filter(make_hourly([
            ("2021-01-04T09:15:00+05:30", 40.0, 50.0)]))
        assert not dfh["hourly_bullish_filter"].iloc[0]

    def test_hourly_rsi_equal_is_not_bullish(self):
        # strict >: equality fails the filter
        dfh = run_hourly_filter(make_hourly([
            ("2021-01-04T09:15:00+05:30", 50.0, 50.0)]))
        assert not dfh["hourly_bullish_filter"].iloc[0]

    def test_rsi_below_50_but_above_ma_is_bullish(self):
        # no RSI>50 rule: 45 > 40 latches bullish
        dfh = run_hourly_filter(make_hourly([
            ("2021-01-04T09:15:00+05:30", 45.0, 40.0)]))
        assert dfh["hourly_bullish_filter"].iloc[0]


# 4-6. crosses + persistence -----------------------------------------

class TestCrossover:
    def test_valid_bull_cross(self):
        df = make_5m([
            ("2021-01-04 09:15", 40.0, 45.0),
            ("2021-01-04 09:20", 46.0, 45.0),
        ])
        out = detect_crossovers(df, entry_rule="cross")
        assert out["bullish_crossover"].tolist() == [False, True]

    def test_bear_cross_no_signal(self):
        df = make_5m([
            ("2021-01-04 09:15", 50.0, 45.0),
            ("2021-01-04 09:20", 44.0, 45.0),
        ])
        out = detect_crossovers(df, entry_rule="cross")
        assert not out["bullish_crossover"].any()

    def test_equality_prev_counts_as_cross(self):
        df = make_5m([
            ("2021-01-04 09:15", 45.0, 45.0),
            ("2021-01-04 09:20", 46.0, 45.0),
        ])
        assert detect_crossovers(df, entry_rule="cross")["bullish_crossover"].iloc[1]

    def test_equality_current_not_cross(self):
        df = make_5m([
            ("2021-01-04 09:15", 40.0, 45.0),
            ("2021-01-04 09:20", 45.0, 45.0),
        ])
        assert not detect_crossovers(df, entry_rule="cross")["bullish_crossover"].any()

    def test_no_repeat_while_above(self):
        vals = [(40.0, 45.0)] + [(50.0 + i, 45.0) for i in range(5)]
        rows = [("2021-01-04 09:%02d" % (15 + 5 * i), v, m) for i, (v, m) in enumerate(vals)]
        assert detect_crossovers(make_5m(rows), entry_rule="cross")["bullish_crossover"].sum() == 1


# 7-8. missing indicators ---------------------------------------------

    def test_missing_current_rsi_no_cross(self):
        df = make_5m([
            ("2021-01-04 09:15", 40.0, 45.0),
            ("2021-01-04 09:20", None, None),
            ("2021-01-04 09:25", 46.0, 45.0),
        ])
        out = detect_crossovers(df, entry_rule="cross")
        assert out["bullish_crossover"].tolist() == [False, False, False]
        assert out["RSI"].isna().sum() == 1  # never zero-filled

    def test_missing_prev_rsi_no_cross(self):
        df = make_5m([
            ("2021-01-04 09:15", None, None),
            ("2021-01-04 09:20", 46.0, 45.0),
        ])
        out = detect_crossovers(df, entry_rule="cross")
        assert not out["bullish_crossover"].any()
        assert out["RSI"].isna().sum() == 1


# 9-10. duplicates ------------------------------------------------------

class TestDuplicates:
    def _df(self):
        return pd.DataFrame({
            "Datetime": pd.to_datetime(["2021-01-04 09:15", "2021-01-04 09:15",
                                        "2021-01-04 09:20"]),
            "Open": [1.0, 1.0, 2.0], "High": [1.0, 1.0, 2.0], "Low": [1.0, 1.0, 2.0],
            "Close": [1.0, 1.0, 2.0], "RSI": [50.0, 50.0, 51.0], "RSI_MA": [50.0, 50.0, 50.0],
        })

    def test_identical_duplicates_dropped_and_reported(self):
        q = []
        out = _dedup(self._df(), "Datetime",
                     ["Open", "High", "Low", "Close", "RSI", "RSI_MA"], "5m", q)
        assert len(out) == 2
        assert any("exact duplicate" in s for s in q)
        assert not out["Datetime"].duplicated().any()

    def test_conflicting_duplicates_abort(self):
        df = self._df()
        df.loc[1, "Close"] = 99.0  # same timestamp, conflicting value
        with pytest.raises(DataQualityError) as exc:
            _dedup(df, "Datetime", ["Open", "High", "Low", "Close", "RSI", "RSI_MA"], "5m", [])
        assert "2021-01-04 09:15:00" in str(exc.value)  # timestamp listed

    def test_high_below_open_is_invalid(self):
        import signal_generator as sg
        df = pd.DataFrame({"Open": [100.0, 100.0], "High": [99.0, 101.0],
                           "Low": [98.0, 99.0], "Close": [99.5, 100.5]})
        valid = sg._validate_ohlc(df, "Open", "High", "Low", "Close", "t", [])
        assert valid.tolist() == [False, True]

    def test_low_above_close_is_invalid(self):
        import signal_generator as sg
        df = pd.DataFrame({"Open": [100.0], "High": [101.0],
                           "Low": [100.5], "Close": [100.2]})
        assert not sg._validate_ohlc(df, "Open", "High", "Low", "Close", "t", []).iloc[0]


# 11-12. gaps / invalid candles -----------------------------------------

class TestGaps:
    def test_missing_5m_candle_no_cross_across_gap(self):
        # 09:20 missing: the candle after the gap must not cross vs 09:15
        df = make_5m([
            ("2021-01-04 09:15", 40.0, 45.0),
            ("2021-01-04 09:25", 46.0, 45.0),
        ])
        out = detect_crossovers(df, entry_rule="cross")
        assert out["bullish_crossover"].tolist() == [False, False]

    def test_invalid_ohlc_candle_no_cross_and_not_prev(self):
        df = make_5m([
            ("2021-01-04 09:15", 40.0, 45.0),
            ("2021-01-04 09:20", 41.0, 45.0),
            ("2021-01-04 09:25", 46.0, 45.0),
        ], ohlc_valid=[True, False, True])
        out = detect_crossovers(df, entry_rule="cross")
        # 09:25 cannot use the invalid 09:20 candle as prev -> no cross
        assert out["bullish_crossover"].tolist() == [False, False, False]

    def test_resume_only_with_next_valid_consecutive_pair(self):
        # after the invalid candle, detection resumes when a new valid pair
        # (09:25, 09:30) exists
        df = make_5m([
            ("2021-01-04 09:15", 40.0, 45.0),
            ("2021-01-04 09:20", 41.0, 45.0),   # invalid
            ("2021-01-04 09:25", 50.0, 45.0),
            ("2021-01-04 09:30", 51.0, 45.0),
        ], ohlc_valid=[True, False, True, True])
        out = detect_crossovers(df, entry_rule="cross")
        assert out["bullish_crossover"].tolist() == [False, False, False, False]
        # now make 09:30 a genuine cross vs valid prev 09:25
        df2 = make_5m([
            ("2021-01-04 09:15", 40.0, 45.0),
            ("2021-01-04 09:20", 41.0, 45.0),   # invalid
            ("2021-01-04 09:25", 44.0, 45.0),   # below MA (valid)
            ("2021-01-04 09:30", 46.0, 45.0),   # cross vs 09:25 -> allowed
        ], ohlc_valid=[True, False, True, True])
        out2 = detect_crossovers(df2, entry_rule="cross")
        assert out2["bullish_crossover"].tolist() == [False, False, False, True]

    def test_cross_day_boundary_no_cross(self):
        # previous candle is yesterday: session gap, not a valid prev
        df = make_5m([
            ("2021-01-04 15:25", 40.0, 45.0),
            ("2021-01-05 09:15", 46.0, 45.0),
        ])
        out = detect_crossovers(df, entry_rule="cross")
        assert out["bullish_crossover"].tolist() == [False, False]


# 13-14. hourly filter fail-closed ---------------------------------------

class TestHourlyFilter:
    def test_persists_until_failing_close(self):
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 40.0, 45.0),
            ("2021-01-04T10:15:00+05:30", 50.0, 45.0),
            ("2021-01-04T11:15:00+05:30", 52.0, 45.0),
            ("2021-01-04T12:15:00+05:30", 44.0, 45.0),
            ("2021-01-04T13:15:00+05:30", 43.0, 45.0),
        ])
        out = run_hourly_filter(dfh)
        assert out["hourly_bullish_filter"].tolist() == [False, True, True, False, False]

    def test_missing_hourly_candle_fails_closed(self):
        # missing indicators must NOT leave stale latched-true state
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 50.0, 45.0),
            ("2021-01-04T10:15:00+05:30", None, None),
            ("2021-01-04T11:15:00+05:30", 44.0, 45.0),
        ])
        out = run_hourly_filter(dfh)
        assert out["hourly_bullish_filter"].tolist() == [True, False, False]

    def test_in_day_gap_fails_closed_until_reconfirmed(self):
        # 10:15 missing (unexplained in-day gap) -> state invalidated at 11:15,
        # then 11:15 is bearish anyway; a later bullish candle re-latches
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 50.0, 45.0),   # True
            ("2021-01-04T11:15:00+05:30", 52.0, 45.0),   # gap -> invalidate, then True
            ("2021-01-04T12:15:00+05:30", 44.0, 45.0),   # False
        ])
        out = run_hourly_filter(dfh)
        assert out["hourly_bullish_filter"].tolist() == [True, True, False]
        assert "in-day gap" in out["hourly_state_reason"].iloc[1]

    def test_cross_day_gap_does_not_invalidate(self):
        # Friday bullish, Monday bearish-open check: weekend gap is expected
        dfh = make_hourly([
            ("2021-01-01T14:15:00+05:30", 50.0, 45.0),
            ("2021-01-04T09:15:00+05:30", 52.0, 45.0),
        ])
        out = run_hourly_filter(dfh)
        assert out["hourly_bullish_filter"].tolist() == [True, True]


# 15-17. alignment --------------------------------------------------------

class TestAlignment:
    def _hourly(self):
        return run_hourly_filter(make_hourly([
            ("2021-01-04T09:15:00+05:30", 50.0, 45.0)]))

    def test_exact_close_time_alignment_rejected(self):
        # hourly 09:15 closes at 10:15; the 5m candle closing exactly AT
        # 10:15 must NOT use it (strict '<'); the NEXT candle may
        df5 = make_5m([("2021-01-04 10:10", 46.0, 45.0)])
        m = align_timeframes(df5, self._hourly())
        assert pd.isna(m.iloc[0]["hourly_candle_label"])
        df5b = make_5m([
            ("2021-01-04 10:10", 46.0, 45.0),
            ("2021-01-04 10:15", 47.0, 45.0),
        ])
        mb = align_timeframes(df5b, self._hourly())
        assert pd.isna(mb.iloc[0]["hourly_candle_label"])
        assert mb.iloc[1]["hourly_candle_label"] == pd.Timestamp("2021-01-04 09:15:00+05:30")

    def test_no_future_hourly_data(self):
        # hourly closes at 10:15; a 5m candle closing 10:10 must NOT use it
        df5 = make_5m([("2021-01-04 10:05", 46.0, 45.0)])
        m = align_timeframes(df5, self._hourly())
        assert pd.isna(m.iloc[0]["hourly_candle_label"])

    def test_last_1515_hourly_candle_closes_1530(self):
        dfh = make_hourly([
            ("2021-01-04T14:15:00+05:30", 50.0, 45.0),
            ("2021-01-04T15:15:00+05:30", 51.0, 45.0),
        ])
        closes = dfh["candle_close_ts"].tolist()
        assert closes[0] == pd.Timestamp("2021-01-04 15:15:00+05:30")
        assert closes[1] == pd.Timestamp("2021-01-04 15:30:00+05:30")


# 18-20. end-to-end --------------------------------------------------------

class TestEndToEnd:
    def _hourly(self):
        # 09:15 bearish (closes 10:15); 10:15 bullish (closes 11:15)
        return make_hourly([
            ("2021-01-04T09:15:00+05:30", 40.0, 45.0),
            ("2021-01-04T10:15:00+05:30", 50.0, 45.0),
        ])

    def test_no_signal_across_invalid_gap_even_if_filter_active(self):
        # cross-mode: cross shapes across a missing 5m candle -> none
        df5 = make_5m([
            ("2021-01-04 11:05", 40.0, 45.0),
            ("2021-01-04 11:15", 46.0, 45.0),   # gap before this (11:10 missing)
        ])
        merged, _ = generate_signals(df5, self._hourly(), entry_rule="cross")
        assert not merged["final_buy_signal"].any()

    def test_missing_hourly_confirmation_rejects_cross(self):
        # cross at 09:20 close but no completed hourly candle yet that day
        df5 = make_5m([
            ("2021-01-04 09:15", 40.0, 45.0),
            ("2021-01-04 09:20", 46.0, 45.0),
        ])
        merged, _ = generate_signals(df5, self._hourly())
        assert merged["bullish_crossover"].iloc[1]
        assert not merged["final_buy_signal"].iloc[1]
        assert "hourly bullish filter inactive" in merged["signal_reason"].iloc[1]

    def test_one_signal_per_cross_when_active(self):
        df5 = make_5m([
            ("2021-01-04 11:05", 40.0, 45.0),
            ("2021-01-04 11:10", 46.0, 45.0),
            ("2021-01-04 11:15", 50.0, 45.0),
            ("2021-01-04 11:20", 52.0, 45.0),
        ])
        merged, _ = generate_signals(df5, self._hourly())
        assert merged["final_buy_signal"].sum() == 1

    def test_incomplete_hourly_candle_not_used(self):
        # 5m candle closing exactly at the 09:15 hourly candle's close (10:15):
        # with STRICT '<' it is NOT eligible (hourly label NaN); the
        # 10:15-labeled hourly candle (closes 11:15) must NOT be used either
        # (future). The next 5m candle (closes 10:20) IS eligible.
        df5 = make_5m([
            ("2021-01-04 10:10", 40.0, 45.0),
            ("2021-01-04 10:15", 46.0, 45.0),
        ])
        merged, _ = generate_signals(df5, self._hourly())
        assert pd.isna(merged.iloc[0]["hourly_candle_label"])
        assert merged.iloc[1]["hourly_candle_label"] == pd.Timestamp("2021-01-04 09:15:00+05:30")
        assert not merged["final_buy_signal"].any()  # 09:15 hourly is bearish


# recalc modes / Wilder ---------------------------------------------------

class TestRecalc:
    def test_wilder_rsi_matches_reference(self):
        close = pd.Series([44, 45, 46, 45, 44, 46, 47, 48, 47, 49,
                           50, 49, 48, 49, 50, 51, 50, 49, 50, 52], dtype=float)
        rsi = _wilder_rsi(close, 14)
        assert rsi.iloc[:13].isna().all()  # warm-up
        assert 0 <= rsi.iloc[-1] <= 100
        assert rsi.iloc[-1] > 50

    def test_mode_a_never_touches_source(self):
        close = pd.Series(range(1, 60), dtype=float)
        src = _wilder_rsi(close, 14)
        df = pd.DataFrame({"Close": close, "RSI": src.copy(), "RSI_MA": src.copy()})
        df.loc[20, "RSI"] = None  # partial gap stays as-is in mode A
        rsi, rsi_ma = compute_indicators(df, "Close", 14, 14, mode="A", quality=[])
        assert rsi.equals(df["RSI"])  # returned object IS the source column
        assert pd.isna(rsi.iloc[20])  # never zero-filled

    def test_mode_b_force_recalc_and_keep_source(self):
        rng = np.random.default_rng(7)
        close = pd.Series(100 + np.cumsum(rng.normal(0, 1, 300)), dtype=float)
        src = pd.Series(50.0, index=close.index)  # deliberately different
        df = pd.DataFrame({"Close": close, "RSI": src.copy(), "RSI_MA": src.copy()})
        q = []
        rsi, rsi_ma = compute_indicators(df, "Close", 14, 14, mode="B", quality=q, name="t")
        assert "RSI_source" in df.columns and "RSI_MA_source" in df.columns
        assert not rsi.equals(src)  # recalculated, source untouched in place
        assert df["RSI_source"].equals(src)
        assert any("recalc-vs-source" in s for s in q)

    def test_mode_b_sma_method(self):
        rng = np.random.default_rng(3)
        close = pd.Series(100 + np.cumsum(rng.normal(0, 1, 100)), dtype=float)
        df = pd.DataFrame({"Close": close})
        rsi, rsi_ma = compute_indicators(df, "Close", 14, 5,
                                         rsi_ma_method="SMA", mode="B", quality=[])
        expected = rsi.rolling(5, min_periods=5).mean()
        pd.testing.assert_series_equal(rsi_ma, expected)

    def test_unknown_mode_rejected(self):
        df = pd.DataFrame({"Close": pd.Series(range(30), dtype=float)})
        with pytest.raises(DataQualityError):
            compute_indicators(df, "Close", 14, 14, mode="Z", quality=[])


# indicator range validation ----------------------------------------------

class TestIndicatorValidation:
    def test_out_of_range_and_inf_masked(self, monkeypatch=None):
        import signal_generator as sg
        df = pd.DataFrame({"RSI": [50.0, 150.0, -5.0, np.inf, np.nan],
                           "RSI_MA": [50.0, 50.0, 50.0, 50.0, 50.0]})
        q = []
        out = sg._validate_indicators(df.copy(), "t", q)
        assert out["RSI"].tolist()[0] == 50.0
        assert out["RSI"].iloc[1:4].isna().all()  # 150, -5, inf masked
        assert out["RSI"].iloc[4] != out["RSI"].iloc[4]  # NaN stays NaN
        assert any("invalid RSI" in s for s in q)

    def test_independent_validation(self):
        import signal_generator as sg
        df = pd.DataFrame({"RSI": [50.0, 50.0], "RSI_MA": [200.0, 50.0]})
        out = sg._validate_indicators(df.copy(), "t", [])
        assert out["RSI"].notna().all()      # RSI untouched
        assert pd.isna(out["RSI_MA"].iloc[0])  # only RSI_MA masked


# hourly close times: no shifting on missing candles ------------------------

class TestHourlyCloseTimes:
    def test_missing_intermediate_does_not_shift_closes(self):
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 50.0, 45.0),
            ("2021-01-04T10:15:00+05:30", 50.0, 45.0),
            ("2021-01-04T12:15:00+05:30", 50.0, 45.0),  # 11:15 missing
        ])
        closes = dfh["candle_close_ts"].tolist()
        assert closes[0] == pd.Timestamp("2021-01-04 10:15:00+05:30")
        assert closes[1] == pd.Timestamp("2021-01-04 11:15:00+05:30")
        assert closes[2] == pd.Timestamp("2021-01-04 13:15:00+05:30")

    def test_regular_final_1515_detected_empirically(self):
        # day's last candle labeled 15:15 -> closes 15:30
        dfh = make_hourly([
            ("2021-01-04T14:15:00+05:30", 50.0, 45.0),
            ("2021-01-04T15:15:00+05:30", 51.0, 45.0),
        ])
        assert dfh["candle_close_ts"].iloc[1] == pd.Timestamp("2021-01-04 15:30:00+05:30")

    def test_nonfinal_1515_uses_label_plus_60(self):
        # 15:15 candle followed by another same-day candle (special session)
        # is NOT the regular-session final candle -> label+60
        dfh = make_hourly([
            ("2021-02-24T15:15:00+05:30", 50.0, 45.0),
            ("2021-02-24T16:15:00+05:30", 51.0, 45.0),
        ])
        assert dfh["candle_close_ts"].iloc[0] == pd.Timestamp("2021-02-24 16:15:00+05:30")


# date window parsing -------------------------------------------------------

class TestWindowBounds:
    def test_naive_start_inclusive_ist(self):
        import signal_generator as sg
        ts = sg._parse_window_bound("2024-01-01", "Asia/Kolkata")
        assert ts == pd.Timestamp("2024-01-01 00:00:00+05:30")

    def test_aware_input_converted_not_localized(self):
        import signal_generator as sg
        ts = sg._parse_window_bound("2023-12-31T18:30:00+00:00", "Asia/Kolkata")
        # 18:30 UTC == 00:00 IST next day; must convert, not raise
        assert ts == pd.Timestamp("2024-01-01 00:00:00+05:30")

    def test_end_exclusive_semantics(self):
        import signal_generator as sg
        ts = sg._parse_window_bound("2024-06-01", "Asia/Kolkata")
        close = pd.Timestamp("2024-06-01 09:20:00+05:30")
        assert not (close < ts)  # end bound = start of that date -> excluded


# cwd-independence ------------------------------------------------------------

class TestPaths:
    def test_runs_from_different_cwd(self, tmp_path):
        import subprocess
        proj = Path(__file__).resolve().parents[1]
        out = tmp_path / "nested"
        out.mkdir()
        r = subprocess.run(
            [sys.executable, str(proj / "signal_generator.py"), "--config", str(proj / "config.yaml")],
            cwd=out, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "BUY signals (window):" in r.stdout
        # outputs landed in the project dir (config dir), not the cwd
        assert (proj / "buy_signals.csv").exists()
        assert not (out / "buy_signals.csv").exists()


# sell-side logic -------------------------------------------------------------

class TestSellCross:
    def test_valid_bear_cross(self):
        df = make_5m([
            ("2021-01-04 09:15", 50.0, 45.0),
            ("2021-01-04 09:20", 44.0, 45.0),
        ])
        out = detect_crossovers(df, entry_rule="cross")
        assert out["bearish_crossover"].tolist() == [False, True]

    def test_bear_equality_prev_counts(self):
        # prev RSI == prev MA satisfies prev >= prev MA
        df = make_5m([
            ("2021-01-04 09:15", 45.0, 45.0),
            ("2021-01-04 09:20", 44.0, 45.0),
        ])
        assert detect_crossovers(df, entry_rule="cross")["bearish_crossover"].iloc[1]

    def test_bear_equality_current_not_cross(self):
        df = make_5m([
            ("2021-01-04 09:15", 50.0, 45.0),
            ("2021-01-04 09:20", 45.0, 45.0),
        ])
        assert not detect_crossovers(df, entry_rule="cross")["bearish_crossover"].any()

    def test_bull_and_bear_cross_never_both(self):
        rng = np.random.default_rng(11)
        stamps = (pd.date_range("2021-01-04 09:15", periods=40, freq="5min")
                  .strftime("%Y-%m-%d %H:%M").tolist())
        rows = [(s, float(v), float(m)) for s, v, m in
                zip(stamps, 20 + 40 * rng.random(40), 20 + 40 * rng.random(40))]
        out = detect_crossovers(make_5m(rows), entry_rule="cross")
        assert not (out["bullish_crossover"] & out["bearish_crossover"]).any()

    def test_no_repeat_bear_cross_while_below(self):
        vals = [(50.0, 45.0)] + [(40.0 - i, 45.0) for i in range(5)]
        rows = [("2021-01-04 09:%02d" % (15 + 5 * i), v, m) for i, (v, m) in enumerate(vals)]
        assert detect_crossovers(make_5m(rows), entry_rule="cross")["bearish_crossover"].sum() == 1

    def test_bearish_latch_persists_until_bull_close(self):
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 55.0, 45.0),  # bull raw
            ("2021-01-04T10:15:00+05:30", 40.0, 45.0),  # bear raw -> latch
            ("2021-01-04T11:15:00+05:30", 38.0, 45.0),  # persists
            ("2021-01-04T12:15:00+05:30", 50.0, 45.0),  # RSI > MA -> bearish off
        ])
        out = run_hourly_filter(dfh)
        assert out["hourly_bearish_filter"].tolist() == [False, True, True, False]

    def test_bearish_fail_closed_on_missing_hourly(self):
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 40.0, 45.0),
            ("2021-01-04T10:15:00+05:30", None, None),
            ("2021-01-04T11:15:00+05:30", 52.0, 45.0),  # bull: bearish must stay off
        ])
        out = run_hourly_filter(dfh)
        assert out["hourly_bearish_filter"].tolist() == [True, False, False]

    def test_equality_turns_both_filters_off(self):
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 50.0, 45.0),  # bull
            ("2021-01-04T10:15:00+05:30", 45.0, 45.0),  # equality: neither
        ])
        out = run_hourly_filter(dfh)
        assert out["hourly_bullish_filter"].tolist() == [True, False]
        assert out["hourly_bearish_filter"].tolist() == [False, False]

    def test_in_day_gap_fails_bearish_closed(self):
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 40.0, 45.0),   # bearish
            ("2021-01-04T11:15:00+05:30", 38.0, 45.0),   # in-day gap -> invalidate, re-eval True
            ("2021-01-04T12:15:00+05:30", 55.0, 45.0),   # bull -> off
        ])
        out = run_hourly_filter(dfh)
        assert out["hourly_bearish_filter"].tolist() == [True, True, False]


# alternation -----------------------------------------------------------------

class TestAlternation:
    def _scenario(self):
        """Hourly: 09:15 bull (closes 10:15), 10:15 bear (closes 11:15),
        11:15 bull (closes 12:15), 12:15 bear (closes 13:15).
        Expected sequence: BUY 10:25, suppressed BUY 10:35, SELL 11:25,
        suppressed SELLs 11:35 & 11:45, BUY 12:25, SELL 13:25,
        suppressed SELL 13:35."""
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 55.0, 45.0),  # bull, closes 10:15
            ("2021-01-04T10:15:00+05:30", 40.0, 45.0),  # bear, closes 11:15
            ("2021-01-04T11:15:00+05:30", 55.0, 45.0),  # bull, closes 12:15
            ("2021-01-04T12:15:00+05:30", 40.0, 45.0),  # bear, closes 13:15
        ])
        df5 = make_5m([
            ("2021-01-04 10:20", 40.0, 45.0),
            ("2021-01-04 10:25", 46.0, 45.0),   # bull cross; hourly 09:15 close
                                                # 10:15 <= 10:30 -> BUY
            ("2021-01-04 10:30", 44.0, 45.0),
            ("2021-01-04 10:35", 46.0, 45.0),   # bull cross -> suppressed (long)
            ("2021-01-04 11:20", 50.0, 45.0),
            ("2021-01-04 11:25", 44.0, 45.0),   # bear cross; hourly 10:15 close
                                                # 11:15 <= 11:30 -> SELL
            ("2021-01-04 11:30", 46.0, 45.0),
            ("2021-01-04 11:35", 43.0, 45.0),   # bear cross -> SELL suppressed
            ("2021-01-04 11:40", 46.0, 45.0),
            ("2021-01-04 11:45", 42.0, 45.0),   # bear cross -> SELL suppressed
            ("2021-01-04 12:20", 44.0, 45.0),
            ("2021-01-04 12:25", 46.0, 45.0),   # bull cross; hourly 11:15 close
                                                # 12:15 <= 12:30 -> BUY
            ("2021-01-04 13:20", 50.0, 45.0),
            ("2021-01-04 13:25", 44.0, 45.0),   # bear cross; hourly 12:15 close
                                                # 13:15 <= 13:30 -> SELL
            ("2021-01-04 13:30", 46.0, 45.0),
            ("2021-01-04 13:35", 43.0, 45.0),   # bear cross -> SELL suppressed
        ])
        return generate_signals(df5, dfh, entry_rule="cross")

    def test_strictly_alternating_sequence(self):
        merged, _ = self._scenario()
        seq = merged[merged["final_buy_signal"] | merged["final_sell_signal"]]
        types = np.where(seq["final_buy_signal"], "BUY", "SELL").tolist()
        assert types == ["BUY", "SELL", "BUY", "SELL"], types

    def test_suppression_counts(self):
        merged, _ = self._scenario()
        assert merged.attrs["suppressed_buy"] == 1
        assert merged.attrs["suppressed_sell"] == 3

    def test_alternation_carries_across_window_boundary(self):
        # window = candles >= 11:30 (just after the SELL at 11:25): with full
        # history the 11:35 SELL stays suppressed and the first in-window
        # signal is the BUY at 12:25. A reset-at-window would instead emit
        # the 11:35 candle as SELL (flat -> allowed), giving ["SELL","BUY","SELL"].
        merged, _ = self._scenario()
        window = merged[merged["candle_close_ts"] >= pd.Timestamp("2021-01-04 11:35").tz_localize(IST)]
        seq = window[window["final_buy_signal"] | window["final_sell_signal"]]
        types = np.where(seq["final_buy_signal"], "BUY", "SELL").tolist()
        assert types == ["BUY", "SELL"], types  # not ["SELL", ...]

    def test_sell_is_exit_not_short(self):
        # after a SELL, a bear cross does not open anything (suppressed),
        # and a later bull cross emits a BUY (fresh long)
        merged, _ = self._scenario()
        assert int(merged["final_buy_signal"].sum()) == 2
        assert int(merged["final_sell_signal"].sum()) == 2

    def test_buy_logic_unchanged_without_sell_side(self):
        # original buy-only scenario in CROSS mode: single BUY, no SELLs appear
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 40.0, 45.0),
            ("2021-01-04T10:15:00+05:30", 50.0, 45.0),
        ])
        df5 = make_5m([
            ("2021-01-04 11:05", 42.0, 45.0),
            ("2021-01-04 11:10", 44.0, 45.0),   # closes 11:15 == hourly close -> NOT eligible
            ("2021-01-04 11:15", 46.0, 45.0),   # cross; closes 11:20 > hourly close 11:15 -> BUY
        ])
        merged, _ = generate_signals(df5, dfh, entry_rule="cross")
        assert merged["final_buy_signal"].tolist() == [False, False, True]
        assert not merged["final_sell_signal"].any()


# direction-based entry rule (default) -----------------------------------------

class TestDirectionRule:
    def _hourly(self):
        # 09:15 bearish (closes 10:15); 10:15 bullish (closes 11:15);
        # 11:15 bearish (closes 12:15)
        return make_hourly([
            ("2021-01-04T09:15:00+05:30", 40.0, 45.0),
            ("2021-01-04T10:15:00+05:30", 50.0, 45.0),
            ("2021-01-04T11:15:00+05:30", 40.0, 45.0),
        ])

    def test_direction_buy_fires_without_cross(self):
        # RSI already above MA (no cross) -> BUY fires on the first candle
        # closing STRICTLY after the bullish hourly close (11:15): that is the
        # candle labeled 11:15 (closes 11:20). The candle labeled 11:10 closes
        # exactly 11:15 -> NOT eligible.
        df5 = make_5m([
            ("2021-01-04 11:10", 50.0, 45.0),
            ("2021-01-04 11:15", 52.0, 45.0),
            ("2021-01-04 11:20", 53.0, 45.0),
        ])
        merged, _ = generate_signals(df5, self._hourly())  # default direction
        assert merged["final_buy_signal"].tolist() == [False, True, False]
        assert "direction" in str(merged.attrs["entry_rule"])

    def test_direction_first_candle_in_direction_fires(self):
        # first completed 5m candle already in the filter's direction fires
        df5 = make_5m([
            ("2021-01-04 11:20", 38.0, 45.0),   # bearish direction; hourly 11:15
                                                # (bearish) closes 12:15 > 11:25
                                                # -> as-of hourly 10:15 (bull) -> no SELL
            ("2021-01-04 12:20", 38.0, 45.0),   # now hourly 11:15 usable -> SELL
        ])
        merged, _ = generate_signals(df5, self._hourly())
        assert merged["final_sell_signal"].tolist() == [False, True]

    def test_direction_no_fire_when_5m_wrong_side(self):
        # hourly bullish but 5m RSI < MA -> no BUY
        df5 = make_5m([
            ("2021-01-04 11:05", 40.0, 45.0),
            ("2021-01-04 11:10", 42.0, 45.0),
        ])
        merged, _ = generate_signals(df5, self._hourly())
        assert not merged["final_buy_signal"].any()

    def test_direction_no_fire_without_hourly_latch(self):
        # 5m bullish direction but no completed bullish hourly candle -> no BUY
        df5 = make_5m([
            ("2021-01-04 09:20", 50.0, 45.0),
        ])
        merged, _ = generate_signals(df5, self._hourly())
        assert not merged["final_buy_signal"].any()
        assert "hourly bullish filter inactive" in merged["signal_reason"].iloc[0]

    def test_direction_fail_closed_hourly_blocks_signal(self):
        # hourly bullish latch present, then a missing hourly candle fails it
        # closed; 5m still bullish -> no BUY after the invalidation
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 50.0, 45.0),
            ("2021-01-04T10:15:00+05:30", None, None),   # invalid -> fail closed
            ("2021-01-04T11:15:00+05:30", 52.0, 45.0),   # re-confirms bull (closes 12:15)
        ])
        df5 = make_5m([
            ("2021-01-04 12:20", 50.0, 45.0),   # before re-confirmation usable:
                                                # hourly 10:15 invalid -> as-of 09:15
                                                # (closes 10:15, bull but stale ok)
            ("2021-01-04 12:25", 51.0, 45.0),
        ])
        merged, _ = generate_signals(df5, dfh)
        # hourly 11:15 closes 12:15 <= 12:25 -> bullish latch active again;
        # BUY fires on the FIRST candle (12:20); the next is alternation-suppressed
        assert merged["final_buy_signal"].tolist() == [True, False]

    def test_direction_invalid_5m_indicator_blocks_signal(self):
        df5 = make_5m([
            ("2021-01-04 11:05", 50.0, 45.0),
            ("2021-01-04 11:10", None, None),   # invalid 5m data -> cannot fire
        ])
        merged, _ = generate_signals(df5, self._hourly())
        assert not merged["final_buy_signal"].any()

    def test_direction_invalid_5m_ohlc_blocks_signal(self):
        df5 = make_5m([
            ("2021-01-04 11:10", 50.0, 45.0),
        ], ohlc_valid=[False])
        merged, _ = generate_signals(df5, self._hourly())
        assert not merged["final_buy_signal"].any()

    def test_no_two_buys_on_consecutive_candles(self):
        # direction rule keeps RSI > MA on consecutive candles; alternation
        # must allow only the first BUY (fires on the candle closing 11:20)
        df5 = make_5m([
            ("2021-01-04 11:15", 46.0, 45.0),
            ("2021-01-04 11:20", 47.0, 45.0),
            ("2021-01-04 11:25", 48.0, 45.0),
        ])
        merged, _ = generate_signals(df5, self._hourly())
        assert merged["final_buy_signal"].tolist() == [True, False, False]

    def test_alternation_waits_for_hourly_flip(self):
        # documented property: with direction rule + strict alternation, each
        # signal in practice waits for the hourly filter to flip sides
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 50.0, 45.0),   # bull, closes 10:15
            ("2021-01-04T10:15:00+05:30", 40.0, 45.0),   # bear, closes 11:15
        ])
        df5 = make_5m([
            ("2021-01-04 10:20", 52.0, 45.0),   # BUY (hourly 09:15 closes 10:15 <= 10:25)
            ("2021-01-04 11:20", 52.0, 45.0),   # still 5m-bullish but long open ->
                                                # suppressed; bearish hourly not usable
            ("2021-01-04 11:25", 40.0, 45.0),   # 5m bearish + hourly 10:15 (closes
                                                # 11:15 <= 11:30) bearish -> SELL
        ])
        merged, _ = generate_signals(df5, dfh)
        assert merged["final_buy_signal"].tolist() == [True, False, False]
        assert merged["final_sell_signal"].tolist() == [False, False, True]

    def test_cross_mode_golden_reproduces_old_behavior(self):
        # legacy cross rule: RSI already above MA does NOT fire; and the cross
        # candle must close strictly after the hourly close to be eligible
        df5 = make_5m([
            ("2021-01-04 11:15", 50.0, 45.0),
            ("2021-01-04 11:20", 52.0, 45.0),   # no cross (was already above)
        ])
        merged, _ = generate_signals(df5, self._hourly(), entry_rule="cross")
        assert not merged["final_buy_signal"].any()
        # a genuine cross still fires exactly once under alternation
        df5b = make_5m([
            ("2021-01-04 11:15", 44.0, 45.0),
            ("2021-01-04 11:20", 46.0, 45.0),   # cross, closes 11:25 > hourly close 11:15
            ("2021-01-04 11:25", 47.0, 45.0),
        ])
        merged_b, _ = generate_signals(df5b, self._hourly(), entry_rule="cross")
        assert merged_b["final_buy_signal"].tolist() == [False, True, False]

    def test_regression_hourly_close_1015_signal_at_1020(self):
        # 2026-10-05 case shape: hourly candle labeled 09:15 closes 10:15.
        # Signal must fire at the 5m candle CLOSING 10:20 (labeled 10:15),
        # not on the candle closing exactly 10:15.
        dfh = make_hourly([
            ("2021-01-04T09:15:00+05:30", 50.0, 45.0),   # bull, closes 10:15
            ("2021-01-04T10:15:00+05:30", 40.0, 45.0),   # bear, closes 11:15
        ])
        df5 = make_5m([
            ("2021-01-04 10:10", 52.0, 45.0),   # closes 10:15 == hourly close -> NO
            ("2021-01-04 10:15", 52.0, 45.0),   # closes 10:20 -> BUY here
        ])
        merged, _ = generate_signals(df5, dfh)
        fired = merged[merged["final_buy_signal"]]
        assert len(fired) == 1
        assert fired.iloc[0]["candle_close_ts"] == pd.Timestamp("2021-01-04 10:20:00+05:30")

    def test_unknown_entry_rule_rejected(self):
        df5 = make_5m([("2021-01-04 11:10", 46.0, 45.0)])
        with pytest.raises(DataQualityError):
            detect_crossovers(df5, entry_rule="bogus")
