"""Unit tests for RSI Strategy 2 (15m trend filter + 3m entry/exit)."""
import pandas as pd
import pytest

from rsi_strategy2.backtest import align_trend_rsi
from rsi_strategy2.strategy import Position, RSI2Strategy, Signal, StrategyConfig


def make_strategy(**overrides):
    return RSI2Strategy(StrategyConfig(**overrides))


# --- Entry / exit threshold tests (cases 1-10) ---

def test_01_long_entry_when_trend_above_50_and_3m_above_55():
    s = make_strategy()
    d = s.on_3m_close(rsi_3m=56.0, rsi_15m=51.0)
    assert d.signal is Signal.LONG_ENTRY
    assert s.position is Position.LONG


def test_02_no_long_entry_when_15m_rsi_equals_50():
    s = make_strategy()
    d = s.on_3m_close(rsi_3m=60.0, rsi_15m=50.0)
    assert d.signal is Signal.NONE
    assert s.position is Position.FLAT


def test_03_no_long_entry_when_3m_rsi_equals_55():
    s = make_strategy()
    d = s.on_3m_close(rsi_3m=55.0, rsi_15m=60.0)
    assert d.signal is Signal.NONE
    assert s.position is Position.FLAT


def test_04_long_exit_when_3m_rsi_below_50():
    s = make_strategy()
    s.on_3m_close(rsi_3m=60.0, rsi_15m=60.0)  # enter LONG
    d = s.on_3m_close(rsi_3m=49.9, rsi_15m=60.0)
    assert d.signal is Signal.LONG_EXIT
    assert s.position is Position.FLAT


def test_05_no_long_exit_when_3m_rsi_equals_50():
    s = make_strategy()
    s.on_3m_close(rsi_3m=60.0, rsi_15m=60.0)  # enter LONG
    d = s.on_3m_close(rsi_3m=50.0, rsi_15m=60.0)
    assert d.signal is Signal.NONE
    assert s.position is Position.LONG


def test_06_short_entry_when_trend_below_50_and_3m_below_45():
    s = make_strategy()
    d = s.on_3m_close(rsi_3m=44.0, rsi_15m=49.0)
    assert d.signal is Signal.SHORT_ENTRY
    assert s.position is Position.SHORT


def test_07_no_short_entry_when_15m_rsi_equals_50():
    s = make_strategy()
    d = s.on_3m_close(rsi_3m=40.0, rsi_15m=50.0)
    assert d.signal is Signal.NONE
    assert s.position is Position.FLAT


def test_08_no_short_entry_when_3m_rsi_equals_45():
    s = make_strategy()
    d = s.on_3m_close(rsi_3m=45.0, rsi_15m=40.0)
    assert d.signal is Signal.NONE
    assert s.position is Position.FLAT


def test_09_short_exit_when_3m_rsi_above_50():
    s = make_strategy()
    s.on_3m_close(rsi_3m=40.0, rsi_15m=40.0)  # enter SHORT
    d = s.on_3m_close(rsi_3m=50.1, rsi_15m=40.0)
    assert d.signal is Signal.SHORT_EXIT
    assert s.position is Position.FLAT


def test_10_no_short_exit_when_3m_rsi_equals_50():
    s = make_strategy()
    s.on_3m_close(rsi_3m=40.0, rsi_15m=40.0)  # enter SHORT
    d = s.on_3m_close(rsi_3m=50.0, rsi_15m=40.0)
    assert d.signal is Signal.NONE
    assert s.position is Position.SHORT


# --- Candle-close / look-ahead tests (cases 11-13) ---

def test_11_unfinished_3m_candle_cannot_generate_signal():
    # The strategy API only accepts fully closed candles (on_3m_close).
    # A running candle has no final RSI; feeding None must produce no signal.
    s = make_strategy()
    d = s.on_3m_close(rsi_3m=None, rsi_15m=60.0)
    assert d.signal is Signal.NONE
    assert s.position is Position.FLAT


def _trend_frame():
    # Two closed 15m candles (09:15->09:30 close, 09:30->09:45 close) plus a
    # third that only closes at 10:00. RSI values chosen distinctly so we can
    # tell exactly which candle was used.
    rows = []
    for label, rsi in [("2024-01-02 09:15:00", 55.0),
                       ("2024-01-02 09:30:00", 45.0),
                       ("2024-01-02 09:45:00", 99.0)]:
        rows.append({"Datetime": pd.Timestamp(label), "rsi_15m": rsi})
    df = pd.DataFrame(rows)
    df["close_time"] = df["Datetime"] + pd.Timedelta(minutes=15)
    return df


def _tf3_frame(labels):
    df = pd.DataFrame({"Datetime": pd.to_datetime(labels)})
    df["close_time"] = df["Datetime"] + pd.Timedelta(minutes=3)
    return df


def test_12_unfinished_15m_candle_cannot_change_trend_filter():
    df15 = _trend_frame()
    # 3m candles inside the 09:45-10:00 15m bar: closes 09:48..09:57.
    labels = ["2024-01-02 09:45:00", "2024-01-02 09:48:00",
              "2024-01-02 09:51:00", "2024-01-02 09:54:00"]
    out = align_trend_rsi(_tf3_frame(labels), df15)
    # None of these may see the 09:45 candle's RSI (99.0) — it closes 10:00.
    assert (out["rsi_15m_confirmed"] == 45.0).all()
    assert (out["trend_15m_label"] == pd.Timestamp("2024-01-02 09:30:00")).all()


def test_13_no_future_15m_rsi_leaks_into_earlier_3m_signal():
    df15 = _trend_frame()
    # 3m candle closing exactly at 10:00 (label 09:57): the 09:45 15m candle
    # also closes at 10:00, so using it is correct; anything later is not.
    labels = ["2024-01-02 09:27:00", "2024-01-02 09:57:00"]
    out = align_trend_rsi(_tf3_frame(labels), df15)
    # 09:27 candle closes 09:30 -> latest confirmed 15m is 09:15 (RSI 55).
    assert out.iloc[0]["rsi_15m_confirmed"] == 55.0
    # 09:57 candle closes 10:00 -> 09:45 15m candle (RSI 99) IS confirmed.
    assert out.iloc[1]["rsi_15m_confirmed"] == 99.0
    # A 3m candle one step earlier (09:54, close 09:57) must NOT see it.
    out2 = align_trend_rsi(_tf3_frame(["2024-01-02 09:54:00"]), df15)
    assert out2.iloc[0]["rsi_15m_confirmed"] == 45.0


# --- Position management tests (cases 14-15) ---

def test_14_repeated_entry_conditions_do_not_duplicate_positions():
    s = make_strategy()
    d1 = s.on_3m_close(rsi_3m=60.0, rsi_15m=60.0)
    assert d1.signal is Signal.LONG_ENTRY
    # Condition stays true for several candles: no repeated entries.
    for _ in range(5):
        d = s.on_3m_close(rsi_3m=60.0, rsi_15m=60.0)
        assert d.signal is Signal.NONE
        assert s.position is Position.LONG


def test_15_new_entry_allowed_after_previous_trade_closed():
    s = make_strategy()
    s.on_3m_close(rsi_3m=60.0, rsi_15m=60.0)   # LONG entry
    s.on_3m_close(rsi_3m=49.0, rsi_15m=60.0)   # LONG exit
    assert s.position is Position.FLAT
    d = s.on_3m_close(rsi_3m=58.0, rsi_15m=55.0)
    assert d.signal is Signal.LONG_ENTRY
    assert s.position is Position.LONG


def test_no_reversal_by_default():    # While LONG, a valid short setup must not flip the position.
    s = make_strategy()
    s.on_3m_close(rsi_3m=60.0, rsi_15m=60.0)   # LONG
    # 3m RSI 44 < 50 triggers the LONG exit; short setup also present but
    # allow_reversal=False, so we end FLAT, not SHORT.
    d = s.on_3m_close(rsi_3m=44.0, rsi_15m=40.0)
    assert d.signal is Signal.LONG_EXIT
    assert s.position is Position.FLAT


def test_alternate_directions_blocks_same_side_repeat():
    s = make_strategy(alternate_directions=True)
    s.on_3m_close(rsi_3m=60.0, rsi_15m=60.0)   # LONG entry
    s.on_3m_close(rsi_3m=49.0, rsi_15m=60.0)   # LONG exit -> next must be SHORT
    # Long conditions valid again, but alternation blocks it
    d = s.on_3m_close(rsi_3m=60.0, rsi_15m=60.0)
    assert d.signal is Signal.NONE
    assert s.position is Position.FLAT
    # Short conditions valid -> allowed
    d = s.on_3m_close(rsi_3m=40.0, rsi_15m=40.0)
    assert d.signal is Signal.SHORT_ENTRY
    s.on_3m_close(rsi_3m=51.0, rsi_15m=40.0)   # SHORT exit -> next must be LONG
    d = s.on_3m_close(rsi_3m=40.0, rsi_15m=40.0)
    assert d.signal is Signal.NONE             # repeat short blocked
    d = s.on_3m_close(rsi_3m=60.0, rsi_15m=60.0)
    assert d.signal is Signal.LONG_ENTRY
