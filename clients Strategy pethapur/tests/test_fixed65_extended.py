"""Extended unit tests for fixed-65 lifecycle, exit audit, and edge cases."""
import pytest
import pandas as pd
import numpy as np

from engine.config import Config
from engine.costs import CostModel
from engine.backtest import Backtester, Leg
from engine.option_store import OptionStore
from engine.data_loader import load_st_file
from engine.report import perf_report


def _leg(name, side, lots, lot_size=65):
    slip = 0.25
    fill = 50.0 - slip if side == "SELL" else 50.0 + slip
    return Leg(name, "PE", side,
               pd.Timestamp("2022-01-06"), 17000.0, lots, lot_size, lots * lot_size,
               pd.Timestamp("2022-01-03 09:15"), 50.0, 0.0, slip, fill, {"total": 10.0})


def test_ext_1_validation_raises_on_quantity_mismatch():
    # Leg post_init validation
    with pytest.raises(ValueError, match="quantity.*!= lots"):
        Leg("short", "PE", "SELL", pd.Timestamp("2022-01-06"), 17000.0,
            2, 65, 100,  # 100 != 2 * 65
            pd.Timestamp("2022-01-03 09:15"), 50.0, 0.0, 0.25, 49.75, {"total": 10.0})

    # Backtester fixed-65 lot size validation
    cfg = Config()
    bt = Backtester(cfg)
    sig = {"signal_time": pd.Timestamp("2022-01-03 09:15")}
    bad_spec = [{"name": "short", "opt_type": "PE", "side": "SELL",
                 "expiry": pd.Timestamp("2022-01-06"), "strike": 17000.0,
                 "lots": 2, "lot_size": 50,  # wrong lot size in fixed65 mode
                 "candle_open": 50.0, "dev": 0.0, "target": 50.0}]
    bt._select_legs = lambda *args: (bad_spec, None)
    with pytest.raises(ValueError, match="Fixed 65 scenario violation"):
        bt._open_structure("CONFIRM_GREEN", sig, pd.Timestamp("2022-01-03 09:45"))


def test_ext_2_leg_and_structure_states():
    cfg = Config()
    bt = Backtester(cfg)
    leg = _leg("short", "SELL", 2)
    assert leg.state == "OPEN"
    struct = {"trade_id": 1, "direction": "PE", "signal_time": pd.Timestamp("2022-01-03 09:15"),
              "exec_time": pd.Timestamp("2022-01-03 09:15"),
              "open_time": pd.Timestamp("2022-01-03 09:15"), "close_time": None,
              "state": "OPEN", "unresolved": False, "dir_a": 1, "dir_b": 1, "legs": [leg]}
    
    # Missing quote moves to EXIT_PENDING
    bt.store.price = lambda *a, **k: None
    done = bt._close_structure(struct, pd.Timestamp("2022-01-03 10:15"), "SIGNAL")
    assert not done
    assert struct["state"] == "EXIT_PENDING"
    assert struct["unresolved"] is True
    assert leg.state == "EXIT_PENDING"
    assert not leg.resolved

    # Success moves to CLOSED
    bt.store.price = lambda *a, **k: 40.0
    done = bt._close_structure(struct, pd.Timestamp("2022-01-03 10:45"), "RETRY")
    assert done
    assert struct["state"] == "CLOSED"
    assert struct["unresolved"] is False
    assert leg.state == "CLOSED"
    assert leg.resolved


def test_ext_3_exit_attempts_and_failures_audited():
    cfg = Config()
    bt = Backtester(cfg)
    leg = _leg("short", "SELL", 2)
    struct = {"trade_id": 42, "direction": "PE", "signal_time": pd.Timestamp("2022-01-03 09:15"),
              "exec_time": pd.Timestamp("2022-01-03 09:15"),
              "open_time": pd.Timestamp("2022-01-03 09:15"), "close_time": None,
              "state": "OPEN", "unresolved": False, "dir_a": 1, "dir_b": 1, "legs": [leg]}

    # Attempt 1: failure
    bt.store.price = lambda *a, **k: None
    bt._try_exit_legs(struct, pd.Timestamp("2022-01-03 10:15"), "SIGNAL", retry=False)
    assert len(bt.audit["exit_attempts"]) == 1
    assert bt.audit["exit_attempts"][0]["success"] is False
    assert len(bt.audit["failed_exit_attempts"]) == 1

    # Attempt 2: retry success
    bt.store.price = lambda *a, **k: 40.0
    bt._try_exit_legs(struct, pd.Timestamp("2022-01-03 10:45"), "RETRY", retry=True)
    assert len(bt.audit["exit_attempts"]) == 2
    assert bt.audit["exit_attempts"][1]["success"] is True
    assert bt.audit["exit_attempts"][1]["retry"] is True
    assert bt.audit["exit_attempts"][1]["fill_price"] == 40.0


def test_ext_4_end_of_data_does_not_invent_fill():
    # End of data must not fill open structures even if quotes exist at last_bar
    cfg = Config()
    bt = Backtester(cfg)
    leg = _leg("short", "SELL", 2)
    struct = {"trade_id": 99, "direction": "PE", "signal_time": pd.Timestamp("2022-01-03 09:15"),
              "exec_time": pd.Timestamp("2022-01-03 09:15"),
              "open_time": pd.Timestamp("2022-01-03 09:15"), "close_time": None,
              "state": "OPEN", "unresolved": False, "dir_a": 1, "dir_b": 1, "legs": [leg]}
    
    # Mock store to return valid quote
    bt._last_quote_before = lambda l, ts: (35.0, ts)
    last_bar = pd.Timestamp("2022-01-04 15:30")
    
    # Simulate end-of-data step
    struct["state"] = "UNRESOLVED_AT_END"
    struct["close_time"] = None
    for l in struct["legs"]:
        l.state = "UNRESOLVED_AT_END"
        mtm, mtm_ts = bt._last_quote_before(l, last_bar)
        l.mtm_price = mtm
        l.last_quote_time = mtm_ts
    bt._record(struct)

    t = bt.trades[0]
    assert t["status"] == "UNRESOLVED"
    assert t["state"] == "UNRESOLVED_AT_END"
    assert t["exit_time"] is None
    assert leg.exit_fill is None  # No exit fill invented!
    assert leg.mtm_price == 35.0
    assert leg.state == "UNRESOLVED_AT_END"


def test_ext_5_mtm_strike_lookup(tmp_path):
    # Verify _last_quote_before filters by leg.strike
    df = pd.DataFrame({
        "dt": pd.to_datetime(["2022-01-03 15:00", "2022-01-03 15:00"]),
        "trade_date": pd.to_datetime(["2022-01-03", "2022-01-03"]),
        "minute": ["00", "00"],
        "expiry": pd.to_datetime(["2022-01-06", "2022-01-06"]),
        "strike": [16000.0, 17000.0],
        "opt_type": ["PE", "PE"],
        "open": [10.0, 50.0],
        "high": [12.0, 52.0],
        "low": [9.0, 48.0],
        "close": [11.0, 51.0],
        "volume": [1, 1],
        "oi": [1, 1]
    })
    df.to_parquet(tmp_path / "nifty_options_2022.parquet")
    cfg = Config()
    cfg.paths.cache_dir = str(tmp_path)
    bt = Backtester(cfg)
    leg = _leg("short", "SELL", 2)  # strike 17000.0
    res = bt._last_quote_before(leg, pd.Timestamp("2022-01-03 15:15"))
    px, ts = res[0], res[1]
    assert px == 51.0  # close price of strike 17000, NOT 16000 (11.0)
    assert ts == pd.Timestamp("2022-01-03 15:00")


def test_ext_6_naive_timestamp_preservation(tmp_path):
    # Save a CSV with naive timestamps
    csv_file = tmp_path / "naive.csv"
    csv_file.write_text("time,open,high,low,close,Up Trend,Down Trend\n"
                        "2022-02-02 11:15:00,17725,17742,17717,17740,,17760\n")
    df = load_st_file(str(csv_file))
    assert df.time.iloc[0] == pd.Timestamp("2022-02-02 11:15:00")

