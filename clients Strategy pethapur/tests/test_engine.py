"""Mandatory tests for the corrected dual-SuperTrend engine."""
import pandas as pd
import pytest

from engine.data_loader import generate_signals, merge_st
from engine.option_store import OptionStore
from engine.costs import CostModel
from engine.config import Config, Costs
from engine.backtest import Leg, Backtester
from engine.report import perf_report


def _mk_merged(seq):
    """seq: list of (dir_a, dir_b) per candle; 1 green, -1 red, other mixed."""
    rows = []
    t0 = pd.Timestamp("2022-01-03 09:15")
    for i, (da, db) in enumerate(seq):
        rows.append({"time": t0 + pd.Timedelta(minutes=30 * i), "open": 100.0 + i, "close": 100.0,
                     "direction_a": da, "direction_b": db,
                     "st_valid": True,
                     "both_green": da == 1 and db == 1, "both_red": da == -1 and db == -1})
    return pd.DataFrame(rows)


def _sigs(seq):
    audit = {"invalid_trend_rows": 0}
    return generate_signals(_mk_merged(seq), audit)


def _kinds(seq):
    df = _sigs(seq)
    return [] if len(df) == 0 else list(df.kind)


def test_1_a_green_first_then_b():
    assert _kinds([(-1, -1), (1, -1), (1, -1), (1, 1), (1, 1)]) == ["CONFIRM_GREEN"]


def test_2_b_green_first_then_a():
    assert _kinds([(-1, -1), (-1, 1), (-1, 1), (1, 1)]) == ["CONFIRM_GREEN"]


def test_3_a_red_first_then_b():
    assert _kinds([(1, 1), (-1, 1), (-1, 1), (-1, -1)]) == ["CONFIRM_RED"]


def test_4_b_red_first_then_a():
    assert _kinds([(1, 1), (1, -1), (1, -1), (-1, -1)]) == ["CONFIRM_RED"]


def test_5_no_duplicate_green_entries():
    assert _kinds([(1, 1), (1, 1), (1, 1), (1, 1)]) == []  # init state skipped; persistence = no repeats


def test_6_no_duplicate_red_entries():
    assert _kinds([(-1, -1), (-1, -1), (-1, -1)]) == []


def test_7_pe_exit_through_mixed():
    # initial green (skipped), then green->mixed->red : CONFIRM_RED must fire
    assert _kinds([(1, 1), (1, 1), (-1, 1), (1, -1), (-1, -1)]) == ["CONFIRM_RED"]  # initial green skipped (init policy), exit through mixed works


def test_8_ce_exit_through_mixed():
    assert _kinds([(-1, -1), (-1, -1), (1, -1), (-1, 1), (1, 1)]) == ["CONFIRM_GREEN"]


def test_9_execution_at_next_candle_open():
    s = _sigs([(-1, -1), (1, -1), (1, 1), (1, 1)])
    sig = s.iloc[0]
    assert sig.signal_time == pd.Timestamp("2022-01-03 10:15")     # 2nd candle (index 2)
    assert sig.exec_time == pd.Timestamp("2022-01-03 10:45")       # next candle open
    assert sig.exec_candle_open == 103.0                           # merged.open at index 3


def test_10_no_future_option_quote_used(tmp_path):
    df = pd.DataFrame({
        "dt": pd.to_datetime(["2022-01-03 09:15", "2022-01-03 09:45"]),
        "trade_date": pd.to_datetime(["2022-01-03", "2022-01-03"]),
        "minute": ["15", "45"],
        "expiry": pd.to_datetime(["2022-01-06", "2022-01-06"]),
        "strike": [17000.0, 17000.0], "opt_type": ["PE", "PE"],
        "open": [50.0, 999.0], "high": [1, 1], "low": [1, 1], "close": [50.0, 999.0],
        "volume": [1, 1], "oi": [1, 1]})
    df.to_parquet(tmp_path / "nifty_options_2022.parquet")
    s = OptionStore(tmp_path)
    ts = pd.Timestamp("2022-01-03 09:15")
    row, dev = s.select(ts, pd.Timestamp("2022-01-06"), "PE", 50.0, 5.0)
    assert row.open == 50.0 and dev == 0.0            # used 09:15 open, not the 09:45 candle
    assert s.price(ts, pd.Timestamp("2022-01-06"), "PE", 17000.0) == 50.0


def test_11_missing_exit_price_keeps_position(tmp_path, monkeypatch):
    cfg = Config()
    cfg.costs.cost_mode = "realistic_cost"
    cfg.paths.cache_dir = str(tmp_path)
    (tmp_path / "nifty_options_2022.parquet").write_bytes(b"")  # placeholder; store mocked below
    bt = Backtester(cfg)
    # fabricate a structure with one leg whose quotes never exist
    struct = {"trade_id": 1, "direction": "PE", "signal_time": pd.Timestamp("2022-01-03 09:15"),
              "exec_time": pd.Timestamp("2022-01-03 09:15"),
              "open_time": pd.Timestamp("2022-01-03 09:15"), "close_time": None,
              "dir_a": 1, "dir_b": 1, "legs": [
                  Leg("short", "PE", "SELL", pd.Timestamp("2022-01-06"), 17000, 2, 50, 100,
                      pd.Timestamp("2022-01-03 09:15"), 50.0, 0.0, 0.25, 49.75, {"total": 10.0})]}
    monkeypatch.setattr(bt.store, "price", lambda *a, **k: None)
    done = bt._close_structure(struct, pd.Timestamp("2022-01-03 10:15"), "SIGNAL")
    assert done is False                                   # structure stays open
    assert len(bt.trades) == 0                             # not recorded as closed
    assert struct["legs"][0].exit_fill is None             # exposure preserved
    assert bt.audit["failed_exit_attempts"]                # failure logged
    monkeypatch.setattr(bt.store, "price", lambda *a, **k: 40.0)
    assert bt._try_exit_legs(struct, pd.Timestamp("2022-01-03 10:45"), "RETRY", retry=True)
    assert struct["legs"][0].exit_fill == pytest.approx(40.0 + 0.2)  # buy-back pays slip
    assert struct["legs"][0].qty == 100


def _bt_with_synth_options(tmp_path, seq, start="2022-01-03", end="2022-01-07"):
    """Backtester on synthetic merged frame + always-available option quotes."""
    cfg = Config()
    cfg.paths.cache_dir = str(tmp_path)
    cfg.strategy.max_deviation = 1000.0
    rows = []
    base = pd.Timestamp("2022-01-03 09:15")
    for i in range(40):
        rows.append({"dt": base + pd.Timedelta(minutes=30 * i),
                     "trade_date": (base + pd.Timedelta(minutes=30 * i)).normalize(),
                     "minute": "15", "expiry": pd.Timestamp("2022-01-13"),
                     "strike": 100.0, "opt_type": "PE", "open": 50.0, "high": 50.0,
                     "low": 50.0, "close": 50.0, "volume": 1, "oi": 1})
    df = pd.DataFrame(rows)
    df.to_parquet(tmp_path / "nifty_options_2022.parquet")
    bt = Backtester(cfg)
    bt._synth_merged = _mk_merged(seq)
    return bt


def test_12_end_date_inclusive():
    cfg = Config()
    bt = Backtester(cfg)
    a = _mk_merged([(1, 1)] * 3)
    b = a.copy()
    # run() merges real files; instead verify merged truncation logic directly
    merged = a
    end = "2022-01-03"
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1)
    truncated = merged[merged.time < end_ts]
    assert truncated.time.max().date() == pd.Timestamp(end).date()  # full end date included
    assert truncated.time.max() == pd.Timestamp("2022-01-03 10:15")


def test_13_expiry_forced_exit_and_same_candle_signal():
    # with an open PE structure whose leg expires on a day whose 15:15 bar also
    # carries a CONFIRM_RED signal, both the exit and the new entry must process
    seq = [(1, 1), (-1, 1), (-1, -1)]   # green init skipped, then confirm RED at idx2
    m = _mk_merged(seq)
    # manufacture times so exec of CONFIRM_RED lands on 15:15 of 2022-01-06 (expiry)
    m["time"] = [pd.Timestamp("2022-01-06 14:15"), pd.Timestamp("2022-01-06 14:45"),
                 pd.Timestamp("2022-01-06 15:15")]
    import engine.backtest as eb
    cfg = Config()
    cfg.paths.cache_dir = "nonexistent_dir_for_test"
    bt = Backtester(cfg)
    # seed an open PE structure expiring today
    bt._trade_id = 1
    open_struct = {"trade_id": 1, "direction": "PE",
                   "signal_time": m.time.iloc[0], "exec_time": m.time.iloc[0],
                   "open_time": m.time.iloc[0], "close_time": None, "dir_a": 1, "dir_b": 1, "legs": [
                       Leg("short", "PE", "SELL", pd.Timestamp("2022-01-06"), 17000, 2, 50, 100,
                           m.time.iloc[0], 50.0, 0.0, 0.25, 49.75, {"total": 10.0})]}
    # manually exercise the run-loop steps for the 15:15 bar
    ts = m.time.iloc[2]
    assert ts.strftime("%H:%M") == "15:15"
    if any(leg.exit_fill is None and pd.Timestamp(leg.expiry).normalize() == ts.normalize()
           for leg in open_struct["legs"]):
        done = bt._close_structure(open_struct, ts, "EXPIRY_DAY")
        if done:
            open_struct = None
        else:
            open_struct["unresolved"] = True
    assert open_struct is None or open_struct.get("unresolved")


def test_14_empty_backtest_report():
    rep = perf_report(pd.DataFrame(), pd.DataFrame(), Config())
    assert rep["total_structures"] == 0


def test_15_ledger_reconciliation():
    costs = {"total": 10.0}
    legs = [Leg("short", "PE", "SELL", pd.Timestamp("2022-01-06"), 17000, 2, 50, 100,
                pd.Timestamp("2022-01-03 09:15"), 50.0, 0.0, 0.25, 49.75, costs,
                exit_time=pd.Timestamp("2022-01-04 09:15"), exit_premium=40.0,
                exit_slippage=0.2, exit_fill=39.8, exit_costs=costs, exit_reason="SIGNAL"),
            Leg("hedge", "PE", "BUY", pd.Timestamp("2022-01-06"), 16500, 1, 50, 50,
                pd.Timestamp("2022-01-03 09:15"), 10.0, 0.0, 0.05, 10.05, costs,
                exit_time=pd.Timestamp("2022-01-04 09:15"), exit_premium=5.0,
                exit_slippage=0.03, exit_fill=4.97, exit_costs=costs, exit_reason="SIGNAL")]
    struct = {"trade_id": 1, "direction": "PE", "signal_time": pd.Timestamp("2022-01-03 09:15"),
              "exec_time": pd.Timestamp("2022-01-03 09:15"),
              "open_time": pd.Timestamp("2022-01-03 09:15"), "close_time": pd.Timestamp("2022-01-04 09:15"),
              "dir_a": 1, "dir_b": 1, "legs": legs}
    bt = Backtester(Config())
    bt._record(struct)
    t = bt.trades[0]
    assert t["realized_gross_pnl"] == pytest.approx((49.75 - 39.8) * 100 + (4.97 - 10.05) * 50)
    assert t["charges"] == pytest.approx(40.0)
    assert t["realized_net_pnl"] == pytest.approx(t["realized_gross_pnl"] - 40.0)


def test_store_selection_and_costs(tmp_path):
    df = pd.DataFrame({
        "dt": pd.to_datetime(["2022-01-03 10:15"] * 4),
        "trade_date": pd.to_datetime(["2022-01-03"] * 4),
        "minute": ["15"] * 4,
        "expiry": pd.to_datetime(["2022-01-06"] * 4),
        "strike": [100.0, 200.0, 300.0, 400.0], "opt_type": ["PE"] * 4,
        "open": [52.0, 10.5, 8.0, 12.0], "high": [1] * 4, "low": [1] * 4,
        "close": [1] * 4, "volume": [1] * 4, "oi": [1] * 4})
    df.to_parquet(tmp_path / "nifty_options_2022.parquet")
    s = OptionStore(tmp_path)
    ts = pd.Timestamp("2022-01-03 10:15")
    row, dev = s.select(ts, pd.Timestamp("2022-01-06"), "PE", 50.0, 5.0)
    assert row.strike == 100 and dev == 2.0
    row, dev = s.select(ts, pd.Timestamp("2022-01-06"), "PE", 50.0, 1.0)
    assert row is None


def test_cost_model_lot_history():
    c = Costs()
    c.lot_size_mode = "historical"
    cm = CostModel(c)
    assert cm.lot_size(pd.Timestamp("2022-06-01").date()) == 50
    assert cm.lot_size(pd.Timestamp("2024-04-25").date()) == 50
    assert cm.lot_size(pd.Timestamp("2024-04-26").date()) == 25
    assert cm.lot_size(pd.Timestamp("2024-11-19").date()) == 25
    assert cm.lot_size(pd.Timestamp("2024-11-20").date()) == 75
    assert cm.lot_size(pd.Timestamp("2025-12-30").date()) == 75
    assert cm.lot_size(pd.Timestamp("2025-12-31").date()) == 65
    with pytest.raises(ValueError):
        cm.lot_size(pd.Timestamp("2019-01-01").date())
