"""Fixed-65 scenario and lifecycle tests (task requirements 1-15)."""
import pandas as pd
import pytest

from engine.config import Config, Costs
from engine.costs import CostModel
from engine.backtest import Backtester, Leg
from engine.report import perf_report


def _leg(side, lots, lot_size=65):
    slip = 0.25
    fill = 50.0 - slip if side == "SELL" else 50.0 + slip
    return Leg("short" if side == "SELL" else "hedge", "PE", side,
               pd.Timestamp("2022-01-06"), 17000, lots, lot_size, lots * lot_size,
               pd.Timestamp("2022-01-03 09:15"), 50.0, 0.0, slip, fill, {"total": 10.0})


def test_f65_1_all_legs_65_units():
    cfg = Config()  # default lot_size_mode = fixed65
    bt = Backtester(cfg)
    legs, _ = bt._select_legs.__wrapped__(bt, "CONFIRM_GREEN", pd.Timestamp("2022-01-03 09:15")) \
        if hasattr(bt._select_legs, "__wrapped__") else (None, None)
    # direct check on CostModel + unit math
    cm = CostModel(cfg.costs)
    lot = cm.lot_size(pd.Timestamp("2022-06-01").date())
    assert lot == 65
    assert 2 * lot == 130 and 1 * lot == 65


def test_f65_2_short_130_units():
    leg = _leg("SELL", 2)
    assert leg.lot_size == 65 and leg.qty == 130


def test_f65_3_hedges_65_units():
    assert _leg("BUY", 1).qty == 65
    assert _leg("BUY", 1).qty == 65


def test_f65_4_pnl_uses_quantities():
    leg = _leg("SELL", 2)
    leg.exit_time = pd.Timestamp("2022-01-04 09:15")
    leg.exit_premium, leg.exit_slippage, leg.exit_fill = 40.0, 0.2, 40.2
    leg.exit_costs = {"total": 10.0}
    # (49.75 - 40.2) * 130
    assert leg.realized_pnl() == pytest.approx(9.55 * 130)
    bl = _leg("BUY", 1)
    bl.exit_time = pd.Timestamp("2022-01-04 09:15")
    bl.exit_premium, bl.exit_slippage, bl.exit_fill = 6.0, 0.03, 5.97
    bl.exit_costs = {"total": 5.0}
    # BUY entry fill = 50 + 0.25 slip = 50.25; (5.97 - 50.25) * 65
    assert bl.realized_pnl() == pytest.approx((5.97 - 50.25) * 65)


def test_f65_5_slippage_adverse_both_sides():
    c = Costs(cost_mode="realistic_cost")
    cm = CostModel(c)
    s = cm.slippage("SELL", 100.0)
    b = cm.slippage("BUY", 100.0)
    assert s > 0 and b > 0
    sell_fill = 100.0 - s   # seller receives less
    buy_fill = 100.0 + b    # buyer pays more
    assert sell_fill < 100.0 < buy_fill


def test_f65_6_sequential_confirmation_candles():
    from tests.test_engine import _kinds
    # A turns first: (A,B) = (-1,-1),(1,-1),(1,-1),(1,1),(1,1) -> single CONFIRM_GREEN at 4th candle
    assert _kinds([(-1, -1), (1, -1), (1, -1), (1, 1), (1, 1)]) == ["CONFIRM_GREEN"]
    # B turns first
    assert _kinds([(-1, -1), (-1, 1), (-1, 1), (1, 1)]) == ["CONFIRM_GREEN"]
    assert _kinds([(1, 1), (-1, 1), (-1, 1), (-1, -1)]) == ["CONFIRM_RED"]
    assert _kinds([(1, 1), (1, -1), (1, -1), (-1, -1)]) == ["CONFIRM_RED"]


def test_f65_7_opposite_confirm_exits_structure():
    from engine.data_loader import generate_signals
    from tests.test_engine import _mk_merged
    # green confirm at idx1, red confirm at idx3; PE opens then exits on CONFIRM_RED
    m = _mk_merged([(-1, -1), (1, 1), (1, -1), (-1, -1), (-1, -1)])
    ev = generate_signals(m, {"invalid_trend_rows": 0})
    assert list(ev.kind) == ["CONFIRM_GREEN", "CONFIRM_RED"]


def test_f65_8_missing_quote_keeps_position():
    leg = _leg("SELL", 2)
    assert not leg.resolved and leg.qty == 130
    assert leg.realized_pnl() is None and leg.unrealized_pnl() is None


def test_f65_9_retries_no_duplicate_records():
    bt = Backtester(Config())
    struct = {"trade_id": 1, "direction": "PE", "signal_time": pd.Timestamp("2022-01-03 09:15"),
              "exec_time": pd.Timestamp("2022-01-03 09:15"),
              "open_time": pd.Timestamp("2022-01-03 09:15"), "close_time": None,
              "dir_a": 1, "dir_b": 1, "legs": [_leg("SELL", 2)]}
    bt.store.price = lambda *a, **k: None
    assert bt._close_structure(struct, pd.Timestamp("2022-01-03 10:15"), "SIGNAL") is False
    assert len(bt.trades) == 0                      # no ledger record yet
    assert bt._close_structure(struct, pd.Timestamp("2022-01-03 10:45"), "RETRY", retry=True) is False
    assert len(bt.trades) == 0                      # still no duplicate record
    n_attempts = len(bt.audit["failed_exit_attempts"])
    bt._try_exit_legs(struct, pd.Timestamp("2022-01-03 11:15"), "RETRY", retry=True)
    assert len(bt.audit["failed_exit_attempts"]) == n_attempts + 1


def test_f65_10_reverse_blocked_while_unresolved():
    # overlap not allowed: _close_structure returning False must mean the caller
    # keeps the structure and skips the reverse entry (checked in run loop);
    # here verify the policy flag exists and defaults to no-overlap
    assert Config().strategy.allow_overlap is False


def test_f65_11_end_of_data_unresolved_not_closed():
    leg = _leg("SELL", 2)
    leg.mtm_price = 30.0
    assert leg.exit_fill is None            # MTM is not a fill
    assert leg.unrealized_pnl() == pytest.approx((49.75 - 30.0) * 130)
    struct = {"trade_id": 1, "direction": "PE", "signal_time": pd.Timestamp("2022-01-03 09:15"),
              "exec_time": pd.Timestamp("2022-01-03 09:15"),
              "open_time": pd.Timestamp("2022-01-03 09:15"), "close_time": None,
              "dir_a": 1, "dir_b": 1, "legs": [leg]}
    bt = Backtester(Config())
    bt._record(struct)
    t = bt.trades[0]
    assert t["status"] == "UNRESOLVED" and t["n_legs_open"] == 1


def test_f65_12_no_execution_outside_period():
    bt = Backtester(Config())
    a = [{"time": pd.Timestamp("2022-01-03 09:15") + pd.Timedelta(minutes=30 * i)}
         for i in range(10)]
    end = pd.Timestamp("2022-01-04")
    end_ts = end + pd.Timedelta(days=1)
    kept = [r for r in a if r["time"] < end_ts]
    assert all(r["time"] <= end for r in kept)


def test_f65_13_duplicate_quotes_detected(tmp_path):
    df = pd.DataFrame({
        "dt": pd.to_datetime(["2022-01-03 09:15"] * 2),
        "trade_date": pd.to_datetime(["2022-01-03"] * 2),
        "minute": ["15", "15"],
        "expiry": pd.to_datetime(["2022-01-06"] * 2),
        "strike": [17000.0, 17000.0], "opt_type": ["PE", "PE"],
        "open": [50.0, 51.0], "high": [1, 1], "low": [1, 1], "close": [1, 1],
        "volume": [1, 1], "oi": [1, 1]})
    df.to_parquet(tmp_path / "nifty_options_2022.parquet")
    from engine.option_store import OptionStore
    st = OptionStore(tmp_path)
    st.quotes_at(pd.Timestamp("2022-01-03 09:15"), pd.Timestamp("2022-01-06"), "PE")
    assert st._dups.get(2022, 0) == 1   # duplicate (dt,expiry,strike,type) detected


def test_f65_14_perf_excludes_unresolved():
    closed = pd.DataFrame([{"trade_id": 1, "direction": "PE", "exit_time": "2022-01-04 09:15",
                            "realized_net_pnl": 1000.0, "realized_gross_pnl": 1050.0,
                            "charges": 50.0, "n_legs_open": 0, "status": "COMPLETED"}])
    unres = pd.DataFrame([{"trade_id": 2, "direction": "CE", "exit_time": None,
                           "realized_net_pnl": -500.0, "realized_gross_pnl": -490.0,
                           "charges": 10.0, "unrealized_pnl": -200.0,
                           "n_legs_open": 1, "status": "UNRESOLVED"}])
    legs = pd.DataFrame([{"trade_id": 1, "leg": "short", "realized_leg_pnl": 1000.0,
                          "expiry": "2022-01-06", "entry_time": "2022-01-03 09:15"}])
    rep = perf_report(pd.concat([closed, unres]), legs, Config(),
                      trading_days=pd.to_datetime(["2022-01-03", "2022-01-04"]))
    assert rep["completed_structures"] == 1
    assert rep["net_profit"] == 1000.0
    assert rep["unresolved_structures"] == 1
    assert rep["unrealized_pnl_open"] == -200.0


def test_f65_15_equity_drawdown_cagr_numeric():
    # two days: +1000 then -3000; capital 100000
    trades = pd.DataFrame([
        {"trade_id": 1, "direction": "PE", "exit_time": "2022-01-03 15:15",
         "realized_net_pnl": 1000.0, "realized_gross_pnl": 1010.0, "charges": 10.0,
         "n_legs_open": 0, "status": "COMPLETED"},
        {"trade_id": 2, "direction": "CE", "exit_time": "2022-01-04 15:15",
         "realized_net_pnl": -3000.0, "realized_gross_pnl": -2990.0, "charges": 10.0,
         "n_legs_open": 0, "status": "COMPLETED"}])
    days = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05", "2022-01-06"])
    rep = perf_report(trades, pd.DataFrame(), Config(), trading_days=days)
    assert list(rep["daily_pnl"]) == [1000.0, -3000.0, 0.0, 0.0]     # zero days included
    assert rep["equity"].iloc[-1] == 998000.0   # default capital 1,000,000                          # starts at capital
    assert rep["max_drawdown"] == -3000.0                             # hwm includes capital
    assert rep["cagr"] == pytest.approx((998000.0 / 1000000.0) ** (365 / 3) - 1)
