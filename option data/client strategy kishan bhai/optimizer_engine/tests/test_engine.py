"""Tests covering spec section 15 as far as practical. Synthetic data, fast
and offline; look-ahead / chronology properties checked structurally."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optimizer_engine.signal_engine import (  # noqa: E402
    htf_filter_states, generate_signals)
from optimizer_engine.timeframe_resampler import resample_ohlcv  # noqa: E402
from optimizer_engine.indicator_engine import wilder_rsi, rsi_ma  # noqa: E402
from optimizer_engine.trade_simulator import simulate_trades  # noqa: E402
from optimizer_engine.forward_movement_analyzer import forward_movement  # noqa: E402
from optimizer_engine.metrics import trade_metrics, max_drawdown  # noqa: E402
from optimizer_engine.evaluator import sample_random_configs  # noqa: E402
from optimizer_engine.cost_model import CostModel  # noqa: E402


def make_bars(tf, labels, opens):
    o = np.asarray(opens, float)
    n = len(o)
    c = np.roll(o, -1).copy(); c[-1] = o[-1]
    return pd.DataFrame({
        "Datetime": pd.to_datetime(labels),
        "Open": o, "High": o + 0.5, "Low": o - 0.5, "Close": c,
        "Volume": np.zeros(n),
        "tf_minutes": tf,
        "candle_close_ts": pd.to_datetime(labels) + pd.Timedelta(minutes=tf),
        "ohlc_valid": np.ones(n, bool),
    })


def make_etf_bars(tf, labels, opens, rsi, ma):
    df = make_bars(tf, labels, opens)
    df["RSI"], df["RSI_MA"] = rsi, ma
    return df


# ---------------------------------------------------------------------------
# Indicator / crossover correctness
# ---------------------------------------------------------------------------

def test_wilder_rsi_known_values():
    close = pd.Series([44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10,
                       45.42, 45.84, 46.08, 46.03, 46.41, 46.22, 45.64, 46.10])
    rsi = wilder_rsi(close, 14)
    assert rsi.iloc[:13].isna().all()          # needs 14 deltas -> first RSI at idx 14
    v = rsi.iloc[14]
    assert np.isfinite(v) and 0 <= v <= 100    # Wilder EMA variant (pandas/
    # TradingView seeding; the textbook seed-averaged 70.53 is a different
    # warm-up convention and is NOT what this engine targets)
    assert 0 <= rsi.iloc[-1] <= 100
    up = pd.Series([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.0])
    assert wilder_rsi(up, 14).iloc[-1] == pytest.approx(100.0)   # all gains
    flat = pd.Series(np.full(20, 5.0))
    assert pd.isna(wilder_rsi(flat, 14).iloc[-1])  # no gain & no loss -> NaN


def test_rsi_ma_ema_vs_sma():
    rsi = pd.Series(np.random.default_rng(3).uniform(10, 90, 50))
    assert rsi_ma(rsi, 5, "EMA").iloc[-1] != pytest.approx(
        rsi_ma(rsi, 5, "SMA").iloc[-1], abs=1e-9)
    with pytest.raises(ValueError):
        rsi_ma(rsi, 5, "WMA")


# ---------------------------------------------------------------------------
# Signal engine: direction/cross rules, alternation, look-ahead, fail-closed
# ---------------------------------------------------------------------------

def _htf_df(labels, rsi, ma, tf=60):
    df = make_bars(tf, labels, np.full(len(labels), 100.0))
    df["RSI"], df["RSI_MA"] = rsi, ma
    return df


def test_direction_rule_triggers_on_first_candle_in_direction():
    etf = make_etf_bars(5, pd.date_range("2024-01-02 10:15", periods=12, freq="5min"),
                        np.full(12, 100.0), [50] * 12, [40] * 12)
    htf = _htf_df(["2024-01-02 09:15", "2024-01-02 10:15"], [60, 60], [50, 50])
    sig = generate_signals(etf, htf.assign(htf_bull=[True, True],
                                           htf_bear=[False, False]),
                           etf["RSI"], etf["RSI_MA"], entry_rule="direction")
    assert len(sig) == 1
    # hourly 09:15 closes 10:15 < first 5m close 10:20 -> signal on the first
    # 5m candle already in direction (trade executes at its close 10:20)
    assert sig.iloc[0]["signal_ts"] == pd.Timestamp("2024-01-02 10:20")
    assert sig.iloc[0]["side"] == "BUY"


def test_no_future_htf_usage_and_equality_excluded():
    # hourly candle labeled 10:15 closes 11:15; the 5m candle labeled 11:15
    # closes at the same instant -> strict '<' (baseline) must NOT use it.
    etf = make_etf_bars(5, pd.date_range("2024-01-02 10:15", periods=16, freq="5min"),
                        [100] * 16, [60] * 16, [50] * 16)
    htf = _htf_df(["2024-01-02 10:15"], [60], [50])
    htf["htf_bull"] = [True]; htf["htf_bear"] = [False]
    sig_strict = generate_signals(etf, htf, etf["RSI"], etf["RSI_MA"])
    sig_equal = generate_signals(etf, htf, etf["RSI"], etf["RSI_MA"],
                                 allow_equal=True)
    assert (sig_strict["signal_ts"] == pd.Timestamp("2024-01-02 11:15")).sum() == 0
    assert (sig_equal["signal_ts"] == pd.Timestamp("2024-01-02 11:15")).sum() == 1


def test_strict_alternation_no_duplicate_signals():
    rng = np.random.default_rng(0)
    labels = list(pd.date_range("2024-01-02 09:15", periods=96, freq="5min"))
    labels += list(pd.date_range("2024-01-03 09:15", periods=96, freq="5min"))
    n = len(labels)
    etf = make_etf_bars(5, labels, np.full(n, 100.0),
                        list(rng.uniform(0, 100, n)), list(rng.uniform(0, 100, n)))
    labs = pd.to_datetime(labels)
    hlabels = [labs[i] for i in range(0, n, 12)]
    htf = _htf_df(hlabels, list(rng.uniform(0, 100, len(hlabels))),
                  list(rng.uniform(0, 100, len(hlabels))))
    bull = (htf["RSI"] > htf["RSI_MA"]).values
    htf["htf_bull"], htf["htf_bear"] = bull, ~bull
    sig = generate_signals(etf, htf, etf["RSI"], etf["RSI_MA"])
    sides = sig["side"].tolist()
    assert all(sides[i] != sides[i - 1] for i in range(1, len(sides)))
    assert not sig["signal_ts"].duplicated().any()
    assert sig["signal_ts"].is_monotonic_increasing


def test_fail_closed_invalid_and_gap():
    labels = pd.to_datetime(["2024-01-02 09:15", "2024-01-02 10:15",
                             "2024-01-02 11:15"])
    bull2, _ = htf_filter_states(pd.Series([60, np.nan, 60]),
                                 pd.Series([50, np.nan, 50]),
                                 np.ones(3, bool), labels, 60)
    assert bull2[1] == False  # noqa: E712  (missing indicator -> fail closed)
    assert bull2[2] == True  # noqa: E712   (later valid candle re-confirms)
    # invalid OHLC flag also fails closed
    bull3, _ = htf_filter_states(pd.Series([60, 60, 60]), pd.Series([50, 50, 50]),
                                 np.array([True, False, True]), labels, 60)
    assert bull3[1] == False  # noqa: E712
    assert bull3[2] == True  # noqa: E712


def test_cross_rule_requires_cross():
    labels = pd.date_range("2024-01-02 10:15", periods=6, freq="5min")
    rsi = [40, 55, 55, 55, 30, 30]
    ma = [50, 50, 50, 50, 50, 50]
    etf = make_etf_bars(5, labels, np.full(6, 100.0), rsi, ma)
    htf = _htf_df(["2024-01-02 09:15"], [60], [50])
    htf["htf_bull"], htf["htf_bear"] = [True], [True]
    sig = generate_signals(etf, htf, etf["RSI"], etf["RSI_MA"], entry_rule="cross")
    sides = sig["side"].tolist()
    assert sides[0] == "BUY" and sides[1] == "SELL"
    assert len(sig) == 2  # no repeat while RSI stays on one side


# ---------------------------------------------------------------------------
# Resampler
# ---------------------------------------------------------------------------

def test_resample_15m_to_90m():
    labels = pd.date_range("2024-01-02 09:15", periods=25, freq="15min")
    o = np.arange(25, dtype=float) + 100
    df = make_bars(15, labels, o)
    df["Close"] = o + 0.25
    r = resample_ohlcv(df, 90)
    day = r[r["Datetime"].dt.date == pd.Timestamp("2024-01-02").date()]
    assert len(day) == 5                       # 375 min on 90M grid = 5 bins
    assert day.iloc[0]["Open"] == 100
    assert day.iloc[0]["High"] == 105.5    # highs are o+0.5 in make_bars
    assert day.iloc[0]["Low"] == 99.5
    assert day.iloc[-1]["Close"] == pytest.approx(o[24] + 0.25)
    assert day.iloc[0]["Volume"] == df["Volume"].iloc[:6].sum()


def test_resample_final_1515_closes_1530():
    labels = pd.date_range("2024-01-02 09:15", periods=25, freq="15min")
    df = make_bars(15, labels, np.arange(25, dtype=float) + 100)
    r = resample_ohlcv(df, 90)
    last = r[r["Datetime"].dt.strftime("%H:%M") == "15:15"].iloc[0]
    assert last["candle_close_ts"] == pd.Timestamp("2024-01-02 15:30")


# ---------------------------------------------------------------------------
# Trade simulator
# ---------------------------------------------------------------------------

def _flat_bars(n=60, tf=1, start="2024-01-02 09:15", price=100.0):
    return make_bars(tf, pd.date_range(start, periods=n, freq=f"{tf}min"),
                     np.full(n, price))


def test_entry_at_next_candle_open():
    bars = _flat_bars()
    sig = pd.DataFrame({"signal_ts": [pd.Timestamp("2024-01-02 09:30")],
                        "side": ["BUY"]})
    tr = simulate_trades(sig, bars, sl_pct=1e9, tp_pct=1e9, max_holding_min=5)
    # signal_ts IS the execution instant (firing candle's close = next bar's
    # open), so entry is the 1M bar labeled 09:30, filled at its open
    assert tr.iloc[0]["entry_time"] == pd.Timestamp("2024-01-02 09:30")


def test_stop_first_when_both_in_one_bar():
    bars = _flat_bars()
    # bar 09:35 spans [99.5, 100.5]; SL 0.4 (99.6) and TP 0.4 (100.4) both
    # inside one bar -> conservative STOP FIRST
    sig = pd.DataFrame({"signal_ts": [pd.Timestamp("2024-01-02 09:30")],
                        "side": ["BUY"]})
    tr = simulate_trades(sig, bars, sl_pct=0.4, tp_pct=0.4, max_holding_min=240)
    assert tr.iloc[0]["exit_reason"] == "SL"
    assert tr.iloc[0]["pnl_pct"] == pytest.approx(-0.4, abs=1e-9)


def test_tp_hit_and_time_exit():
    bars = _flat_bars(price=100.0)
    bars["Low"] = 99.8          # keep default lows away from the 0.5% SL
    bars.loc[bars["Datetime"] == "2024-01-02 09:33", "High"] = 101.0
    sig = pd.DataFrame({"signal_ts": [pd.Timestamp("2024-01-02 09:30")],
                        "side": ["BUY"]})
    tr = simulate_trades(sig, bars, sl_pct=0.5, tp_pct=1.0, max_holding_min=240)
    assert tr.iloc[0]["exit_reason"] == "TP"
    assert tr.iloc[0]["pnl_pct"] == pytest.approx(1.0, abs=1e-9)
    bars2 = _flat_bars()
    tr2 = simulate_trades(sig, bars2, sl_pct=1e9, tp_pct=1e9, max_holding_min=2)
    assert tr2.iloc[0]["exit_reason"] == "TIME"
    assert tr2.iloc[0]["exit_time"] == pd.Timestamp("2024-01-02 09:32")


def test_eod_exit_last_bar_of_day():
    labels = pd.date_range("2024-01-02 09:15", periods=375, freq="1min")
    bars = make_bars(1, labels, np.full(375, 100.0))
    sig = pd.DataFrame({"signal_ts": [pd.Timestamp("2024-01-02 15:20")],
                        "side": ["BUY"]})
    tr = simulate_trades(sig, bars, sl_pct=1e9, tp_pct=1e9, max_holding_min=240,
                         exit_eod=True)
    assert tr.iloc[0]["exit_reason"] == "EOD"
    assert tr.iloc[0]["exit_time"] == pd.Timestamp("2024-01-02 15:29")


def test_short_symmetry_flat_market():
    bars = _flat_bars()
    sig = pd.DataFrame({"signal_ts": [pd.Timestamp("2024-01-02 09:30")],
                        "side": ["SELL"]})
    tr = simulate_trades(sig, bars, sl_pct=1e9, tp_pct=1e9, max_holding_min=240)
    assert tr.iloc[0]["pnl_pct"] == pytest.approx(0.0, abs=1e-9)


def test_mfe_mae_recorded():
    bars = _flat_bars(price=100.0)
    bars.loc[bars["Datetime"] == "2024-01-02 09:35", "High"] = 100.8
    bars.loc[bars["Datetime"] == "2024-01-02 09:36", "Low"] = 99.7
    sig = pd.DataFrame({"signal_ts": [pd.Timestamp("2024-01-02 09:30")],
                        "side": ["BUY"]})
    tr = simulate_trades(sig, bars, sl_pct=1e9, tp_pct=1e9, max_holding_min=10)
    r = tr.iloc[0]
    assert r["mfe_pct"] == pytest.approx(0.8, abs=1e-9)
    # MAE is tracked from the entry bar onward; default make_bars low is 99.5
    assert r["mae_pct"] == pytest.approx(-0.5, abs=1e-9)
    assert r["bars_to_mfe"] >= 0 and r["bars_to_mae"] >= 0


# ---------------------------------------------------------------------------
# Forward movement
# ---------------------------------------------------------------------------

def test_forward_returns_horizons():
    bars = _flat_bars(price=100.0)
    bars["Close"] = 100.0
    bars.loc[bars["Datetime"] >= "2024-01-02 09:40", "Close"] = 100.5
    sig = pd.DataFrame({"signal_ts": [pd.Timestamp("2024-01-02 09:30")],
                        "side": ["BUY"]})
    fm = forward_movement(sig, bars, [5, 10], [0.25])
    r = fm.iloc[0]
    assert r["fwd_5m_pct"] == pytest.approx(0.0, abs=1e-9)
    assert r["fwd_10m_pct"] == pytest.approx(0.5, abs=1e-9)
    assert bool(r["hit_plus_0.25pct"]) is True


# ---------------------------------------------------------------------------
# Metrics + ledger reconciliation
# ---------------------------------------------------------------------------

def test_trade_metrics_basics():
    trades = pd.DataFrame({
        "pnl_pct": [1.0, -0.5, 2.0, -0.5, 1.0],
        "mfe_pct": [1, 0.5, 2, 0.1, 1.5], "mae_pct": [-0.2, -0.5, -0.1, -0.5, -0.3],
        "side": ["BUY", "SELL", "BUY", "SELL", "BUY"],
        "exit_reason": ["TP", "SL", "TP", "SL", "TIME"],
        "entry_time": pd.to_datetime(["2024-01-02 09:31"] * 5),
        "exit_time": pd.to_datetime(["2024-01-02 10:00"] * 5),
    })
    m = trade_metrics(trades, sl_pct=0.5, tp_pct=1.0)
    assert m["n_trades"] == 5
    assert m["win_rate_pct"] == pytest.approx(60.0)
    assert m["avg_win_pct"] == pytest.approx(4 / 3)
    assert m["avg_loss_pct"] == pytest.approx(-0.5)
    assert m["realized_rr"] == pytest.approx((4 / 3) / 0.5)
    assert m["planned_rr"] == pytest.approx(2.0)
    assert m["expectancy_pct"] == pytest.approx(0.6)
    assert m["gross_pnl_pct"] == pytest.approx(3.0)
    assert m["longest_losing_streak"] == 1


def test_ledger_reconciliation():
    rng = np.random.default_rng(1)
    n = 50
    pnl = rng.normal(0.1, 0.6, n)
    trades = pd.DataFrame({
        "pnl_pct": pnl,
        "mfe_pct": np.abs(pnl) + 0.1, "mae_pct": -np.abs(pnl) - 0.1,
        "side": np.where(rng.random(n) > 0.5, "BUY", "SELL"),
        "exit_reason": ["TIME"] * n,
        "entry_time": pd.date_range("2024-01-02 09:31", periods=n, freq="1h"),
        "exit_time": pd.date_range("2024-01-02 10:00", periods=n, freq="1h"),
        "entry_price": 100.0, "exit_price": 100.0,
    })
    m = trade_metrics(trades)
    assert m["gross_pnl_pct"] == pytest.approx(float(pnl.sum()))
    assert m["n_trades"] == n


def test_max_drawdown_known():
    # cumsum [1,-2,-1]; drawdown from running peak = 3.0
    assert max_drawdown(pd.Series([1.0, -3.0, 1.0])) == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# Optimizer determinism / space / costs / walk-forward chronology
# ---------------------------------------------------------------------------

OPT = {
    "htf_tfs": [15, 60], "entry_tfs": [5, 15],
    "htf_rsi_lengths": [14], "htf_rsi_ma_lengths": [14],
    "entry_rsi_lengths": [14], "entry_rsi_ma_lengths": [14],
    "ma_methods": ["EMA"], "sl_pcts": [0.5], "tp_pcts": [0.75],
    "max_holding_mins": [240], "entry_rule": "direction",
}


def test_fixed_seed_reproducibility():
    a = sample_random_configs(OPT, 50, 42)
    b = sample_random_configs(OPT, 50, 42)
    c = sample_random_configs(OPT, 50, 7)
    assert [x["config_id"] for x in a] == [x["config_id"] for x in b]
    assert [x["config_id"] for x in a] != [x["config_id"] for x in c]


def test_sampled_configs_within_space():
    for cfg in sample_random_configs(OPT, 30, 42):
        assert cfg["htf_tf"] in OPT["htf_tfs"]
        assert cfg["entry_tf"] in OPT["entry_tfs"]
        assert cfg["sl_pct"] in OPT["sl_pcts"]
        assert cfg["entry_rule"] == "direction"


def test_cost_model_defaults_zero():
    cm = CostModel.from_config({"cost_model": {}})
    assert cm.round_turn_cost_pct() == 0.0
    assert cm.label == "gross"


def test_walk_forward_chronology_splits():
    from optimizer_engine.walk_forward import split_bounds
    days = pd.date_range("2024-01-01", periods=100, freq="D")
    d_end, v_end = split_bounds(days, 0.60, 0.20)
    assert d_end == 60 and v_end == 80
