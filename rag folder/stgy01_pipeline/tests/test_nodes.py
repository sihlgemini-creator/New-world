"""Unit tests for individual node logic (offline, deterministic rationale)."""

from datetime import timedelta

from stgy01.nodes.hawkeye_filter import hawkeye_filter, _passes
from stgy01.nodes.option_validator import _select_legs, option_validator
from stgy01.nodes.pnl_monitor import pnl_monitor
from stgy01.nodes.position_sizing import position_sizing
from stgy01.nodes.risk_guardian import risk_guardian
from stgy01.nodes.signal_validator import signal_validator
from stgy01.nodes import now_ist, now_ist_iso


def _md(**overrides):
    base = {
        "ts": now_ist_iso(),
        "spot": 24500.0,
        "signal_30m": "BUY",
        "candles_10m": [
            {"close_time": "t-2", "supertrend": "GREEN"},
            {"close_time": "t-1", "supertrend": "GREEN"},
            {"close_time": "current", "supertrend": "GREEN"},
        ],
        "option_chain": [
            {"strike": 24300, "right": "PE", "premium": 82.0, "delta": 0.50},
            {"strike": 24100, "right": "PE", "premium": 45.0, "delta": 0.25},
        ],
        "spread_value": 40.0,
        "hawkeye_intensity": 4.5,
        "normal_intensity": 0.35,
        "intensity_score": 5,
        "trade_class": "STANDARD",
    }
    base.update(overrides)
    return base


class TestSignalValidator:
    def test_confirms_buy_on_green(self):
        out = signal_validator({"market_data": _md()})
        assert out["signal"]["status"] == "CONFIRMED"
        assert out["decision_path"] == ["signal_validator:PASS"]
        assert out["llm_rationale"]

    def test_confirms_sell_on_red(self):
        md = _md(signal_30m="SELL", candles_10m=[{"close_time": "c", "supertrend": "RED"}])
        out = signal_validator({"market_data": md})
        assert out["signal"]["status"] == "CONFIRMED"

    def test_discards_after_3_candles(self):
        md = _md(candles_10m=[{"close_time": "c", "supertrend": "RED"}])  # BUY vs RED = mismatch
        out = signal_validator(
            {"market_data": md, "signal": {"side": "BUY", "status": "PENDING", "candles_checked": 2}}
        )
        assert out["signal"]["status"] == "DISCARDED"
        assert out["decision_path"] == ["signal_validator:FAIL"]

    def test_pending_persists_before_3_candles(self):
        md = _md(candles_10m=[{"close_time": "c", "supertrend": "RED"}])
        out = signal_validator(
            {"market_data": md, "signal": {"side": "BUY", "status": "PENDING", "candles_checked": 0}}
        )
        assert out["signal"]["status"] == "PENDING"
        assert out["signal"]["candles_checked"] == 1

    def test_no_signal_resets(self):
        out = signal_validator({"market_data": _md(signal_30m=None)})
        assert out["signal"]["status"] == "NO_SIGNAL"
        assert out["decision"] == "no 30m signal"


def _chain_pass():
    return [
        {"strike": 24300, "right": "PE", "premium": 82.0, "delta": 0.50},
        {"strike": 24100, "right": "PE", "premium": 45.0, "delta": 0.25},
        {"strike": 24250, "right": "PE", "premium": 80.0, "delta": 0.48},
        {"strike": 24050, "right": "PE", "premium": 40.0, "delta": 0.20},
    ]


class TestOptionValidator:
    def test_band_accept_37_45(self):
        legs = _select_legs(_chain_pass(), "BUY")
        assert legs is not None
        assert legs["spread_value"] == 37.0  # 82 - 45
        assert legs["short_strike"] == 24300
        assert legs["long_strike"] == 24100
        assert legs["gap_points"] == 200

    def test_above_45_moves_one_strike_lower(self):
        chain = _chain_pass()
        chain[1]["premium"] = 35.0  # 82 - 35 = 47 > 45 at 200pt
        legs = _select_legs(chain, "BUY")
        assert legs is not None
        assert legs["short_strike"] == 24250  # one 50-pt step lower
        assert legs["long_strike"] == 24050
        assert legs["spread_value"] == 40.0  # 80 - 40, back inside the band

    def test_below_37_uses_250_point_distance(self):
        chain = _chain_pass()
        chain[1]["premium"] = 50.0  # 82 - 50 = 32 < 37 at 200pt
        legs = _select_legs(chain, "BUY")
        assert legs is not None
        assert legs["gap_points"] == 250
        assert legs["long_strike"] == 24050
        assert legs["spread_value"] == 42.0  # 82 - 40

    def test_first_cycle_records_compression_wait(self):
        state = {
            "market_data": _md(option_chain=_chain_pass(), spread_value=48.0),
            "signal": {"side": "BUY", "status": "CONFIRMED"},
        }
        out = option_validator(state)
        plan = out["option_plan"]
        assert plan["status"] == "WAITING_COMPRESSION"
        assert plan["initial_spread_value"] == 48.0
        assert plan["target_spread_value"] == 38.0
        assert out["decision_path"] == ["option_validator:FAIL"]

    def test_ready_when_spread_reaches_target(self):
        state = {
            "market_data": _md(option_chain=_chain_pass(), spread_value=38.0),
            "signal": {"side": "BUY", "status": "CONFIRMED"},
            "option_plan": {
                "status": "WAITING_COMPRESSION",
                "side": "BUY",
                "short_strike": 24300,
                "long_strike": 24100,
                "spread_value": 37.0,
                "initial_spread_value": 48.0,
                "target_spread_value": 38.0,
                "wait_started_at": now_ist_iso(),
            },
        }
        out = option_validator(state)
        assert out["option_plan"]["status"] == "READY"
        assert out["decision_path"] == ["option_validator:PASS"]

    def test_cancelled_after_61_minutes(self):
        state = {
            "market_data": _md(option_chain=_chain_pass(), spread_value=45.0),
            "signal": {"side": "BUY", "status": "CONFIRMED"},
            "option_plan": {
                "status": "WAITING_COMPRESSION",
                "side": "BUY",
                "initial_spread_value": 48.0,
                "target_spread_value": 38.0,
                "wait_started_at": (now_ist() - timedelta(minutes=61)).isoformat(),
            },
        }
        out = option_validator(state)
        assert out["option_plan"]["status"] == "CANCELLED"
        assert out["decision_path"] == ["option_validator:FAIL"]

    def test_call_spread_for_sell(self):
        chain = [
            {"strike": 24700, "right": "CE", "premium": 82.0, "delta": -0.50},
            {"strike": 24900, "right": "CE", "premium": 45.0, "delta": -0.25},
        ]
        state = {
            "market_data": _md(option_chain=chain, signal_30m="SELL", spread_value=40.0),
            "signal": {"side": "SELL", "status": "CONFIRMED"},
        }
        out = option_validator(state)
        plan = out["option_plan"]
        assert plan["spread_type"] == "CALL_CREDIT_SPREAD"
        assert plan["short_strike"] == 24700
        assert plan["long_strike"] == 24900


class TestHawkeyeFilter:
    def _run(self, **md_overrides):
        return hawkeye_filter({"market_data": _md(**md_overrides)})["hawkeye"]["passed"]

    def test_standard_pass(self):
        assert self._run() is True

    def test_standard_fail_low_hawkeye(self):
        assert self._run(hawkeye_intensity=2.0) is False

    def test_standard_fail_low_normal(self):
        assert self._run(normal_intensity=0.10) is False

    def test_standard_fail_score_above_6(self):
        assert self._run(intensity_score=7) is False

    def test_bull_bear_band_edges(self):
        assert _passes("BULL_BEAR", 3, 7.5, 0.0) is True   # inclusive lower edge
        assert _passes("BULL_BEAR", 0, 10.0, 0.0) is True  # inclusive upper edge
        assert _passes("BULL_BEAR", 4, 9.0, 0.0) is False  # score out of {0..3}
        assert _passes("BULL_BEAR", 2, 7.4, 0.0) is False  # below band
        assert _passes("BULL_BEAR", 2, 10.1, 0.0) is False  # above band

    def test_bull_bear_ignores_normal_intensity(self):
        assert self._run(trade_class="BULL_BEAR", intensity_score=1,
                         hawkeye_intensity=8.0, normal_intensity=0.0) is True


class TestPositionSizing:
    def _history(self, wins, total):
        return [{"win": i < wins, "pnl": 100.0 if i < wins else -100.0} for i in range(total)]

    def test_win_rate_80pct_goes_565(self):
        out = position_sizing({"trade_history": self._history(12, 15)})
        assert out["win_rate"] == 0.8
        assert out["position_size"] == 565
        assert out["trade_candidate"] is True

    def test_win_rate_50pct_goes_265(self):
        out = position_sizing({"trade_history": self._history(5, 10)})
        assert out["position_size"] == 265

    def test_win_rate_20pct_goes_125(self):
        out = position_sizing({"trade_history": self._history(3, 15)})
        assert out["position_size"] == 125

    def test_win_rate_below_35pct_goes_125(self):
        hist = self._history(0, 10) + self._history(5, 14) + [{"win": False, "pnl": -1.0}]
        out = position_sizing({"trade_history": hist})
        assert out["win_rate"] == 5 / 15
        assert out["position_size"] == 125

    def test_empty_history_defaults_265(self):
        out = position_sizing({"trade_history": []})
        assert out["win_rate"] is None
        assert out["position_size"] == 265

    def test_uses_last_15_of_longer_history(self):
        hist = self._history(0, 10) + self._history(12, 15)  # last 15: 12/15 = 80%
        out = position_sizing({"trade_history": hist})
        assert out["win_rate"] == 0.8
        assert out["position_size"] == 565


class TestRiskGuardian:
    def test_daily_loss_breach_halts(self):
        state = {"risk": {"daily_pnl": -25000.0, "consecutive_losses": 0}}
        out = risk_guardian(state)
        assert out["halted"] is True
        assert "daily loss" in out["halt_reason"]
        assert out["decision_path"] == ["risk_guardian:HALT"]

    def test_drawdown_breach_halts(self):
        # -10k daily pnl is inside the daily-loss limit, but equity 390k vs peak 500k
        # is a 22% drawdown -> halt on the drawdown rule.
        state = {"risk": {"daily_pnl": -10000.0, "peak_equity": 500000.0,
                          "consecutive_losses": 0}}
        out = risk_guardian(state)
        assert out["halted"] is True
        assert "drawdown" in out["halt_reason"]

    def test_consecutive_losses_halts(self):
        state = {"risk": {"daily_pnl": -100.0, "consecutive_losses": 3}}
        out = risk_guardian(state)
        assert out["halted"] is True
        assert "consecutive" in out["halt_reason"]

    def test_candidate_blocked_when_position_open(self):
        state = {
            "risk": {"daily_pnl": 0.0, "consecutive_losses": 0, "open_positions": 1},
            "trade_candidate": True,
            "position_size": 565,
            "option_plan": {"short_strike": 24300, "long_strike": 24100},
        }
        out = risk_guardian(state)
        assert out.get("halted") is not True
        assert out["trade_candidate"] is False
        assert out["alerts"] and "blocked" in out["alerts"][0]
        assert out["decision_path"] == ["risk_guardian:BLOCKED"]

    def test_candidate_passes_when_flat(self):
        state = {
            "risk": {"daily_pnl": 0.0, "consecutive_losses": 0, "open_positions": 0},
            "trade_candidate": True,
            "position_size": 265,
            "option_plan": {"short_strike": 24300, "long_strike": 24100},
        }
        out = risk_guardian(state)
        assert out["decision_path"] == ["risk_guardian:PASS"]
        assert "halted" not in out or out["halted"] is False

    def test_equity_tracking(self):
        state = {"risk": {"daily_pnl": 5000.0, "equity": 400000.0,
                          "peak_equity": 400000.0, "consecutive_losses": 0}}
        out = risk_guardian(state)
        assert out["risk"]["equity"] == 405000.0
        assert out["risk"]["peak_equity"] == 405000.0
        assert out["risk"]["drawdown_pct"] == 0.0


class TestPnlMonitor:
    def test_no_position_event_none(self):
        out = pnl_monitor({"position": {}, "risk": {"daily_pnl": 0.0}})
        assert out["pnl"]["event"] == "NONE"

    def test_target_hit_math(self):
        state = {
            "market_data": {"spread_value": 39.8},
            "position": {"entry_spread_value": 40.0, "qty": 565,
                         "spread_type": "PUT_CREDIT_SPREAD"},
            "risk": {"daily_pnl": 0.0, "consecutive_losses": 0, "open_positions": 1},
            "trade_history": [],
        }
        out = pnl_monitor(state)
        assert out["pnl"]["event"] == "TARGET_HIT"
        assert out["pnl"]["pct"] == 0.005  # +0.5% >= +0.30% target
        assert out["pnl"]["rupees"] == 113.0  # 0.2 points x 565
        assert out["position"] == {}
        assert out["risk"]["daily_pnl"] == 113.0
        assert out["risk"]["open_positions"] == 0
        assert out["trade_history"] == [{"win": True, "pnl": 113.0}]
        assert out["alerts"]

    def test_stop_hit_math(self):
        state = {
            "market_data": {"spread_value": 40.2},
            "position": {"entry_spread_value": 40.0, "qty": 565},
            "risk": {"daily_pnl": 0.0, "consecutive_losses": 0, "open_positions": 1},
            "trade_history": [],
        }
        out = pnl_monitor(state)
        assert out["pnl"]["event"] == "STOP_HIT"
        assert out["pnl"]["rupees"] == -113.0
        assert out["risk"]["consecutive_losses"] == 1

    def test_open_position_below_thresholds_holds(self):
        state = {
            "market_data": {"spread_value": 39.95},  # +0.125%: neither target nor stop
            "position": {"entry_spread_value": 40.0, "qty": 565},
            "risk": {"daily_pnl": 0.0, "consecutive_losses": 0, "open_positions": 1},
        }
        out = pnl_monitor(state)
        assert out["pnl"]["event"] == "NONE"
        assert out["decision_path"] == ["pnl_monitor:HOLD"]
        assert "position" not in out  # untouched

    def test_mis_exit_after_1515_when_market_hours_enforced(self):
        from unittest.mock import patch

        from stgy01 import runtime

        runtime.configure(ignore_market_hours=False)  # enforce the 15:15 rule
        # Pin the clock to 15:20 IST so the result never depends on
        # when the test suite happens to run.
        fake_now = now_ist().replace(hour=15, minute=20, second=0, microsecond=0)
        try:
            state = {
                "market_data": {"spread_value": 39.95},  # below both thresholds
                "position": {"entry_spread_value": 40.0, "qty": 265},
                "risk": {"daily_pnl": 0.0, "consecutive_losses": 0, "open_positions": 1},
                "trade_history": [],
            }
            with patch("stgy01.nodes.pnl_monitor.now_ist", return_value=fake_now):
                out = pnl_monitor(state)
        finally:
            runtime.configure(ignore_market_hours=True)
        assert out["pnl"]["event"] == "MIS_EXIT"
        assert out["position"] == {}
        assert out["risk"]["open_positions"] == 0

    def test_no_mis_exit_before_1515_when_market_hours_enforced(self):
        from unittest.mock import patch

        from stgy01 import runtime

        runtime.configure(ignore_market_hours=False)
        fake_now = now_ist().replace(hour=14, minute=0, second=0, microsecond=0)
        try:
            state = {
                "market_data": {"spread_value": 39.95},  # below both thresholds
                "position": {"entry_spread_value": 40.0, "qty": 265},
                "risk": {"daily_pnl": 0.0, "consecutive_losses": 0, "open_positions": 1},
                "trade_history": [],
            }
            with patch("stgy01.nodes.pnl_monitor.now_ist", return_value=fake_now):
                out = pnl_monitor(state)
        finally:
            runtime.configure(ignore_market_hours=True)
        assert out["pnl"]["event"] == "NONE"
        assert "position" not in out  # untouched
