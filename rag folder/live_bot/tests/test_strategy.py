"""Tests for the StrategyEngine state machine."""

from datetime import datetime, timedelta

import pytest

from livebot.ist import IST, MARKET_OPEN_HM, at_hm
from livebot.providers.paper import PaperProvider
from livebot.strategy import StrategyEngine

SPOT = 24500.0
T0 = at_hm(datetime(2024, 1, 1, tzinfo=IST), MARKET_OPEN_HM) + timedelta(minutes=30)


@pytest.fixture()
def chain():
    return PaperProvider(fast=True).option_chain(SPOT, None)


def _events():
    log = []
    return log, log.append


# --------------------------------------------------------------------- signal

def test_pending_then_confirmed_on_matching_supertrend():
    log, append = _events()
    eng = StrategyEngine(on_event=append)
    assert eng.on_2m_close(None, T0) is None
    assert eng.on_2m_close("UP", T0) is None
    assert eng.signal["status"] == "PENDING"
    assert eng.on_2m_close("UP", T0 + timedelta(minutes=2)) == "CONFIRMED"
    assert eng.confirmed_side() == "BULL"
    assert any(e["type"] == "SIGNAL_CONFIRMED" for e in log)


def test_pending_st_then_confirm_on_first_match():
    eng = StrategyEngine()
    eng.on_2m_close("UP", T0)                 # PENDING
    eng.on_2m_close("DOWN", T0 + timedelta(minutes=2))  # opposite -> PENDING_ST
    assert eng.signal["status"] == "PENDING_ST"
    assert eng.signal["st_watch"] == 1
    assert eng.on_2m_close("UP", T0 + timedelta(minutes=12)) == "CONFIRMED"


def test_pending_st_discards_after_c1_c4_opposite():
    eng = StrategyEngine()
    eng.on_2m_close("UP", T0)
    for i in range(1, 5):  # C1..C4 all opposite
        eng.on_2m_close("DOWN", T0 + timedelta(minutes=2 * i))
    assert eng.signal["side"] is None
    assert eng.signal["status"] == "NONE"


# ------------------------------------------------------------------ trigger

def test_arm_trigger_at_confirmation_boundary(chain):
    eng = StrategyEngine()
    eng.on_2m_close("UP", T0)
    eng.on_2m_close("UP", T0)
    trig = eng.arm_trigger(chain, SPOT, T0, 0.35, 0.15)
    assert trig["target_spread"] == pytest.approx(trig["initial_spread"] - 3.00)
    assert trig["expires_at"] == T0 + timedelta(seconds=3600)


def test_trigger_fires_at_target_and_hawkes_gate(chain):
    eng = StrategyEngine()
    eng.on_2m_close("UP", T0)
    eng.on_2m_close("UP", T0)
    trig = eng.arm_trigger(chain, SPOT, T0, 0.35, 0.15)

    assert eng.poll_trigger(trig["initial_spread"], T0, False) is None
    assert eng.poll_trigger(trig["target_spread"], T0, False) == "FIRED"

    eng2 = StrategyEngine()
    eng2.on_2m_close("UP", T0)
    eng2.on_2m_close("UP", T0)
    trig2 = eng2.arm_trigger(chain, SPOT, T0, 0.35, 0.15)
    assert eng2.poll_trigger(trig2["target_spread"], T0, True) == "REJECTED_HAWKES"
    assert eng2.trigger is None and eng2.signal["side"] is None  # REJECT & RESET


def test_trigger_expires_after_3600s(chain):
    eng = StrategyEngine()
    eng.on_2m_close("UP", T0)
    eng.on_2m_close("UP", T0)
    trig = eng.arm_trigger(chain, SPOT, T0, 0.35, 0.15)
    assert eng.poll_trigger(trig["initial_spread"], T0 + timedelta(seconds=3601), False) == "EXPIRED"
    assert eng.trigger is None


# ----------------------------------------------------------------- position

def _open_passive(eng, now):
    eng.open_position(
        {"side": "BULL", "spread_type": "PUT_CREDIT_SPREAD",
         "short_strike": 24300, "long_strike": 24100},
        qty=150, entry_spread=40.0, now=now,
    )


def test_passive_tp_exit():
    eng = StrategyEngine()
    _open_passive(eng, T0)
    assert eng.position["kind"] == "PASSIVE"
    ev = eng.manage_position(40.0 * 0.9960, T0)  # TP exactly
    assert ev["reason"] == "TP"
    pnl = (40.0 - 40.0 * 0.9960) * 150
    assert eng.daily_pnl == pytest.approx(round(pnl, 2))
    assert eng.trade_history[-1]["win"] is True
    assert eng.position is None


def test_passive_sl_exit():
    eng = StrategyEngine()
    _open_passive(eng, T0)
    ev = eng.manage_position(40.0 * 1.0025, T0)
    assert ev["reason"] == "SL"
    assert eng.trade_history[-1]["win"] is False


def test_directional_exits_only_on_opposite_signal_or_eod():
    eng = StrategyEngine()
    eng.open_position(
        {"side": "BEAR", "spread_type": "CALL_CREDIT_SPREAD",
         "short_strike": 24700, "long_strike": 24900},
        qty=75, entry_spread=40.0, now=T0,
    )
    assert eng.position["kind"] == "DIRECTIONAL"
    # TP/SL levels must NOT exit a directional trade
    assert eng.manage_position(40.0 * 0.90, T0) is None
    assert eng.manage_position(40.0 * 1.10, T0) is None
    # same-side confirmation must not exit either
    assert eng.close_on_opposite_signal("BEAR", 40.0, T0) is None
    # opposite confirmed signal exits
    ev = eng.close_on_opposite_signal("BULL", 39.0, T0)
    assert ev["reason"] == "OPPOSITE_SIGNAL"
    assert eng.position is None


def test_directional_eod_1515_exit():
    eng = StrategyEngine()
    eng.open_position(
        {"side": "BEAR", "spread_type": "CALL_CREDIT_SPREAD",
         "short_strike": 24700, "long_strike": 24900},
        qty=75, entry_spread=40.0, now=T0,
    )
    eod = T0.replace(hour=15, minute=16)
    ev = eng.manage_position(40.0, eod)
    assert ev["reason"] == "EOD_1515"
