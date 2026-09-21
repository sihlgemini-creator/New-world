"""Tests for Section 5.3 strike selection and Kelly sizing."""

import pytest

from livebot.constants import LOT_SIZE, SPREAD_BAND
from livebot.providers.paper import PaperProvider
from livebot.strikes import (
    NoValidSpread,
    kelly_fraction,
    position_qty,
    section_53_select,
    select_base_hedge,
)

SPOT = 24500.0


@pytest.fixture()
def chain():
    return PaperProvider(fast=True).option_chain(SPOT, None)


def test_base_hedge_deltas(chain):
    base, hedge = select_base_hedge(chain, "BULL", SPOT, 0.35, 0.15)
    assert base["right"] == "PE" and hedge["right"] == "PE"
    assert abs(abs(base["delta"]) - 0.35) <= 0.06
    assert abs(abs(hedge["delta"]) - 0.15) <= 0.06
    assert base["strike"] != hedge["strike"]


def test_section_53_plan_inside_band(chain):
    plan = section_53_select(chain, "BULL", SPOT)
    lo, hi = SPREAD_BAND
    assert lo <= plan["spread_value"] <= hi
    assert plan["short_strike"] - plan["long_strike"] in (200, 250)
    assert plan["spread_type"] == "PUT_CREDIT_SPREAD"


def test_section_53_bear_side_uses_ce(chain):
    plan = section_53_select(chain, "BEAR", SPOT)
    assert plan["spread_type"] == "CALL_CREDIT_SPREAD"
    assert plan["long_strike"] > plan["short_strike"]


def test_section_53_raises_on_tiny_chain():
    tiny = [{"strike": 24400, "right": "PE", "premium": 85.0, "delta": 0.35}]
    with pytest.raises(NoValidSpread):
        section_53_select(tiny, "BULL", SPOT)


def test_kelly_prior_and_cap():
    assert kelly_fraction([]) >= 0.0
    wins = [{"win": True, "pnl": 100.0}] * 9 + [{"win": False, "pnl": -50.0}]
    f = kelly_fraction(wins)
    assert 0.0 < f <= 0.05


def test_position_qty_is_lot_multiple_and_minimum():
    qty = position_qty(400_000, 40.0, [])
    assert qty >= LOT_SIZE and qty % LOT_SIZE == 0
    big = position_qty(400_000, 40.0, [{"win": True, "pnl": 100.0}] * 10)
    assert big >= qty
