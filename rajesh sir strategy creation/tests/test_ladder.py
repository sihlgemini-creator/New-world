import pytest

from core.ladder import PriceLadder
from core.models import LevelState, OrderSide, StockConfig


def reliance_config(**kw):
    base = dict(enabled=True, symbol="RELIANCE", exchange="NSE",
                reference_price=2486.00, sell_gap=3.00, buyback_drop=1.50,
                sell_qty=1, buyback_qty=1, max_shares_to_sell=5,
                starting_inventory=100)
    base.update(kw)
    return StockConfig(**base)


def test_sell_trigger_levels_spec_example():
    lad = PriceLadder(reliance_config())
    assert [lv.trigger_price for lv in lad.levels] == \
        [2489.00, 2492.00, 2495.00, 2498.00, 2501.00]


def test_buyback_trigger_uses_actual_fill_price():
    lad = PriceLadder(reliance_config())
    actions = lad.on_price(2489.00)          # trigger level 1
    assert len(actions) == 1 and actions[0].order.side == OrderSide.SELL
    lad.on_sell_fill(1, 1, 2489.00)          # fill at 2489.00
    lv = lad.levels[0]
    assert lv.buyback_trigger_price == pytest.approx(2487.50)


def test_price_jump_across_levels_no_duplicates():
    lad = PriceLadder(reliance_config())
    actions = lad.on_price(2501.00)  # jumps over levels 1-4 to 5
    assert len(actions) == 5
    assert {a.order.level_id for a in actions} == {1, 2, 3, 4, 5}
    # Same price again: nothing new.
    assert lad.on_price(2501.00) == []
    # Small move still nothing (orders already pending).
    assert lad.on_price(2500.50) == []


def test_duplicate_tick_events_do_not_retrigger():
    lad = PriceLadder(reliance_config())
    a1 = lad.on_price(2489.00)
    a2 = lad.on_price(2489.00)
    assert len(a1) == 1
    assert a2 == []


def test_partial_sell_fill_caps_buyback_qty():
    cfg = reliance_config(sell_qty=4, buyback_qty=4, max_shares_to_sell=4)
    lad = PriceLadder(cfg)
    lad.on_price(2489.00)
    lad.on_sell_fill(1, 1, 2489.00)          # only 1 of 4 filled
    actions = lad.on_price(2487.50)
    assert len(actions) == 1
    assert actions[0].order.qty == 1         # capped at filled qty, not 4
    assert lad.levels[0].state == LevelState.WAITING_TO_BUY_BACK or \
        lad.levels[0].state == LevelState.BUYBACK_ORDER_PENDING


def test_full_lifecycle_to_cycle_complete():
    lad = PriceLadder(reliance_config())
    lad.on_price(2489.00)
    lad.on_sell_fill(1, 1, 2489.00)
    assert lad.levels[0].state == LevelState.WAITING_TO_BUY_BACK
    lad.on_price(2487.50)
    lad.on_buyback_fill(1, 1, 2487.50)
    assert lad.levels[0].state == LevelState.CYCLE_COMPLETE


def test_restart_recovery_serialization():
    cfg = reliance_config()
    lad = PriceLadder(cfg)
    lad.on_price(2489.00)
    lad.on_sell_fill(1, 1, 2489.00)
    # Simulate restart: serialize and rebuild.
    snapshot = lad.to_dict()
    lad2 = PriceLadder.from_dict(cfg, snapshot)
    assert lad2.levels[0].state == LevelState.WAITING_TO_BUY_BACK
    assert lad2.levels[0].sell_avg_fill_price == pytest.approx(2489.00)
    assert lad2.levels[0].buyback_trigger_price == pytest.approx(2487.50)
    # Continues without re-triggering the sell.
    assert lad2.on_price(2490.00) == []
    actions = lad2.on_price(2487.50)
    assert len(actions) == 1 and actions[0].order.side == OrderSide.BUY


def test_buyback_not_reemitted_while_pending_and_sell_still_filling():
    # Regression: extra partial sell fills arriving while a buyback order is
    # already pending must NOT re-arm the level and emit a second buyback.
    cfg = reliance_config(sell_qty=4, buyback_qty=4, max_shares_to_sell=4)
    lad = PriceLadder(cfg)
    lad.on_price(2489.00)                    # sell order emitted, pending
    lad.on_sell_fill(1, 1, 2489.00)          # 1 of 4 filled -> PARTIALLY_FILLED
    a1 = lad.on_price(2487.50)               # buyback order emitted
    assert len(a1) == 1 and a1[0].kind == "BUYBACK_ORDER"
    assert lad.levels[0].state == LevelState.BUYBACK_ORDER_PENDING
    lad.on_sell_fill(1, 1, 2489.10)          # another partial sell fill arrives
    assert lad.levels[0].state == LevelState.BUYBACK_ORDER_PENDING
    # New distinct price below trigger while both orders outstanding:
    a2 = lad.on_price(2487.00)
    assert a2 == []                          # no duplicate/overlapping buyback
