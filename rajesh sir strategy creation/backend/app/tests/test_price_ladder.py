"""Tests for the exact price-ladder engine (Section 4).

Reference scenario: TCS, reference 1400, sell_gap 5, buyback_gap 3,
qty_per_level 300 -> ladder 1405 -> 1410 -> 1415 -> ..., buybacks 3 below
each actual fill price.
"""

from __future__ import annotations

import threading

import pytest

from backend.app.strategies.price_ladder import (
    Fill,
    LadderConfig,
    LadderEngine,
    ObligationStatus,
    OrderSide,
    OrderState,
)


def make_config(**overrides) -> LadderConfig:
    params = dict(
        symbol="TCS",
        reference_price=1400.0,
        sell_gap=5.0,
        buyback_gap=3.0,
        qty_per_level=300,
        starting_inventory=100_000,
    )
    params.update(overrides)
    return LadderConfig(**params)


def started_engine(**overrides):
    engine = LadderEngine(make_config(**overrides))
    orders = engine.start()
    return engine, orders


def sell_orders(engine):
    return [o for o in engine.orders.values() if o.side == OrderSide.SELL]


def buy_orders(engine):
    return [o for o in engine.orders.values() if o.side == OrderSide.BUY]


def fill(engine, order, qty, price, fill_id):
    return engine.on_fill(
        Fill(fill_id=fill_id, order_id=order.order_id, qty=qty, price=price)
    )


# T1: start generates exactly ONE sell limit at reference + sell_gap.
def test_t1_start_generates_single_sell_at_1405():
    engine, orders = started_engine()
    assert len(orders) == 1
    order = orders[0]
    assert order.side == OrderSide.SELL
    assert order.price == 1405.0
    assert order.qty == 300
    assert order.state == OrderState.OPEN
    assert len(engine.orders) == 1
    assert buy_orders(engine) == []
    assert engine.inventory.reserved == 300
    assert engine.inventory.available == 100_000 - 300


# T2: full fill of SELL 300@1405 -> BUY 300@1402 + next SELL 300@1410.
def test_t2_full_fill_generates_buyback_and_next_level():
    engine, (sell,) = started_engine()
    generated = fill(engine, sell, 300, 1405.0, "f1")
    assert len(generated) == 2
    buy = next(o for o in generated if o.side == OrderSide.BUY)
    nxt = next(o for o in generated if o.side == OrderSide.SELL)
    assert (buy.price, buy.qty) == (1402.0, 300)
    assert (nxt.price, nxt.qty) == (1410.0, 300)
    assert sell.state == OrderState.FILLED


# T3: fill SELL@1410 -> BUY@1407 + SELL@1415.
def test_t3_second_level_chain():
    engine, (sell1,) = started_engine()
    sell2 = next(o for o in fill(engine, sell1, 300, 1405.0, "f1")
                 if o.side == OrderSide.SELL)
    generated = fill(engine, sell2, 300, 1410.0, "f2")
    buy = next(o for o in generated if o.side == OrderSide.BUY)
    sell3 = next(o for o in generated if o.side == OrderSide.SELL)
    assert (buy.price, buy.qty) == (1407.0, 300)
    assert (sell3.price, sell3.qty) == (1415.0, 300)


# T4: fill SELL@1415 -> BUY@1412 + SELL@1420.
def test_t4_third_level_chain():
    engine, (sell1,) = started_engine()
    sell2 = next(o for o in fill(engine, sell1, 300, 1405.0, "f1")
                 if o.side == OrderSide.SELL)
    sell3 = next(o for o in fill(engine, sell2, 300, 1410.0, "f2")
                 if o.side == OrderSide.SELL)
    generated = fill(engine, sell3, 300, 1415.0, "f3")
    buy = next(o for o in generated if o.side == OrderSide.BUY)
    sell4 = next(o for o in generated if o.side == OrderSide.SELL)
    assert (buy.price, buy.qty) == (1412.0, 300)
    assert (sell4.price, sell4.qty) == (1420.0, 300)


# T5: unfilled BUYs stay active; filling the next sell still works.
def test_t5_unfilled_buyback_stays_active_next_level_proceeds():
    engine, (sell1,) = started_engine()
    gen = fill(engine, sell1, 300, 1405.0, "f1")
    buy_1402 = next(o for o in gen if o.side == OrderSide.BUY)
    sell2 = next(o for o in gen if o.side == OrderSide.SELL)
    gen2 = fill(engine, sell2, 300, 1410.0, "f2")
    buy_1407 = next(o for o in gen2 if o.side == OrderSide.BUY)
    sell3 = next(o for o in gen2 if o.side == OrderSide.SELL)
    # The first buyback was never filled and was never auto-cancelled.
    assert buy_1402.state == OrderState.OPEN
    assert buy_1402 in engine.active_orders()
    assert buy_1407.price == 1407.0
    assert sell3.price == 1415.0
    assert len(engine.active_orders(OrderSide.BUY)) == 2


# T6: partial fill 100 of SELL@1405 -> BUY 100@1402, 200 sell stays open,
# no next sell level.
def test_t6_partial_fill_no_next_level():
    engine, (sell,) = started_engine()
    generated = fill(engine, sell, 100, 1405.0, "f1")
    assert len(generated) == 1
    buy = generated[0]
    assert buy.side == OrderSide.BUY
    assert (buy.price, buy.qty) == (1402.0, 100)
    assert sell.state == OrderState.PARTIALLY_FILLED
    assert sell.remaining_qty == 200
    assert len(sell_orders(engine)) == 1
    # Reservation tracks the remaining open sell qty only.
    assert engine.inventory.reserved == 200
    assert engine.inventory.confirmed == 100_000 - 100


# T7: duplicate fill (same fill_id) has zero additional effect.
def test_t7_duplicate_fill_is_noop():
    engine, (sell,) = started_engine()
    fill(engine, sell, 300, 1405.0, "f1")
    snapshot_counts = (len(engine.orders), len(engine.buybacks.all()))
    confirmed = engine.inventory.confirmed
    generated = fill(engine, sell, 300, 1405.0, "f1")  # duplicate
    assert generated == []
    assert (len(engine.orders), len(engine.buybacks.all())) == snapshot_counts
    assert engine.inventory.confirmed == confirmed
    assert len(engine.processed_fill_ids) == 1
    assert engine.realized_pnl == 0.0


# T8: snapshot + restore -> identical state, start() does not regenerate.
def test_t8_snapshot_restore_no_duplicate_initial_sell():
    engine, (sell1,) = started_engine()
    fill(engine, sell1, 300, 1405.0, "f1")
    snap = engine.snapshot()

    restored = LadderEngine.restore(make_config(), snap)
    assert restored.snapshot() == snap
    assert len(sell_orders(restored)) == 2
    assert len(buy_orders(restored)) == 1
    assert restored.inventory.confirmed == engine.inventory.confirmed

    # Restart recovery: start() on a restored engine generates nothing.
    assert restored.start() == []
    assert len(sell_orders(restored)) == 2
    assert len(engine.events) == len(restored.events)


# T9: inventory 500 / qty 300 -> initial sell allowed, second sell rejected.
def test_t9_inventory_check_rejects_second_sell():
    engine, (sell,) = started_engine(starting_inventory=500)
    assert sell.qty == 300  # 500 - 300 reserved = 200 available
    generated = fill(engine, sell, 300, 1405.0, "f1")
    # Buyback is generated, but the next SELL fails the inventory check.
    assert [o.side for o in generated] == [OrderSide.BUY]
    assert len(sell_orders(engine)) == 1
    assert engine.inventory.available == 200
    rejection = [e for e in engine.risk_events
                 if e.event_type == "INVENTORY_REJECTION"]
    assert len(rejection) == 1
    assert sell.next_level_generated is True  # not retried implicitly


# T10: rejected BUY -> obligation stays outstanding/visible, no fake P&L.
def test_t10_rejected_buy_keeps_obligation_outstanding():
    engine, (sell,) = started_engine()
    buy = next(o for o in fill(engine, sell, 300, 1405.0, "f1")
               if o.side == OrderSide.BUY)
    assert engine.on_reject(buy.order_id, reason="exchange rejected") is True

    assert buy.state == OrderState.REJECTED
    obligations = engine.buybacks.all()
    assert len(obligations) == 1
    ob = obligations[0]
    assert ob.status == ObligationStatus.OUTSTANDING
    assert ob.remaining_qty == 300
    assert ob in engine.buybacks.outstanding  # visible
    assert engine.realized_pnl == 0.0
    completed = [e for e in engine.events if e.event_type == "CYCLE_COMPLETED"]
    assert completed == []


# T11: partial BUY fill -> only confirmed qty to inventory, obligation open.
def test_t11_partial_buy_fill_inventory_and_obligation():
    engine, (sell,) = started_engine(starting_inventory=500)
    buy = next(o for o in fill(engine, sell, 300, 1405.0, "f1")
               if o.side == OrderSide.BUY)
    assert engine.inventory.confirmed == 200

    fill(engine, buy, 100, 1402.0, "f2")
    assert engine.inventory.confirmed == 300  # only the confirmed 100 added
    ob = engine.buybacks.all()[0]
    assert ob.status == ObligationStatus.PARTIALLY_FILLED
    assert ob.remaining_qty == 200
    assert ob in engine.buybacks.outstanding
    assert buy.state == OrderState.PARTIALLY_FILLED


# T12: concurrent duplicate fill delivery -> single economic effect.
def test_t12_concurrent_duplicate_fill_single_effect():
    engine, (sell,) = started_engine()
    barrier = threading.Barrier(2)
    dup = Fill(fill_id="f1", order_id=sell.order_id, qty=300, price=1405.0)

    def deliver():
        barrier.wait()
        engine.on_fill(dup)

    threads = [threading.Thread(target=deliver) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(engine.processed_fill_ids) == 1
    assert len(buy_orders(engine)) == 1
    assert len(sell_orders(engine)) == 2  # initial + exactly one next level
    assert len(engine.buybacks.all()) == 1
    assert engine.inventory.confirmed == 100_000 - 300
    assert engine.inventory.reserved == 300  # only the open sell@1410


# Extra: per-fill-lot pricing 1405/1406/1405 -> buybacks 1402/1403/1402,
# next sell generated exactly once when the order fully fills.
def test_per_fill_lot_pricing():
    engine, (sell,) = started_engine()
    gen1 = fill(engine, sell, 100, 1405.0, "f1")
    gen2 = fill(engine, sell, 100, 1406.0, "f2")
    assert len(gen1) == 1 and gen1[0].price == 1402.0
    assert len(gen2) == 1 and gen2[0].price == 1403.0
    assert len(sell_orders(engine)) == 1  # no next level yet

    gen3 = fill(engine, sell, 100, 1405.0, "f3")
    prices = sorted(o.price for o in gen3)
    assert prices == [1402.0, 1410.0]  # last buyback + next sell, once
    assert len(sell_orders(engine)) == 2
    assert [ob.buy_price for ob in engine.buybacks.all()] == [
        1402.0, 1403.0, 1402.0,
    ]


# Extra: cycle P&L = (1405 - 1402) * 300 = 900, booked on completion.
def test_cycle_pnl_900():
    engine, (sell,) = started_engine()
    buy = next(o for o in fill(engine, sell, 300, 1405.0, "f1")
               if o.side == OrderSide.BUY)
    assert engine.realized_pnl == 0.0  # not complete until buy fills
    fill(engine, buy, 300, 1402.0, "f2")
    assert engine.realized_pnl == pytest.approx(900.0)
    ob = engine.buybacks.all()[0]
    assert ob.status == ObligationStatus.COMPLETED
    assert ob.realized_pnl == pytest.approx(900.0)
    completed = [e for e in engine.events if e.event_type == "CYCLE_COMPLETED"]
    assert len(completed) == 1
    assert completed[0].details["cycle_pnl"] == pytest.approx(900.0)


# Extra: full multi-level chain per the ladder table.
def test_multi_level_ladder_chain():
    engine, (sell,) = started_engine()
    expected = [
        (1405.0, 1402.0, 1410.0),
        (1410.0, 1407.0, 1415.0),
        (1415.0, 1412.0, 1420.0),
        (1420.0, 1417.0, 1425.0),
        (1425.0, 1422.0, 1430.0),
        (1430.0, 1427.0, 1435.0),
    ]
    current = sell
    assert current.price == 1405.0
    for i, (sell_price, buy_price, next_price) in enumerate(expected, 1):
        assert current.price == sell_price
        generated = fill(engine, current, 300, sell_price, f"f{i}")
        buy = next(o for o in generated if o.side == OrderSide.BUY)
        nxt = next(o for o in generated if o.side == OrderSide.SELL)
        assert buy.price == buy_price
        assert nxt.price == next_price
        current = nxt
    assert len(sell_orders(engine)) == 7
    assert len(buy_orders(engine)) == 6


# Extra: risk limits block generation, record events, never discard state.
def test_risk_limit_blocks_new_sell_via_daily_loss():
    engine, (sell1,) = started_engine(max_daily_loss=100.0)
    gen = fill(engine, sell1, 300, 1405.0, "f1")
    buy1 = next(o for o in gen if o.side == OrderSide.BUY)
    sell2 = next(o for o in gen if o.side == OrderSide.SELL)
    # Losing cycle: buy back 300@1410 -> realized (1405-1410)*300 = -1500.
    fill(engine, buy1, 300, 1410.0, "f2")
    assert engine.realized_pnl == pytest.approx(-1500.0)
    # Next sell fill: buyback still generated, but the next SELL level is
    # blocked by the daily-loss limit; a risk event is recorded.
    gen2 = fill(engine, sell2, 300, 1410.0, "f3")
    assert [o.side for o in gen2] == [OrderSide.BUY]
    assert len(sell_orders(engine)) == 2
    breach = [e for e in engine.risk_events
              if e.event_type == "RISK_LIMIT_BREACHED"]
    assert len(breach) == 1
    assert "max_daily_loss" in breach[0].details["violations"][0]
    # State kept: sells are FILLED, obligations tracked.
    assert sell2.state == OrderState.FILLED
    assert len(engine.buybacks.all()) == 2


def test_risk_limit_blocks_buyback_generation_obligation_kept():
    engine, (sell1,) = started_engine(max_active_buyback_orders=1)
    gen = fill(engine, sell1, 300, 1405.0, "f1")
    sell2 = next(o for o in gen if o.side == OrderSide.SELL)
    # First buyback is still open, so the second buyback order is blocked.
    gen2 = fill(engine, sell2, 300, 1410.0, "f2")
    assert [o.side for o in gen2] == [OrderSide.SELL]  # next sell still made
    assert len(buy_orders(engine)) == 1
    # The blocked obligation stays outstanding and visible.
    assert len(engine.buybacks.all()) == 2
    outstanding = engine.buybacks.outstanding
    assert len(outstanding) == 2
    blocked = [ob for ob in outstanding if not ob.buy_order_ids]
    assert len(blocked) == 1
    breach = [e for e in engine.risk_events
              if e.event_type == "RISK_LIMIT_BREACHED"]
    assert len(breach) == 1
    assert "max_active_buyback_orders" in breach[0].details["violations"][0]
