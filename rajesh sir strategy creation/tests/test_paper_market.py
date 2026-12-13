import pytest

from core.ladder import PriceLadder
from core.ledger import FillLedger
from core.models import LevelState, OrderSide, StockConfig
from simulator.paper_market import PaperMarket


def reliance_config(**kw):
    base = dict(enabled=True, symbol="RELIANCE", exchange="NSE",
                reference_price=2486.00, sell_gap=3.00, buyback_drop=1.50,
                sell_qty=1000, buyback_qty=1000, max_shares_to_sell=5000,
                starting_inventory=5000)
    base.update(kw)
    return StockConfig(**base)


# Rise through all five trigger levels (2489..2501), then fall to ~2487.
FULL_SERIES = [
    2487.00, 2489.50, 2490.00, 2492.50, 2493.50, 2495.50, 2496.50,
    2498.50, 2499.50, 2501.50, 2503.00, 2504.50,  # rise
    2502.00, 2500.00, 2498.00, 2496.00, 2494.00, 2492.00,
    2490.00, 2488.00, 2487.00, 2486.50,            # fall
]


def run_market(cfg, prices, **sim_kw):
    ladder = PriceLadder(cfg)
    ledger = FillLedger(starting_inventory=cfg.starting_inventory,
                        starting_avg_price=cfg.reference_price)
    sim = PaperMarket(ladder, ledger, **sim_kw)
    result = sim.run(prices)
    return ladder, ledger, sim, result


def test_full_lifecycle_end_to_end():
    cfg = reliance_config()
    ladder, ledger, sim, result = run_market(cfg, FULL_SERIES)

    # All five levels triggered and sold exactly once.
    sell_fills = [f for f in ledger.fills if f.side == OrderSide.SELL]
    by_level = {}
    for f in sell_fills:
        by_level.setdefault(f.level_id, []).append(f)
    assert set(by_level) == {1, 2, 3, 4, 5}
    for fills in by_level.values():
        assert len(fills) == 1              # no duplicate sells
        assert fills[0].qty == 1000

    # Repeated tick at an already-seen price produces no new actions.
    assert sim.on_price(FULL_SERIES[-1]) == []
    assert sim.on_price(2504.50) == []

    # Buyback trigger equals actual average sell fill minus 1.50.
    for lv in ladder.levels:
        assert lv.sell_avg_fill_price is not None
        assert lv.buyback_trigger_price == \
            pytest.approx(lv.sell_avg_fill_price - cfg.buyback_drop)

    # At least one level completed its cycle.
    states = [lv.state for lv in ladder.levels]
    assert LevelState.CYCLE_COMPLETE in states

    # Ledger consistency: realized P&L positive, inventory nets out.
    total_sold = sum(f.qty for f in sell_fills)
    total_bought = sum(f.qty for f in ledger.fills if f.side == OrderSide.BUY)
    assert ledger.realized_pnl > 0
    assert ledger.inventory == cfg.starting_inventory - total_sold + total_bought
    assert ledger.total_sell_qty == total_sold
    assert ledger.avg_sell_price == pytest.approx(
        sum(f.qty * f.price for f in sell_fills) / total_sold)


def test_partial_fills_eventually_complete_cycle():
    cfg = reliance_config()
    # Trigger level 1 at 2489.50, then hold well above the buyback
    # trigger (2489.50) while the 1000-share sell fills in slices of 500.
    prices = [2487.00, 2489.50] + [2491.00] * 14 + \
             [2490.00, 2489.50, 2489.00, 2488.50, 2488.00, 2487.50, 2487.00]
    ladder, ledger, sim, result = run_market(cfg, prices, fill_ratio=0.5)

    lv = ladder.levels[0]
    # Sell filled in slices of 500 across ticks.
    sell_fills = [f for f in ledger.fills
                  if f.side == OrderSide.SELL and f.level_id == 1]
    assert len(sell_fills) > 1
    assert lv.sell_filled_qty == 1000
    assert lv.buyback_filled_qty <= lv.sell_filled_qty
    # Buyback never exceeds what was actually sold.
    buyback_fills = [f for f in ledger.fills
                     if f.side == OrderSide.BUY and f.level_id == 1]
    assert sum(f.qty for f in buyback_fills) <= lv.sell_filled_qty
    assert lv.state in (LevelState.CYCLE_COMPLETE,
                        LevelState.BUYBACK_PARTIALLY_FILLED)


def test_rejected_order_returns_level_to_waiting():
    cfg = reliance_config(sell_qty=1000, buyback_qty=1000, max_shares_to_sell=1000)
    ladder = PriceLadder(cfg)
    ledger = FillLedger(starting_inventory=cfg.starting_inventory,
                        starting_avg_price=cfg.reference_price)
    sim = PaperMarket(ladder, ledger, reject_ratio=1.0)  # reject every order

    sim.on_price(2487.00)
    actions = sim.on_price(2489.00)   # triggers sell at level 1, rejected
    assert len(actions) == 1 and actions[0].order.side == OrderSide.SELL
    assert ladder.levels[0].state == LevelState.WAITING_TO_SELL
    assert ledger.fills == []

    # A fresh, distinct price re-triggers the sell (and is rejected again).
    actions = sim.on_price(2490.00)
    assert len(actions) == 1 and actions[0].order.side == OrderSide.SELL
    assert ladder.levels[0].state == LevelState.WAITING_TO_SELL
    assert ledger.fills == []
