import pytest

from core.ledger import FillLedger
from core.models import Fill, OrderSide


def test_avg_prices_and_inventory():
    led = FillLedger(starting_inventory=10, starting_avg_price=100.0)
    led.record_fill(Fill(OrderSide.SELL, 5, 110.0))
    led.record_fill(Fill(OrderSide.BUY, 2, 90.0))
    assert led.total_sell_qty == 5
    assert led.total_buy_qty == 2
    assert led.inventory == 10 + 2 - 5
    # avg buy = (10*100 + 2*90) / 12
    assert led.avg_buy_price == pytest.approx((1000 + 180) / 12)
    assert led.avg_sell_price == pytest.approx(110.0)


def test_realized_pnl():
    led = FillLedger(starting_inventory=10, starting_avg_price=100.0)
    led.record_fill(Fill(OrderSide.SELL, 5, 110.0))
    # 5 * (110 - 100)
    assert led.realized_pnl == pytest.approx(50.0)
    led.record_fill(Fill(OrderSide.BUY, 5, 90.0))
    # avg buy now (10*100 + 5*90)/15 = 96.6667; sell 5 @ 115
    led.record_fill(Fill(OrderSide.SELL, 5, 115.0))
    expected = 5 * (110 - 100) + 5 * (115 - (1000 + 450) / 15)
    assert led.realized_pnl == pytest.approx(expected)


def test_unrealized_and_net_pnl_with_charges():
    led = FillLedger(starting_inventory=10, starting_avg_price=100.0)
    led.record_fill(Fill(OrderSide.SELL, 5, 110.0))
    assert led.unrealized_pnl(105.0) == pytest.approx((105 - 100) * 5)
    pnl = led.pnl(ltp=105.0, charges=20.0)
    assert pnl["gross"] == pytest.approx(50.0 + 25.0)
    assert pnl["net"] == pytest.approx(55.0)
    pnl_no_charges = led.pnl(ltp=105.0)
    assert pnl_no_charges["net"] is None


def test_ledger_serialization_roundtrip():
    led = FillLedger(starting_inventory=3, starting_avg_price=50.0)
    led.record_fill(Fill(OrderSide.SELL, 2, 60.0, level_id=1))
    led2 = FillLedger.from_dict(led.to_dict())
    assert led2.inventory == led.inventory
    assert led2.realized_pnl == pytest.approx(led.realized_pnl)
    assert led2.avg_sell_price == pytest.approx(60.0)
