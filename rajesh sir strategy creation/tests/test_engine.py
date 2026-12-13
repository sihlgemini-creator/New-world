"""Tests for core.engine.TradingEngine + core.demo_feed.DemoFeed, and the
/api/state engine wiring. All paper/simulated — no broker calls anywhere."""
import asyncio
import importlib
import time

import pytest
from fastapi.testclient import TestClient

from core.demo_feed import DemoFeed, Tick
from core.engine import TradingEngine
from core.ladder import PriceLadder
from core.ledger import FillLedger
from core.models import StockConfig


def _cfg(symbol="DEMO", ref=100.0, gap=1.0, drop=0.5, qty=10, max_sell=50,
         inv=100):
    return StockConfig(enabled=True, symbol=symbol, reference_price=ref,
                       sell_gap=gap, buyback_drop=drop, sell_qty=qty,
                       buyback_qty=qty, max_shares_to_sell=max_sell,
                       starting_inventory=inv)


def _make_engine(seed=7, tick_interval=0.05, stocks=None, feed=None):
    stocks = stocks if stocks is not None else [_cfg()]
    ladders = {s.symbol: PriceLadder(s) for s in stocks}
    ledgers = {s.symbol: FillLedger(s.starting_inventory, s.reference_price)
               for s in stocks}
    orders, trades = [], []
    eng = TradingEngine(
        get_stocks=lambda: stocks,
        get_ladder=lambda c: ladders[c.symbol],
        get_ledger=lambda c: ledgers[c.symbol],
        orders=orders, trades=trades,
        feed=feed if feed is not None else DemoFeed(seed=seed),
        tick_interval=tick_interval)
    return eng, ladders, ledgers, orders, trades


def test_seeded_feed_drives_cycle_complete():
    eng, ladders, ledgers, orders, trades = _make_engine()
    eng.start()
    for _ in range(120):
        eng.tick_once()
    states = [lv.state.value for lv in ladders["DEMO"].levels]
    assert "CYCLE_COMPLETE" in states, f"no cycle completed: {states}"
    assert orders, "no orders recorded"
    assert trades, "no trades recorded"
    for od in orders:
        assert od["time"] and od["ts"]
        assert od["status"].endswith("(SIMULATED)")
        assert od["simulated"] is True
    for tr in trades:
        assert tr["time"] and tr["ts"]
    assert any(t["side"] == "SELL" for t in trades)
    assert any(t["side"] == "BUY" for t in trades)
    assert ledgers["DEMO"].fills


def test_deterministic_seed_reproduces_prices():
    cfg = _cfg()
    f1, f2 = DemoFeed(seed=42), DemoFeed(seed=42)
    p1 = [f1.tick(cfg).price for _ in range(10)]
    p2 = [f2.tick(cfg).price for _ in range(10)]
    assert p1 == p2
    assert len(set(p1)) > 1  # actually moves


def test_pause_stops_ticks():
    eng, ladders, _, orders, _ = _make_engine()
    eng.start()
    eng.tick_once()
    n_orders = len(orders)
    tick1 = eng.ltp("DEMO")
    eng.pause()
    eng.tick_once()
    eng.tick_once()
    assert eng.status == TradingEngine.PAUSED
    assert len(orders) == n_orders
    tick2 = eng.ltp("DEMO")
    assert tick2.ts == tick1.ts and tick2.price == tick1.price
    eng.resume()
    eng.tick_once()
    assert eng.tick_index > 1 and eng.ltp("DEMO").price != tick1.price


def test_emergency_stop_halts_async_loop_immediately():
    eng, _, _, orders, _ = _make_engine(tick_interval=0.02)

    async def scenario():
        eng.start()
        task = asyncio.create_task(eng.run())
        await asyncio.sleep(0.25)
        assert len(orders) > 0
        eng.emergency_stop()
        await asyncio.wait_for(task, timeout=2.0)  # must exit near-instantly

    asyncio.run(scenario())
    assert eng.status == TradingEngine.EMERGENCY_STOPPED
    n = len(orders)
    eng.tick_once()  # no-op after emergency stop
    assert len(orders) == n


def test_no_duplicates_on_repeated_identical_ticks():
    class FlatFeed:
        def tick(self, cfg):
            return Tick(symbol=cfg.symbol, price=101.0, ts=time.time(),
                        simulated=True)

    eng, ladders, ledgers, orders, trades = _make_engine(feed=FlatFeed())
    eng.start()
    for _ in range(4):
        eng.tick_once()
    assert len(orders) == 1, f"duplicate orders: {orders}"
    assert orders[0]["side"] == "SELL"
    assert orders[0]["status"] == "FILLED (SIMULATED)"
    assert orders[0]["filled_qty"] == orders[0]["qty"]
    assert len(trades) == 1  # one sell fill; 101 > buyback trigger (100.5)
    assert ladders["DEMO"].levels[0].state.value == "WAITING_TO_BUY_BACK"


def test_real_feed_guard_suppresses_demo():
    stocks = [_cfg()]
    ladders = {s.symbol: PriceLadder(s) for s in stocks}
    ledgers = {s.symbol: FillLedger(s.starting_inventory, s.reference_price)
               for s in stocks}
    orders, trades = [], []
    real_active = {"on": True}
    eng = TradingEngine(
        get_stocks=lambda: stocks,
        get_ladder=lambda c: ladders[c.symbol],
        get_ledger=lambda c: ledgers[c.symbol],
        orders=orders, trades=trades, feed=DemoFeed(seed=1),
        tick_interval=0.05,
        real_feed_active=lambda: real_active["on"])
    eng.start()
    eng.tick_once()
    assert orders == [] and eng.ltp("DEMO") is None  # demo suppressed
    assert eng.feed_status() == "REAL FEED CONNECTED - DEMO FEED DISABLED"
    real_active["on"] = False
    eng.tick_once()
    assert eng.ltp("DEMO") is not None
    assert eng.feed_status() == "SIMULATED DEMO FEED"


# ------------------------------------------------------------------ API wiring

@pytest.fixture()
def client(tmp_path):
    import api.server as server
    importlib.reload(server)
    server.store = server.ConfigStore(str(tmp_path / "config.json"))
    server.store.load()
    server.AUDIT_PATH = str(tmp_path / "audit.log")
    server.SNAPSHOT_PATH = str(tmp_path / "engine_snapshot.json")
    server.ladders.clear()
    server.ledgers.clear()
    server.simulated_orders.clear()
    server.simulated_trades.clear()
    server.trading_flags.update({"running": False, "paused": False,
                                 "emergency_stopped": False})
    yield TestClient(server.app)
    if server.engine is not None:
        server.engine.emergency_stop()
    if server._engine_thread is not None:
        server._engine_thread.join(timeout=3)


def _stock(symbol="RELIANCE"):
    return {"enabled": True, "symbol": symbol, "exchange": "NSE",
            "instrument_id": "", "reference_price": 100.0, "sell_gap": 1.0,
            "buyback_drop": 0.5, "sell_qty": 10, "buyback_qty": 10,
            "max_shares_to_sell": 50, "starting_inventory": 100}


def test_state_reflects_engine_status_and_live_ticks(client):
    client.post("/api/stocks", json=_stock())
    d = client.get("/api/state").json()
    assert d["engine_status"] == "STOPPED"
    assert d["stocks"][0]["ltp"] is None

    r = client.post("/api/trading/start",
                    json={"tick_interval": 0.05, "seed": 7})
    assert r.status_code == 200

    d = {}
    deadline = time.time() + 5
    while time.time() < deadline:
        d = client.get("/api/state").json()
        if d["simulated_trades"]:
            break
        time.sleep(0.1)
    assert d["engine_status"] == "RUNNING"
    assert d["feed_status"] == "SIMULATED DEMO FEED"
    snap = d["stocks"][0]
    assert snap["ltp"] is not None and snap["ltp_simulated"] is True
    assert d["simulated_orders"], "no live orders in state"
    assert d["simulated_trades"], "no live trades in state"

    # Pause halts new ticks.
    client.post("/api/trading/pause")
    d = client.get("/api/state").json()
    assert d["engine_status"] == "PAUSED"
    n_orders = len(d["simulated_orders"])
    time.sleep(0.3)
    assert len(client.get("/api/state").json()["simulated_orders"]) == n_orders

    # Emergency stop halts immediately.
    client.post("/api/trading/emergency-stop")
    d = client.get("/api/state").json()
    assert d["engine_status"] == "EMERGENCY_STOPPED"
    assert d["trading"]["emergency_stopped"] is True


def test_orders_still_403_with_engine(client):
    client.post("/api/stocks", json=_stock())
    client.post("/api/trading/start", json={"tick_interval": 0.05, "seed": 1})
    r = client.post("/api/orders", json={"symbol": "RELIANCE", "side": "BUY"})
    assert r.status_code == 403
