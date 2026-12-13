"""API tests using FastAPI TestClient against an isolated temp config."""
import importlib
import json
import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.getcwd())
    import api.server as server
    importlib.reload(server)
    # Isolate persistence + audit into tmp dir.
    server.store = server.ConfigStore(str(tmp_path / "config.json"))
    server.store.load()
    server.AUDIT_PATH = str(tmp_path / "audit.log")
    server.ladders.clear()
    server.ledgers.clear()
    server.simulated_orders.clear()
    server.simulated_trades.clear()
    server.trading_flags.update({"running": False, "paused": False,
                                 "emergency_stopped": False})
    return TestClient(server.app)


def _stock(symbol, ref=2486.0, sell_gap=3.0, buyback=1.5, sell_qty=1000,
           buy_qty=1000, max_sell=5000, inv=20000):
    return {
        "enabled": True, "symbol": symbol, "exchange": "NSE",
        "instrument_id": "", "reference_price": ref, "sell_gap": sell_gap,
        "buyback_drop": buyback, "sell_qty": sell_qty, "buyback_qty": buy_qty,
        "max_shares_to_sell": max_sell, "starting_inventory": inv,
    }


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_state_shape(client):
    r = client.get("/api/state")
    assert r.status_code == 200
    d = r.json()
    assert "global_settings" in d and "stocks" in d
    assert d["connection"] == "DISCONNECTED — SARAL API NOT VERIFIED"
    assert d["market_data"] == "NO FEED"
    assert d["live_trading_enabled"] is False
    assert d["trading"] == {"running": False, "paused": False,
                            "emergency_stopped": False}


def test_add_and_get_stock(client):
    r = client.post("/api/stocks", json=_stock("RELIANCE"))
    assert r.status_code == 201
    assert r.json()["config"]["symbol"] == "RELIANCE"
    assert r.json()["ladder"]["levels"] == 5
    stocks = client.get("/api/stocks").json()
    assert len(stocks) == 1
    # Duplicate add rejected
    r = client.post("/api/stocks", json=_stock("RELIANCE"))
    assert r.status_code == 409


def test_update_stock_does_not_affect_others(client):
    client.post("/api/stocks", json=_stock("RELIANCE"))
    client.post("/api/stocks", json=_stock("INFY", ref=1650.0, sell_gap=4.0,
                                           buyback=1.5, sell_qty=1000,
                                           buy_qty=1000, max_sell=5000,
                                           inv=10000))
    upd = _stock("RELIANCE", ref=2500.0)
    r = client.put("/api/stocks/RELIANCE", json=upd)
    assert r.status_code == 200
    stocks = {s["config"]["symbol"]: s["config"]
              for s in client.get("/api/stocks").json()}
    assert stocks["RELIANCE"]["reference_price"] == 2500.0
    assert stocks["INFY"]["reference_price"] == 1650.0
    assert stocks["INFY"]["sell_gap"] == 4.0


def test_delete_stock(client):
    client.post("/api/stocks", json=_stock("RELIANCE"))
    r = client.delete("/api/stocks/RELIANCE")
    assert r.status_code == 200
    assert client.get("/api/stocks").json() == []
    r = client.delete("/api/stocks/RELIANCE")
    assert r.status_code == 404


def test_config_validation_422(client):
    client.post("/api/stocks", json=_stock("RELIANCE"))
    bad_gs = {"global_settings": {"exchange": "NSE", "product_type": "INTRADAY",
                                  "order_type": "LIMIT", "validity": "DAY",
                                  "default_qty": 1000, "tick_size": 0.07}}
    r = client.post("/api/config", json=bad_gs)
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], list)
    assert any("tick_size" in e for e in r.json()["detail"])


def test_config_ok(client):
    ok_gs = {"global_settings": {"exchange": "NSE", "product_type": "INTRADAY",
                                 "order_type": "LIMIT", "validity": "DAY",
                                 "default_qty": 1000, "tick_size": 0.05}}
    r = client.post("/api/config", json=ok_gs)
    assert r.status_code == 200
    assert r.json()["global_settings"]["default_qty"] == 1000


def test_ladder_first_trigger(client):
    client.post("/api/stocks", json=_stock("RELIANCE"))
    r = client.get("/api/stocks/RELIANCE/ladder")
    assert r.status_code == 200
    levels = r.json()["levels"]
    assert len(levels) == 5
    assert levels[0]["trigger_price"] == 2489.0  # 2486 + 3.00
    assert levels[0]["state"] == "WAITING_TO_SELL"


def test_orders_blocked_403(client):
    r = client.post("/api/orders", json={"symbol": "RELIANCE", "side": "BUY"})
    assert r.status_code == 403
    assert r.json()["detail"] == "LIVE ORDERING DISABLED — SARAL API NOT VERIFIED"


def test_trading_controls_and_audit(client, tmp_path):
    r = client.post("/api/trading/emergency-stop")
    assert r.status_code == 200
    assert r.json()["trading"]["emergency_stopped"] is True
    audit_file = tmp_path / "audit.log"
    assert audit_file.exists()
    lines = audit_file.read_text().strip().splitlines()
    rec = json.loads(lines[-1])
    assert rec["action"] == "EMERGENCY_STOP"
    assert "ts" in rec
    r = client.get("/api/audit")
    assert any(e.get("action") == "EMERGENCY_STOP"
               for e in r.json()["entries"])


def test_simulate(client):
    client.post("/api/stocks", json=_stock("RELIANCE"))
    r = client.post("/api/simulate", json={
        "symbol": "RELIANCE",
        "prices": [2486.0, 2489.0, 2489.5, 2488.0, 2489.0, 2492.0, 2493.0,
                   2488.0, 2487.0],
    })
    assert r.status_code == 200
    d = r.json()
    assert d["simulated"] is True
    assert d["ladder"][0]["trigger_price"] == 2489.0
    assert d["prices_seen"] == 9
    assert "ledger" in d and "inventory" in d["ledger"]


def test_no_feed_no_fabricated_prices(client):
    client.post("/api/stocks", json=_stock("RELIANCE"))
    s = client.get("/api/stocks").json()[0]
    assert s["ltp"] is None and s["bid"] is None and s["ask"] is None
