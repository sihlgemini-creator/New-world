"""Tests for the pre-trade holdings gate (Milestone: holdings validation)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

CONFIG_BODY = {
    "symbol": "TCS",
    "reference_price": 1400.0,
    "sell_gap": 5.0,
    "buyback_gap": 3.0,
    "qty_per_level": 300,
    "starting_inventory": 300,  # required = max(300, 300) = 300
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setenv("PAPER_FEED_ENABLED", "0")
    monkeypatch.delenv("TRADEX_BASE_URL", raising=False)
    with TestClient(app) as test_client:
        yield test_client


def onboard(client, code):
    client.post("/api/clients",
                json={"client_code": code, "name": f"Client {code}", "pin": "1234"})
    token = client.post("/api/auth/login",
                        json={"client_code": code, "pin": "1234"}
                        ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def set_holdings(client, headers, client_id, symbol, qty):
    r = client.post("/api/paper-holdings",
                    json={"client_id": client_id, "symbol": symbol, "qty": qty},
                    headers=headers)
    assert r.status_code == 201, r.text


def my_client_id(client, headers):
    return client.get("/api/auth/me", headers=headers).json()["id"]


def make_session(client, headers, **overrides):
    body = dict(CONFIG_BODY)
    body.update(overrides)
    cfg = client.post("/api/strategies/config", json=body, headers=headers).json()
    r = client.post("/api/strategies/sessions",
                    json={"config_id": cfg["id"]}, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()["id"]


# 0 holdings -> start refused with 409 BLOCKED, no orders, audit+risk events
def test_zero_holdings_blocks_start(client):
    headers = onboard(client, "H100")
    cid = my_client_id(client, headers)
    set_holdings(client, headers, cid, "TCS", 0)
    sid = make_session(client, headers)

    r = client.post(f"/api/strategies/{sid}/start", headers=headers)
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert "INSUFFICIENT HOLDINGS" in detail
    assert "client has 0, needs 300" in detail

    # session is BLOCKED, holdings info surfaced, no orders created
    sessions = client.get("/api/sessions", headers=headers).json()
    assert sessions[0]["state"] == "BLOCKED"
    state = client.get(f"/api/sessions/{sid}/state", headers=headers).json()
    assert state["holdings"] == {
        "actual_qty": 0, "required_qty": 300, "sufficient": False,
    }
    assert state["ladder_levels"] == []
    assert client.get(f"/api/orders?session_id={sid}",
                      headers=headers).json() == []

    # risk + audit events recorded
    from backend.app.database.base import get_session_factory
    from backend.app.database.models import AuditLog, RiskEventRow

    db = get_session_factory()()
    try:
        risk = db.query(RiskEventRow).filter(
            RiskEventRow.session_id == sid,
            RiskEventRow.event_type == "HOLDINGS_BLOCKED").all()
        assert len(risk) == 1
        assert risk[0].details["sufficient"] is False
        audit = db.query(AuditLog).filter(
            AuditLog.action == "SESSION_BLOCKED_HOLDINGS").all()
        assert len(audit) == 1
    finally:
        db.close()


# sufficient holdings -> session starts, initial sell created
def test_sufficient_holdings_starts(client):
    headers = onboard(client, "H200")
    cid = my_client_id(client, headers)
    set_holdings(client, headers, cid, "TCS", 5000)
    sid = make_session(client, headers)

    r = client.post(f"/api/strategies/{sid}/start", headers=headers)
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "RUNNING"

    state = client.get(f"/api/sessions/{sid}/state", headers=headers).json()
    assert state["holdings"] == {
        "actual_qty": 5000, "required_qty": 300, "sufficient": True,
    }
    assert [(l["price"], l["qty"], l["state"]) for l in state["ladder_levels"]] == [
        (1405.0, 300, "OPEN"),
    ]


# exactly at the limit passes; one short blocks
def test_exactly_at_limit(client):
    headers = onboard(client, "H300")
    cid = my_client_id(client, headers)

    set_holdings(client, headers, cid, "TCS", 300)  # exactly required
    sid = make_session(client, headers)
    r = client.post(f"/api/strategies/{sid}/start", headers=headers)
    assert r.status_code == 200, r.text

    set_holdings(client, headers, cid, "INFY", 299)  # one short
    sid2 = make_session(client, headers, symbol="INFY", reference_price=1600.0)
    r = client.post(f"/api/strategies/{sid2}/start", headers=headers)
    assert r.status_code == 409
    assert "client has 299, needs 300" in r.json()["detail"]


# blocked session can be retried after topping up holdings
def test_retry_after_topup(client):
    headers = onboard(client, "H400")
    cid = my_client_id(client, headers)
    set_holdings(client, headers, cid, "TCS", 100)
    sid = make_session(client, headers)
    assert client.post(f"/api/strategies/{sid}/start",
                       headers=headers).status_code == 409

    set_holdings(client, headers, cid, "TCS", 300)
    r = client.post(f"/api/strategies/{sid}/start", headers=headers)
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "RUNNING"


# no seeded row -> unverified paper holdings, gate passes (demo default)
def test_no_holdings_row_passes_as_unverified(client):
    headers = onboard(client, "H500")
    sid = make_session(client, headers)
    r = client.post(f"/api/strategies/{sid}/start", headers=headers)
    assert r.status_code == 200, r.text
    state = client.get(f"/api/sessions/{sid}/state", headers=headers).json()
    assert state["holdings"] == {
        "actual_qty": None, "required_qty": 300, "sufficient": True,
    }


# live mode without TRADEX_BASE_URL -> clear error, no orders, not started
def test_live_mode_without_tradex_configured(client):
    headers = onboard(client, "H600")
    sid = make_session(client, headers, execution_mode="live")
    r = client.post(f"/api/strategies/{sid}/start", headers=headers)
    assert r.status_code == 400
    assert "TRADEX_BASE_URL" in r.json()["detail"]

    sessions = client.get("/api/sessions", headers=headers).json()
    assert sessions[0]["state"] == "CREATED"  # not started, not blocked
    assert client.get(f"/api/orders?session_id={sid}",
                      headers=headers).json() == []
