"""API tests for the Milestone B FastAPI backend.

Each test runs against an isolated temp SQLite DB (DATABASE_URL overridden
per test). The app is imported once; engine/session factories resolve the
URL lazily, so the env override takes effect per test.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

CONFIG_BODY = {
    "symbol": "TCS",
    "reference_price": 1400.0,
    "sell_gap": 5.0,
    "buyback_gap": 3.0,
    "qty_per_level": 300,
    "starting_inventory": 10000,
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    # Keep the paper feed's background task off so these tests stay
    # deterministic; test_paper_feed.py drives tick_once() manually.
    monkeypatch.setenv("PAPER_FEED_ENABLED", "0")
    with TestClient(app) as test_client:
        yield test_client


def onboard(client: TestClient, code: str, pin: str = "1234"):
    """Create a client, log in, return (client_id, auth_headers, token)."""
    r = client.post(
        "/api/clients",
        json={"client_code": code, "name": f"Client {code}", "pin": pin},
    )
    assert r.status_code == 201, r.text
    client_id = r.json()["id"]
    r = client.post("/api/auth/login",
                    json={"client_code": code, "pin": pin})
    assert r.status_code == 200, r.text
    token = r.json()["access_token"]
    return client_id, {"Authorization": f"Bearer {token}"}, token


def make_config(client: TestClient, headers, **overrides) -> dict:
    body = dict(CONFIG_BODY)
    body.update(overrides)
    r = client.post("/api/strategies/config", json=body, headers=headers)
    assert r.status_code == 201, r.text
    return r.json()


def make_running_session(client: TestClient, headers, **config_overrides):
    config = make_config(client, headers, **config_overrides)
    r = client.post("/api/strategies/sessions",
                    json={"config_id": config["id"]}, headers=headers)
    assert r.status_code == 201, r.text
    session_id = r.json()["id"]
    r = client.post(f"/api/strategies/{session_id}/start", headers=headers)
    assert r.status_code == 200, r.text
    return session_id


def get_state(client: TestClient, headers, session_id: int) -> dict:
    r = client.get(f"/api/sessions/{session_id}/state", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


# ----------------------------------------------------------------------
# 1. client create + login + /api/auth/me
# ----------------------------------------------------------------------
def test_client_create_login_me(client):
    client_id, headers, _ = onboard(client, "C001")
    r = client.get("/api/auth/me", headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == client_id
    assert body["client_code"] == "C001"

    r = client.get("/api/clients", headers=headers)
    assert [c["client_code"] for c in r.json()] == ["C001"]

    r = client.get(f"/api/clients/{client_id}", headers=headers)
    assert r.status_code == 200
    assert r.json()["name"] == "Client C001"

    # Bad credentials / missing token rejected.
    assert client.post("/api/auth/login",
                       json={"client_code": "C001", "pin": "wrong"}
                       ).status_code == 401
    assert client.get("/api/auth/me").status_code == 401


# ----------------------------------------------------------------------
# 2. token status green/red
# ----------------------------------------------------------------------
def test_token_status_red_then_green_then_red_next_day(client):
    client_id, headers, _ = onboard(client, "C002")

    r = client.get(f"/api/clients/{client_id}/token-status", headers=headers)
    assert r.status_code == 200
    assert r.json() == {
        "client_id": client_id,
        "generated_today": False,
        "token_date": None,
        "expires_at": None,
    }

    r = client.post(f"/api/clients/{client_id}/token", headers=headers)
    assert r.status_code == 201
    assert r.json()["generated_today"] is True
    assert r.json()["token_date"] == date.today().isoformat()

    r = client.get(f"/api/clients/{client_id}/token-status", headers=headers)
    assert r.json()["generated_today"] is True

    # Simulate "next day": backdate the token row directly in the DB.
    from backend.app.database.base import get_session_factory
    from backend.app.database.models import ApiToken

    db = get_session_factory()()
    try:
        row = db.query(ApiToken).filter(ApiToken.client_id == client_id).one()
        row.token_date = date.today() - timedelta(days=1)
        db.commit()
    finally:
        db.close()

    r = client.get(f"/api/clients/{client_id}/token-status", headers=headers)
    body = r.json()
    assert body["generated_today"] is False
    assert body["token_date"] == (date.today() - timedelta(days=1)).isoformat()


# ----------------------------------------------------------------------
# 3. data isolation (403)
# ----------------------------------------------------------------------
def test_client_data_isolation(client):
    a_id, a_headers, _ = onboard(client, "C0A0")
    b_id, b_headers, _ = onboard(client, "C0B0")
    session_id = make_running_session(client, a_headers)

    # B cannot read A's session state, orders, events, pnl, inventory.
    for path in (
        f"/api/sessions/{session_id}/state",
        f"/api/orders?session_id={session_id}",
        f"/api/events?session_id={session_id}",
        f"/api/pnl?session_id={session_id}",
        f"/api/inventory?session_id={session_id}",
        f"/api/clients/{a_id}",
        f"/api/clients/{a_id}/token-status",
    ):
        r = client.get(path, headers=b_headers)
        assert r.status_code == 403, f"{path} -> {r.status_code}"

    # B cannot act on A's session.
    assert client.post(f"/api/strategies/{session_id}/pause",
                       headers=b_headers).status_code == 403
    assert client.post(
        f"/api/sessions/{session_id}/fills",
        json={"order_ref": "TCS-S-1", "qty": 1, "price": 1405.0},
        headers=b_headers,
    ).status_code == 403

    # B's unfiltered order list contains only B's (zero) orders.
    r = client.get("/api/orders", headers=b_headers)
    assert r.status_code == 200
    assert r.json() == []

    # A still sees its own data.
    assert client.get(f"/api/sessions/{session_id}/state",
                      headers=a_headers).status_code == 200


# ----------------------------------------------------------------------
# 4. full strategy flow via API
# ----------------------------------------------------------------------
def test_full_strategy_flow_via_api(client):
    _, headers, _ = onboard(client, "C100")
    session_id = make_running_session(client, headers)

    # Exactly one SELL 300@1405 after start.
    state = get_state(client, headers, session_id)
    assert state["state"] == "RUNNING"
    assert len(state["ladder_levels"]) == 1
    level1 = state["ladder_levels"][0]
    assert (level1["price"], level1["qty"], level1["state"]) == (1405.0, 300, "OPEN")
    assert len(state["active_sell_orders"]) == 1
    assert state["active_buyback_orders"] == []
    assert state["inventory"]["reserved"] == 300
    assert state["inventory"]["available"] == 9700

    # Inject the fill: SELL 300@1405 -> BUY 300@1402 + SELL 300@1410.
    r = client.post(
        f"/api/sessions/{session_id}/fills",
        json={"order_ref": level1["order_ref"], "qty": 300, "price": 1405.0,
              "fill_id": "flow-f1"},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "processed"
    generated = {o["side"]: o for o in body["generated"]}
    assert (generated["BUY"]["price"], generated["BUY"]["qty"]) == (1402.0, 300)
    assert (generated["SELL"]["price"], generated["SELL"]["qty"]) == (1410.0, 300)

    state = get_state(client, headers, session_id)
    assert [l["price"] for l in state["ladder_levels"]] == [1405.0, 1410.0]
    inv = state["inventory"]
    assert inv == {
        "starting": 10000,
        "confirmed": 9700,
        "reserved": 300,
        "available": 9400,
        "sold": 300,
        "bought": 0,
        "outstanding_buyback": 300,
    }

    # Orders endpoint reflects all three orders.
    r = client.get(f"/api/orders?session_id={session_id}", headers=headers)
    assert len(r.json()) == 3

    # Fill the buyback -> cycle P&L = (1405-1402)*300 = 900.
    buy_ref = generated["BUY"]["order_ref"]
    r = client.post(
        f"/api/sessions/{session_id}/fills",
        json={"order_ref": buy_ref, "qty": 300, "price": 1402.0,
              "fill_id": "flow-f2"},
        headers=headers,
    )
    assert r.status_code == 200

    r = client.get(f"/api/pnl?session_id={session_id}", headers=headers)
    assert r.json() == {"realized": 900.0, "daily": 900.0}

    r = client.get(f"/api/pnl/cycles?session_id={session_id}", headers=headers)
    cycles = r.json()
    assert len(cycles) == 1
    assert cycles[0]["cycle_pnl"] == 900.0
    assert cycles[0]["matched_qty"] == 300

    state = get_state(client, headers, session_id)
    assert state["counts"]["completed_cycles"] == 1
    assert state["inventory"]["bought"] == 300
    assert state["inventory"]["outstanding_buyback"] == 0

    # Events persisted.
    r = client.get(f"/api/events?session_id={session_id}", headers=headers)
    types = {e["event_type"] for e in r.json()}
    assert "ORDER_CREATED" in types
    assert "CYCLE_COMPLETED" in types


# ----------------------------------------------------------------------
# 5. partial fill via API
# ----------------------------------------------------------------------
def test_partial_fill_via_api(client):
    _, headers, _ = onboard(client, "C200")
    session_id = make_running_session(client, headers)
    state = get_state(client, headers, session_id)
    sell_ref = state["ladder_levels"][0]["order_ref"]

    r = client.post(
        f"/api/sessions/{session_id}/fills",
        json={"order_ref": sell_ref, "qty": 100, "price": 1405.0},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    generated = r.json()["generated"]
    assert len(generated) == 1
    assert generated[0]["side"] == "BUY"
    assert (generated[0]["price"], generated[0]["qty"]) == (1402.0, 100)

    state = get_state(client, headers, session_id)
    # No next sell level; sell stays partially filled with 200 remaining.
    assert len(state["ladder_levels"]) == 1
    level1 = state["ladder_levels"][0]
    assert level1["state"] == "PARTIALLY_FILLED"
    assert level1["filled_qty"] == 100
    assert state["active_sell_orders"][0]["remaining_qty"] == 200
    assert state["inventory"]["reserved"] == 200
    assert state["inventory"]["confirmed"] == 9900


# ----------------------------------------------------------------------
# 6. duplicate fill_id -> no duplicate orders
# ----------------------------------------------------------------------
def test_duplicate_fill_id_is_idempotent(client):
    _, headers, _ = onboard(client, "C300")
    session_id = make_running_session(client, headers)
    state = get_state(client, headers, session_id)
    sell_ref = state["ladder_levels"][0]["order_ref"]

    payload = {"order_ref": sell_ref, "qty": 300, "price": 1405.0,
               "fill_id": "dup-1"}
    r1 = client.post(f"/api/sessions/{session_id}/fills", json=payload,
                     headers=headers)
    assert r1.json()["status"] == "processed"
    r2 = client.post(f"/api/sessions/{session_id}/fills", json=payload,
                     headers=headers)
    assert r2.status_code == 200
    assert r2.json()["status"] == "duplicate"
    assert r2.json()["generated"] == []

    state = get_state(client, headers, session_id)
    assert len(state["ladder_levels"]) == 2  # no duplicated next level
    assert len(state["buyback_obligations"]) == 1
    assert state["inventory"]["sold"] == 300


# ----------------------------------------------------------------------
# 7. restart recovery against the same DB file
# ----------------------------------------------------------------------
def test_restart_recovery_same_db(client, tmp_path, monkeypatch):
    _, headers, _ = onboard(client, "C400")
    session_id = make_running_session(client, headers)
    state = get_state(client, headers, session_id)
    sell_ref = state["ladder_levels"][0]["order_ref"]
    client.post(
        f"/api/sessions/{session_id}/fills",
        json={"order_ref": sell_ref, "qty": 300, "price": 1405.0,
              "fill_id": "rec-f1"},
        headers=headers,
    )

    # "Restart": brand-new TestClient (new app lifecycle) on the same DB.
    with TestClient(app) as client2:
        r = client2.post("/api/auth/login",
                         json={"client_code": "C400", "pin": "1234"})
        token2 = r.json()["access_token"]
        headers2 = {"Authorization": f"Bearer {token2}"}

        state = get_state(client2, headers2, session_id)
        # State intact; no duplicate initial SELL was generated.
        assert [l["price"] for l in state["ladder_levels"]] == [1405.0, 1410.0]
        assert state["ladder_levels"][0]["state"] == "FILLED"
        assert state["ladder_levels"][1]["state"] == "OPEN"
        assert len(state["active_sell_orders"]) == 1
        assert state["inventory"]["confirmed"] == 9700
        assert len(state["buyback_obligations"]) == 1

        r = client2.get(f"/api/orders?session_id={session_id}",
                        headers=headers2)
        assert len(r.json()) == 3

        # Engine keeps working after recovery.
        sell2_ref = state["ladder_levels"][1]["order_ref"]
        r = client2.post(
            f"/api/sessions/{session_id}/fills",
            json={"order_ref": sell2_ref, "qty": 300, "price": 1410.0,
                  "fill_id": "rec-f2"},
            headers=headers2,
        )
        assert r.status_code == 200, r.text
        generated = {o["side"]: o for o in r.json()["generated"]}
        assert generated["BUY"]["price"] == 1407.0
        assert generated["SELL"]["price"] == 1415.0


# ----------------------------------------------------------------------
# 8. session lifecycle transitions
# ----------------------------------------------------------------------
def test_session_lifecycle_transitions(client):
    _, headers, _ = onboard(client, "C500")
    session_id = make_running_session(client, headers)

    # start again -> conflict
    assert client.post(f"/api/strategies/{session_id}/start",
                       headers=headers).status_code == 409

    r = client.post(f"/api/strategies/{session_id}/pause", headers=headers)
    assert r.json()["state"] == "PAUSED"

    # fills rejected while paused
    r = client.post(
        f"/api/sessions/{session_id}/fills",
        json={"order_ref": "TCS-S-1", "qty": 300, "price": 1405.0},
        headers=headers,
    )
    assert r.status_code == 409

    r = client.post(f"/api/strategies/{session_id}/resume", headers=headers)
    assert r.json()["state"] == "RUNNING"

    r = client.post(f"/api/strategies/{session_id}/stop", headers=headers)
    assert r.json()["state"] == "STOPPED"
    # stopped is terminal for these transitions
    assert client.post(f"/api/strategies/{session_id}/resume",
                       headers=headers).status_code == 409

    # emergency stop from RUNNING
    other = make_running_session(client, headers)
    r = client.post(f"/api/strategies/{other}/emergency-stop", headers=headers)
    assert r.json()["state"] == "EMERGENCY"
    assert client.post(f"/api/strategies/{other}/start",
                       headers=headers).status_code == 409


# ----------------------------------------------------------------------
# 9. config validation errors -> 422
# ----------------------------------------------------------------------
def test_config_validation_errors(client):
    _, headers, _ = onboard(client, "C600")
    for bad in (
        {"sell_gap": -5.0},
        {"sell_gap": 0.0},
        {"buyback_gap": -3.0},
        {"qty_per_level": 0},
        {"reference_price": 0.0},
        {"starting_inventory": -1},
    ):
        body = dict(CONFIG_BODY)
        body.update(bad)
        r = client.post("/api/strategies/config", json=body, headers=headers)
        assert r.status_code == 422, f"{bad} -> {r.status_code}"


# ----------------------------------------------------------------------
# extras: config versioning, stock search, websocket
# ----------------------------------------------------------------------
def test_config_update_creates_new_version(client):
    _, headers, _ = onboard(client, "C700")
    config = make_config(client, headers)
    body = dict(CONFIG_BODY)
    body["sell_gap"] = 10.0
    r = client.put(f"/api/strategies/config/{config['id']}", json=body,
                   headers=headers)
    assert r.status_code == 200
    assert r.json()["config_version"] == 2
    assert r.json()["snapshot"]["sell_gap"] == 10.0

    versions = client.get("/api/strategies/config", headers=headers).json()
    assert len(versions) == 2
    old = next(v for v in versions if v["id"] == config["id"])
    assert old["active"] is False


def test_stock_search(client):
    _, headers, _ = onboard(client, "C800")
    r = client.get("/api/stocks/search?q=tcs", headers=headers)
    assert r.status_code == 200
    assert any(s["symbol"] == "TCS" for s in r.json())
    r = client.get("/api/stocks/search?q=bank", headers=headers)
    symbols = {s["symbol"] for s in r.json()}
    assert {"HDFCBANK", "ICICIBANK", "AXISBANK", "KOTAKBANK"} <= symbols
    assert len(client.get("/api/stocks/search?q=zzzz",
                          headers=headers).json()) == 0


def test_websocket_state_updates(client):
    _, headers, token = onboard(client, "C900")
    session_id = make_running_session(client, headers)

    with client.websocket_connect(
        f"/ws/sessions/{session_id}?token={token}"
    ) as ws:
        initial = ws.receive_json()
        assert initial["session_id"] == session_id
        assert len(initial["ladder_levels"]) == 1

        sell_ref = initial["ladder_levels"][0]["order_ref"]
        client.post(
            f"/api/sessions/{session_id}/fills",
            json={"order_ref": sell_ref, "qty": 300, "price": 1405.0},
            headers=headers,
        )
        update = ws.receive_json()
        assert [l["price"] for l in update["ladder_levels"]] == [1405.0, 1410.0]
