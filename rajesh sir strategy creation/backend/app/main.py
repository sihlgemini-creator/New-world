"""FastAPI backend for the trading platform (Milestone B).

Runs on port 8100 — separate from the old prototype's api/server.py.

Auth note: login is a simple client-code + PIN check returning an in-memory
bearer token, and PINs are stored in plaintext. This is a Milestone B
placeholder ONLY — real auth hardening (hashing, expiry, refresh) is pending.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.database.base import get_db, init_db
from backend.app.database.models import (
    ApiToken,
    AuditLog,
    Client,
    OrderRow,
    PaperHolding,
    PnlLedgerEntry,
    SessionState,
    StrategyConfig,
    StrategyEventRow,
    StrategySession,
    User,
)
from backend.app.services import quotes as quotes_store
from backend.app.services.ladder_service import ServiceError, ladder_service
from backend.app.services.paper_feed import feed_enabled, paper_feed

# ----------------------------------------------------------------------
# static NSE symbol list for the search endpoint
# ----------------------------------------------------------------------
STOCKS = [
    {"symbol": "RELIANCE", "name": "Reliance Industries Ltd", "exchange": "NSE"},
    {"symbol": "TCS", "name": "Tata Consultancy Services Ltd", "exchange": "NSE"},
    {"symbol": "INFY", "name": "Infosys Ltd", "exchange": "NSE"},
    {"symbol": "HDFCBANK", "name": "HDFC Bank Ltd", "exchange": "NSE"},
    {"symbol": "ICICIBANK", "name": "ICICI Bank Ltd", "exchange": "NSE"},
    {"symbol": "SBIN", "name": "State Bank of India", "exchange": "NSE"},
    {"symbol": "TATAMOTORS", "name": "Tata Motors Ltd", "exchange": "NSE"},
    {"symbol": "TATASTEEL", "name": "Tata Steel Ltd", "exchange": "NSE"},
    {"symbol": "WIPRO", "name": "Wipro Ltd", "exchange": "NSE"},
    {"symbol": "HCLTECH", "name": "HCL Technologies Ltd", "exchange": "NSE"},
    {"symbol": "LT", "name": "Larsen & Toubro Ltd", "exchange": "NSE"},
    {"symbol": "ITC", "name": "ITC Ltd", "exchange": "NSE"},
    {"symbol": "AXISBANK", "name": "Axis Bank Ltd", "exchange": "NSE"},
    {"symbol": "KOTAKBANK", "name": "Kotak Mahindra Bank Ltd", "exchange": "NSE"},
    {"symbol": "BAJFINANCE", "name": "Bajaj Finance Ltd", "exchange": "NSE"},
    {"symbol": "MARUTI", "name": "Maruti Suzuki India Ltd", "exchange": "NSE"},
    {"symbol": "SUNPHARMA", "name": "Sun Pharmaceutical Industries Ltd", "exchange": "NSE"},
    {"symbol": "ADANIENT", "name": "Adani Enterprises Ltd", "exchange": "NSE"},
    {"symbol": "BHARTIARTL", "name": "Bharti Airtel Ltd", "exchange": "NSE"},
    {"symbol": "HINDUNILVR", "name": "Hindustan Unilever Ltd", "exchange": "NSE"},
]

# ----------------------------------------------------------------------
# app + in-memory auth tokens (Milestone B placeholder — see module docstring)
# ----------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if feed_enabled():
        paper_feed.on_update = _feed_update
        await paper_feed.start()
    yield
    await paper_feed.stop()


app = FastAPI(title="Trading Platform Backend", version="0.2.0", lifespan=lifespan)

# dashboard.html is served as a static page (e.g. http.server 8080) and
# calls this API cross-origin.
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_TOKENS: Dict[str, int] = {}  # bearer token -> client_id


async def _feed_update(session_id: int) -> None:
    """paper_feed callback: push fresh state to WebSocket subscribers."""
    db = next(get_db())
    try:
        session = db.get(StrategySession, session_id)
        if session is not None:
            await _publish_state(db, session)
    finally:
        db.close()


# ----------------------------------------------------------------------
# schemas
# ----------------------------------------------------------------------
class LoginRequest(BaseModel):
    client_code: str
    pin: str


class ClientCreate(BaseModel):
    client_code: str
    name: str
    pin: str
    broker_account_id: Optional[int] = None


class StrategyConfigCreate(BaseModel):
    symbol: str
    reference_price: float = Field(gt=0)
    sell_gap: float = Field(gt=0)
    buyback_gap: float = Field(gt=0)
    qty_per_level: int = Field(gt=0)
    starting_inventory: int = Field(default=0, ge=0)
    execution_mode: str = Field(default="paper", pattern="^(paper|live)$")
    max_active_sell_orders: Optional[int] = None
    max_active_buyback_orders: Optional[int] = None
    max_outstanding_buyback_qty: Optional[int] = None
    max_daily_loss: Optional[float] = None
    max_sell_reservation: Optional[int] = None


class StrategyConfigUpdate(StrategyConfigCreate):
    active: Optional[bool] = None  # None -> keep default (active)


class SessionCreate(BaseModel):
    config_id: int


class PaperHoldingSet(BaseModel):
    client_id: int
    symbol: str
    qty: int = Field(ge=0)


class FillInject(BaseModel):
    order_ref: str
    qty: int
    price: float
    fill_id: Optional[str] = None


# ----------------------------------------------------------------------
# auth helpers
# ----------------------------------------------------------------------
def _client_dict(client: Client, db: Optional[Session] = None) -> dict:
    body = {
        "id": client.id,
        "client_code": client.client_code,
        "name": client.name,
        "broker_account_id": client.broker_account_id,
        "active": client.active,
    }
    if db is not None:
        today = date.today()
        latest = (
            db.query(ApiToken)
            .filter(ApiToken.client_id == client.id)
            .order_by(ApiToken.token_date.desc())
            .first()
        )
        body["token_status"] = {
            "generated_today": bool(latest and latest.token_date == today),
            "token_date": latest.token_date.isoformat() if latest else None,
            "expires_at": latest.expires_at.isoformat() if latest else None,
        }
        body["blocked"] = (
            db.query(StrategySession)
            .filter(StrategySession.client_id == client.id,
                    StrategySession.state == SessionState.BLOCKED)
            .count()
        ) > 0
        body["paper_holdings"] = [
            {"symbol": h.symbol, "qty": h.qty}
            for h in db.query(PaperHolding)
            .filter(PaperHolding.client_id == client.id)
            .all()
        ]
    return body


def get_current_client_id(authorization: Optional[str] = Header(None)) -> int:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing bearer token")
    token = authorization[len("Bearer "):]
    client_id = _TOKENS.get(token)
    if client_id is None:
        raise HTTPException(401, "invalid or expired token")
    return client_id


def _require_own(client_id: int, current: int) -> None:
    if client_id != current:
        raise HTTPException(403, "access to another client's data is forbidden")


def _get_own_session(db: Session, session_id: int, current: int) -> StrategySession:
    session = db.get(StrategySession, session_id)
    if session is None:
        raise HTTPException(404, "session not found")
    _require_own(session.client_id, current)
    return session


# ----------------------------------------------------------------------
# WebSocket broadcaster (in-memory)
# ----------------------------------------------------------------------
class Broadcaster:
    def __init__(self) -> None:
        self._connections: Dict[int, set[WebSocket]] = {}

    async def connect(self, session_id: int, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.setdefault(session_id, set()).add(ws)

    def disconnect(self, session_id: int, ws: WebSocket) -> None:
        conns = self._connections.get(session_id)
        if conns is not None:
            conns.discard(ws)
            if not conns:
                self._connections.pop(session_id, None)

    async def publish(self, session_id: int, payload: dict) -> None:
        for ws in list(self._connections.get(session_id, set())):
            try:
                await ws.send_json(payload)
            except Exception:
                self.disconnect(session_id, ws)


broadcaster = Broadcaster()


async def _publish_state(db: Session, session: StrategySession) -> None:
    await broadcaster.publish(
        session.id, ladder_service.build_state_payload(db, session)
    )


# ----------------------------------------------------------------------
# auth endpoints
# ----------------------------------------------------------------------
@app.post("/api/auth/login")
def login(body: LoginRequest, db: Session = Depends(get_db)) -> dict:
    user = db.query(User).filter(User.client_code == body.client_code).one_or_none()
    client = (
        db.query(Client).filter(Client.client_code == body.client_code).one_or_none()
    )
    if user is None or client is None or user.pin != body.pin or not client.active:
        raise HTTPException(401, "invalid credentials")
    token = uuid.uuid4().hex
    _TOKENS[token] = client.id
    db.add(AuditLog(client_id=client.id, action="LOGIN", details={}))
    db.commit()
    return {
        "access_token": token,
        "token_type": "bearer",
        "client": _client_dict(client),
    }


@app.get("/api/auth/me")
def me(
    current: int = Depends(get_current_client_id), db: Session = Depends(get_db)
) -> dict:
    client = db.get(Client, current)
    return _client_dict(client)


# ----------------------------------------------------------------------
# clients + daily token status
# ----------------------------------------------------------------------
@app.get("/api/clients")
def list_clients(
    current: int = Depends(get_current_client_id), db: Session = Depends(get_db)
) -> List[dict]:
    # Any logged-in client may see the client list + daily token status
    # (ops dashboard view). Detail/session/order data stays isolated (403).
    rows = db.query(Client).order_by(Client.id).all()
    return [_client_dict(c, db) for c in rows]


@app.post("/api/clients", status_code=201)
def create_client(body: ClientCreate, db: Session = Depends(get_db)) -> dict:
    if db.query(Client).filter(Client.client_code == body.client_code).one_or_none():
        raise HTTPException(409, "client_code already exists")
    client = Client(
        client_code=body.client_code,
        name=body.name,
        broker_account_id=body.broker_account_id,
        active=True,
    )
    db.add(client)
    db.add(User(client_code=body.client_code, pin=body.pin))
    db.add(AuditLog(client_id=None, action="CLIENT_CREATED",
                    details={"client_code": body.client_code}))
    db.commit()
    db.refresh(client)
    return _client_dict(client)


@app.get("/api/clients/{client_id}")
def get_client(
    client_id: int,
    current: int = Depends(get_current_client_id),
    db: Session = Depends(get_db),
) -> dict:
    _require_own(client_id, current)
    return _client_dict(db.get(Client, client_id))


@app.get("/api/clients/{client_id}/token-status")
def token_status(
    client_id: int,
    current: int = Depends(get_current_client_id),
    db: Session = Depends(get_db),
) -> dict:
    _require_own(client_id, current)
    today = date.today()
    todays = (
        db.query(ApiToken)
        .filter(ApiToken.client_id == client_id, ApiToken.token_date == today)
        .one_or_none()
    )
    latest = (
        db.query(ApiToken)
        .filter(ApiToken.client_id == client_id)
        .order_by(ApiToken.token_date.desc())
        .first()
    )
    return {
        "client_id": client_id,
        "generated_today": todays is not None,
        "token_date": latest.token_date.isoformat() if latest else None,
        "expires_at": latest.expires_at.isoformat() if latest else None,
    }


@app.post("/api/clients/{client_id}/token", status_code=201)
def record_token(
    client_id: int,
    current: int = Depends(get_current_client_id),
    db: Session = Depends(get_db),
) -> dict:
    # Any authenticated user may record a client's daily token generation
    # (ops simulation of the client generating their Saral API token).
    if db.get(Client, client_id) is None:
        raise HTTPException(404, "client not found")
    today = date.today()
    row = (
        db.query(ApiToken)
        .filter(ApiToken.client_id == client_id, ApiToken.token_date == today)
        .one_or_none()
    )
    now = datetime.utcnow()
    if row is None:
        row = ApiToken(
            client_id=client_id,
            token_date=today,
            generated_at=now,
            expires_at=now + timedelta(hours=24),
        )
        db.add(row)
    else:
        row.generated_at = now
        row.expires_at = now + timedelta(hours=24)
    db.add(AuditLog(client_id=client_id, action="API_TOKEN_GENERATED",
                    details={"token_date": today.isoformat()}))
    db.commit()
    return {
        "client_id": client_id,
        "generated_today": True,
        "token_date": row.token_date.isoformat(),
        "expires_at": row.expires_at.isoformat(),
    }


# ----------------------------------------------------------------------
# paper holdings (demo seeding for the holdings gate)
# ----------------------------------------------------------------------
@app.post("/api/paper-holdings", status_code=201)
def set_paper_holding(
    body: PaperHoldingSet,
    current: int = Depends(get_current_client_id),
    db: Session = Depends(get_db),
) -> dict:
    """Seed/update a client's PAPER holdings (demo of the holdings gate)."""
    if db.get(Client, body.client_id) is None:
        raise HTTPException(404, "client not found")
    symbol = body.symbol.upper()
    row = (
        db.query(PaperHolding)
        .filter(PaperHolding.client_id == body.client_id,
                PaperHolding.symbol == symbol)
        .one_or_none()
    )
    if row is None:
        row = PaperHolding(client_id=body.client_id, symbol=symbol, qty=body.qty)
        db.add(row)
    else:
        row.qty = body.qty
    db.add(AuditLog(client_id=current, action="PAPER_HOLDINGS_SET",
                    details={"client_id": body.client_id, "symbol": symbol,
                             "qty": body.qty}))
    db.commit()
    return {"client_id": body.client_id, "symbol": symbol, "qty": row.qty}


# ----------------------------------------------------------------------
# stocks
# ----------------------------------------------------------------------
@app.get("/api/quotes")
def get_quotes(
    current: int = Depends(get_current_client_id),
) -> Dict[str, dict]:
    """Latest SIMULATED paper-feed quotes per symbol (ltp/bid/ask)."""
    return quotes_store.all_quotes()


@app.get("/api/stocks/search")
def search_stocks(q: str = Query("")) -> List[dict]:
    needle = q.strip().lower()
    if not needle:
        return STOCKS
    return [
        s for s in STOCKS
        if needle in s["symbol"].lower() or needle in s["name"].lower()
    ]


# ----------------------------------------------------------------------
# strategy configs
# ----------------------------------------------------------------------
def _config_dict(config: StrategyConfig) -> dict:
    return {
        "id": config.id,
        "client_id": config.client_id,
        "symbol": config.symbol,
        "config_version": config.config_version,
        "snapshot": config.snapshot,
        "active": config.active,
    }


@app.post("/api/strategies/config", status_code=201)
def create_config(
    body: StrategyConfigCreate,
    current: int = Depends(get_current_client_id),
    db: Session = Depends(get_db),
) -> dict:
    config = StrategyConfig(
        client_id=current,
        symbol=body.symbol,
        config_version=1,
        snapshot=body.model_dump(),
        active=True,
    )
    existing_versions = (
        db.query(StrategyConfig)
        .filter(StrategyConfig.client_id == current,
                StrategyConfig.symbol == body.symbol)
        .all()
    )
    if existing_versions:
        config.config_version = max(c.config_version for c in existing_versions) + 1
    db.add(config)
    db.add(AuditLog(client_id=current, action="CONFIG_CREATED",
                    details={"symbol": body.symbol}))
    db.commit()
    db.refresh(config)
    return _config_dict(config)


@app.get("/api/strategies/config")
def list_configs(
    current: int = Depends(get_current_client_id), db: Session = Depends(get_db)
) -> List[dict]:
    rows = (
        db.query(StrategyConfig).filter(StrategyConfig.client_id == current).all()
    )
    return [_config_dict(c) for c in rows]


@app.put("/api/strategies/config/{config_id}")
def update_config(
    config_id: int,
    body: StrategyConfigUpdate,
    current: int = Depends(get_current_client_id),
    db: Session = Depends(get_db),
) -> dict:
    old = db.get(StrategyConfig, config_id)
    if old is None:
        raise HTTPException(404, "config not found")
    _require_own(old.client_id, current)
    # Versioned: old version is deactivated, a new version row is created.
    old.active = False
    snapshot = body.model_dump(exclude={"active"})
    new = StrategyConfig(
        client_id=current,
        symbol=body.symbol,
        config_version=old.config_version + 1,
        snapshot=snapshot,
        active=True if body.active is None else body.active,
    )
    db.add(new)
    db.add(AuditLog(client_id=current, action="CONFIG_UPDATED",
                    details={"config_id": config_id,
                             "new_version": new.config_version}))
    db.commit()
    db.refresh(new)
    return _config_dict(new)


@app.delete("/api/strategies/config/{config_id}")
def delete_config(
    config_id: int,
    current: int = Depends(get_current_client_id),
    db: Session = Depends(get_db),
) -> dict:
    row = db.get(StrategyConfig, config_id)
    if row is None:
        raise HTTPException(404, "config not found")
    _require_own(row.client_id, current)
    # Remove every version of this symbol for this client. Refuse when a
    # session references any of them (FK integrity / audit trail).
    versions = (
        db.query(StrategyConfig)
        .filter(StrategyConfig.client_id == current,
                StrategyConfig.symbol == row.symbol)
        .all()
    )
    version_ids = [v.id for v in versions]
    referenced = (
        db.query(StrategySession)
        .filter(StrategySession.config_id.in_(version_ids))
        .count()
    )
    if referenced:
        raise HTTPException(
            409, "config has sessions; stop/delete them before removing it"
        )
    for v in versions:
        db.delete(v)
    db.add(AuditLog(client_id=current, action="CONFIG_DELETED",
                    details={"symbol": row.symbol}))
    db.commit()
    return {"deleted": row.symbol, "versions_removed": len(versions)}


# ----------------------------------------------------------------------
# sessions
# ----------------------------------------------------------------------
def _session_dict(session: StrategySession) -> dict:
    return {
        "id": session.id,
        "client_id": session.client_id,
        "config_id": session.config_id,
        "state": session.state,
        "symbol": session.config_snapshot.get("symbol"),
        "config_snapshot": session.config_snapshot,
    }


@app.get("/api/sessions")
def list_sessions(
    current: int = Depends(get_current_client_id), db: Session = Depends(get_db)
) -> List[dict]:
    rows = (
        db.query(StrategySession)
        .filter(StrategySession.client_id == current)
        .order_by(StrategySession.id)
        .all()
    )
    return [_session_dict(s) for s in rows]


@app.post("/api/strategies/sessions", status_code=201)
def create_session(
    body: SessionCreate,
    current: int = Depends(get_current_client_id),
    db: Session = Depends(get_db),
) -> dict:
    try:
        session = ladder_service.create_session(
            db, client_id=current, config_id=body.config_id
        )
    except ServiceError as exc:
        raise HTTPException(exc.status_code, str(exc))
    return _session_dict(session)


async def _lifecycle(session_id: int, current: int, db: Session, action: str) -> dict:
    session = _get_own_session(db, session_id, current)
    try:
        handler = {
            "start": ladder_service.start_session,
            "pause": ladder_service.pause_session,
            "resume": ladder_service.resume_session,
            "stop": ladder_service.stop_session,
            "emergency-stop": ladder_service.emergency_stop_session,
        }[action]
        handler(db, session)
    except ServiceError as exc:
        raise HTTPException(exc.status_code, str(exc))
    db.refresh(session)
    await _publish_state(db, session)
    return _session_dict(session)


@app.post("/api/strategies/{session_id}/start")
async def start_session(session_id: int,
                        current: int = Depends(get_current_client_id),
                        db: Session = Depends(get_db)) -> dict:
    return await _lifecycle(session_id, current, db, "start")


@app.post("/api/strategies/{session_id}/pause")
async def pause_session(session_id: int,
                        current: int = Depends(get_current_client_id),
                        db: Session = Depends(get_db)) -> dict:
    return await _lifecycle(session_id, current, db, "pause")


@app.post("/api/strategies/{session_id}/resume")
async def resume_session(session_id: int,
                         current: int = Depends(get_current_client_id),
                         db: Session = Depends(get_db)) -> dict:
    return await _lifecycle(session_id, current, db, "resume")


@app.post("/api/strategies/{session_id}/stop")
async def stop_session(session_id: int,
                       current: int = Depends(get_current_client_id),
                       db: Session = Depends(get_db)) -> dict:
    return await _lifecycle(session_id, current, db, "stop")


@app.post("/api/strategies/{session_id}/emergency-stop")
async def emergency_stop_session(session_id: int,
                                 current: int = Depends(get_current_client_id),
                                 db: Session = Depends(get_db)) -> dict:
    return await _lifecycle(session_id, current, db, "emergency-stop")


@app.get("/api/sessions/{session_id}/state")
def session_state(session_id: int,
                  current: int = Depends(get_current_client_id),
                  db: Session = Depends(get_db)) -> dict:
    session = _get_own_session(db, session_id, current)
    return ladder_service.build_state_payload(db, session)


@app.post("/api/sessions/{session_id}/fills")
async def inject_fill(session_id: int, body: FillInject,
                      current: int = Depends(get_current_client_id),
                      db: Session = Depends(get_db)) -> dict:
    """TEST/PAPER ONLY: inject a fill into the session engine."""
    session = _get_own_session(db, session_id, current)
    fill_id = body.fill_id or f"paper-{uuid.uuid4().hex[:12]}"
    try:
        result = ladder_service.process_fill(
            db, session,
            fill_id=fill_id, order_ref=body.order_ref,
            qty=body.qty, price=body.price, is_paper=True,
        )
    except ServiceError as exc:
        raise HTTPException(exc.status_code, str(exc))
    db.refresh(session)
    await _publish_state(db, session)
    return result


# ----------------------------------------------------------------------
# orders / inventory / pnl / events
# ----------------------------------------------------------------------
def _order_row_dict(row: OrderRow) -> dict:
    return {
        "id": row.id,
        "order_ref": row.order_ref,
        "client_id": row.client_id,
        "session_id": row.session_id,
        "symbol": row.symbol,
        "side": row.side,
        "order_type": row.order_type,
        "limit_price": row.limit_price,
        "qty": row.qty,
        "filled_qty": row.filled_qty,
        "status": row.status,
        "broker_order_id": row.broker_order_id,
        "parent_order_ref": row.parent_order_ref,
        "cycle_ref": row.cycle_ref,
        "level": row.level,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@app.get("/api/orders")
def list_orders(session_id: Optional[int] = Query(None),
                current: int = Depends(get_current_client_id),
                db: Session = Depends(get_db)) -> List[dict]:
    if session_id is not None:
        _get_own_session(db, session_id, current)  # enforces isolation (403)
    rows = (
        db.query(OrderRow)
        .filter(OrderRow.client_id == current)
        .filter(*( [OrderRow.session_id == session_id] if session_id else [] ))
        .all()
    )
    return [_order_row_dict(r) for r in rows]


@app.get("/api/orders/{order_id}")
def get_order(order_id: int,
              current: int = Depends(get_current_client_id),
              db: Session = Depends(get_db)) -> dict:
    row = db.get(OrderRow, order_id)
    if row is None:
        raise HTTPException(404, "order not found")
    _require_own(row.client_id, current)
    return _order_row_dict(row)


def _session_or_latest(db: Session, session_id: Optional[int],
                       current: int) -> StrategySession:
    if session_id is not None:
        return _get_own_session(db, session_id, current)
    session = (
        db.query(StrategySession)
        .filter(StrategySession.client_id == current)
        .order_by(StrategySession.id.desc())
        .first()
    )
    if session is None:
        raise HTTPException(404, "no session found for client")
    return session


@app.get("/api/inventory")
def get_inventory(session_id: Optional[int] = Query(None),
                  current: int = Depends(get_current_client_id),
                  db: Session = Depends(get_db)) -> dict:
    session = _session_or_latest(db, session_id, current)
    return ladder_service.build_state_payload(db, session)["inventory"]


@app.get("/api/pnl")
def get_pnl(session_id: Optional[int] = Query(None),
            current: int = Depends(get_current_client_id),
            db: Session = Depends(get_db)) -> dict:
    session = _session_or_latest(db, session_id, current)
    return ladder_service.build_state_payload(db, session)["pnl"]


@app.get("/api/pnl/cycles")
def get_pnl_cycles(session_id: Optional[int] = Query(None),
                   current: int = Depends(get_current_client_id),
                   db: Session = Depends(get_db)) -> List[dict]:
    session = _session_or_latest(db, session_id, current)
    rows = (
        db.query(PnlLedgerEntry)
        .filter(PnlLedgerEntry.session_id == session.id)
        .all()
    )
    return [
        {
            "id": r.id,
            "session_id": r.session_id,
            "obligation_ref": r.obligation_ref,
            "matched_qty": r.matched_qty,
            "sell_exec_price": r.sell_exec_price,
            "cycle_pnl": r.cycle_pnl,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/api/events")
def get_events(session_id: Optional[int] = Query(None),
               limit: int = Query(100, le=500),
               current: int = Depends(get_current_client_id),
               db: Session = Depends(get_db)) -> List[dict]:
    session = _session_or_latest(db, session_id, current)
    rows = (
        db.query(StrategyEventRow)
        .filter(StrategyEventRow.session_id == session.id)
        .order_by(StrategyEventRow.id.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": r.id,
            "session_id": r.session_id,
            "event_type": r.event_type,
            "order_ref": r.order_ref,
            "obligation_ref": r.obligation_ref,
            "details": r.details,
            "event_timestamp": r.event_timestamp,
        }
        for r in rows
    ]


# ----------------------------------------------------------------------
# WebSocket
# ----------------------------------------------------------------------
@app.websocket("/ws/sessions/{session_id}")
async def session_ws(websocket: WebSocket, session_id: int,
                     token: str = Query("")) -> None:
    client_id = _TOKENS.get(token)
    if client_id is None:
        await websocket.close(code=4401)
        return
    db = next(get_db())
    try:
        session = db.get(StrategySession, session_id)
        if session is None or session.client_id != client_id:
            await websocket.close(code=4403)
            return
        await broadcaster.connect(session_id, websocket)
        await websocket.send_json(ladder_service.build_state_payload(db, session))
        while True:
            await websocket.receive_text()  # keepalive; client sends nothing meaningful
    except WebSocketDisconnect:
        pass
    finally:
        broadcaster.disconnect(session_id, websocket)
        db.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8100, reload=False)
