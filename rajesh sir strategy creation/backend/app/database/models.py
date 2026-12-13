"""ORM models for the trading platform.

Secrets policy: broker credentials are NEVER stored raw. broker_accounts
holds only the NAME of an environment variable that carries the secret.
"""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_code: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    # Plaintext for Milestone B demo only — real auth hardening is pending.
    pin: Mapped[str] = mapped_column(String(64))
    role: Mapped[str] = mapped_column(String(32), default="client")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class BrokerAccount(Base):
    __tablename__ = "broker_accounts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    label: Mapped[str] = mapped_column(String(128))
    broker_name: Mapped[str] = mapped_column(String(64))
    # Reference NAME of the env var holding the credential, never the secret.
    credentials_env_ref: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    clients: Mapped[list["Client"]] = relationship(back_populates="broker_account")


class Client(Base):
    __tablename__ = "clients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_code: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(128))
    broker_account_id: Mapped[int | None] = mapped_column(
        ForeignKey("broker_accounts.id"), nullable=True
    )
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    broker_account: Mapped[BrokerAccount | None] = relationship(
        back_populates="clients"
    )


class StockInstrument(Base):
    __tablename__ = "stock_instruments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    exchange: Mapped[str] = mapped_column(String(16), default="NSE")
    name: Mapped[str] = mapped_column(String(256))


class StrategyConfig(Base):
    __tablename__ = "strategy_configs"
    __table_args__ = (
        UniqueConstraint("client_id", "symbol", "config_version", name="uq_config_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    config_version: Mapped[int] = mapped_column(Integer, default=1)
    snapshot: Mapped[dict] = mapped_column(JSON)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class SessionState:
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    EMERGENCY = "EMERGENCY"
    BLOCKED = "BLOCKED"  # start refused: insufficient holdings


class StrategySession(Base):
    __tablename__ = "strategy_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    config_id: Mapped[int] = mapped_column(ForeignKey("strategy_configs.id"))
    state: Mapped[str] = mapped_column(String(16), default=SessionState.CREATED)
    # Config snapshot retained at session creation for audit/replay.
    config_snapshot: Mapped[dict] = mapped_column(JSON)
    # Last holdings-gate result: {actual_qty, required_qty, sufficient}.
    holdings_info: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    runtime_state: Mapped["StrategyRuntimeState | None"] = relationship(
        back_populates="session", uselist=False
    )


class StrategyRuntimeState(Base):
    __tablename__ = "strategy_runtime_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("strategy_sessions.id"), unique=True, index=True
    )
    # {"engine": <engine snapshot dict>, "persisted_events": int,
    #  "persisted_risk_events": int}
    snapshot: Mapped[dict] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    session: Mapped[StrategySession] = relationship(back_populates="runtime_state")


class OrderRow(Base):
    __tablename__ = "orders"
    __table_args__ = (
        # Engine order ids are per-session (e.g. TCS-S-1 in each session).
        UniqueConstraint("session_id", "order_ref", name="uq_order_session_ref"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_ref: Mapped[str] = mapped_column(String(64), index=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("strategy_sessions.id"), index=True
    )
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    side: Mapped[str] = mapped_column(String(8))
    order_type: Mapped[str] = mapped_column(String(16), default="LIMIT")
    limit_price: Mapped[float] = mapped_column(Float)
    qty: Mapped[int] = mapped_column(Integer)
    filled_qty: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(24), index=True)
    broker_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    parent_order_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    cycle_ref: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    level: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class OrderFill(Base):
    __tablename__ = "order_fills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    fill_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id"), index=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("strategy_sessions.id"), index=True
    )
    qty: Mapped[int] = mapped_column(Integer)
    price: Mapped[float] = mapped_column(Float)
    # Fills injected via the test/paper endpoint are marked paper.
    is_paper: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class BuybackObligationRow(Base):
    __tablename__ = "buyback_obligations"
    __table_args__ = (
        UniqueConstraint("session_id", "obligation_ref",
                         name="uq_obligation_session_ref"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    obligation_ref: Mapped[str] = mapped_column(String(64), index=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("strategy_sessions.id"), index=True
    )
    sell_order_ref: Mapped[str] = mapped_column(String(64))
    fill_id: Mapped[str] = mapped_column(String(64))
    qty: Mapped[int] = mapped_column(Integer)
    filled_qty: Mapped[int] = mapped_column(Integer, default=0)
    remaining_qty: Mapped[int] = mapped_column(Integer)
    sell_exec_price: Mapped[float] = mapped_column(Float)
    buy_price: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(24), index=True)
    realized_pnl: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class InventoryLedgerEntry(Base):
    __tablename__ = "inventory_ledger"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("strategy_sessions.id"), index=True
    )
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    fill_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    change_qty: Mapped[int] = mapped_column(Integer)
    reason: Mapped[str] = mapped_column(String(32))
    confirmed_after: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class PnlLedgerEntry(Base):
    __tablename__ = "pnl_ledger"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("strategy_sessions.id"), index=True
    )
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    obligation_ref: Mapped[str] = mapped_column(String(64), index=True)
    matched_qty: Mapped[int] = mapped_column(Integer)
    sell_exec_price: Mapped[float] = mapped_column(Float)
    cycle_pnl: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class StrategyEventRow(Base):
    __tablename__ = "strategy_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("strategy_sessions.id"), index=True
    )
    event_type: Mapped[str] = mapped_column(String(48), index=True)
    order_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    obligation_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details: Mapped[dict] = mapped_column(JSON)
    event_timestamp: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class RiskEventRow(Base):
    __tablename__ = "risk_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("strategy_sessions.id"), index=True
    )
    event_type: Mapped[str] = mapped_column(String(48), index=True)
    obligation_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int | None] = mapped_column(
        ForeignKey("clients.id"), nullable=True, index=True
    )
    action: Mapped[str] = mapped_column(String(64), index=True)
    details: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class PaperHolding(Base):
    """Demo/paper holdings per client+symbol, seedable via the API."""

    __tablename__ = "paper_holdings"
    __table_args__ = (
        UniqueConstraint("client_id", "symbol", name="uq_paper_holding"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    qty: Mapped[int] = mapped_column(Integer, default=0)


class ApiToken(Base):
    __tablename__ = "api_tokens"
    __table_args__ = (
        UniqueConstraint("client_id", "token_date", name="uq_token_client_day"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    token_date: Mapped[date] = mapped_column(Date)
    generated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime)
