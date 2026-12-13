"""FastAPI backend for the SARAL MONEYMAKER trading dashboard.

Safety contract:
- Live trading is DISABLED. The broker adapter (adapters/saral_client.py) is
  UNVERIFIED, so POST /api/orders always returns HTTP 403.
- No fabricated live prices: market data status is always "NO FEED" and
  quote fields are null.
- State lives in memory and is persisted via core.config_store.ConfigStore
  at data/config.json. Trading control actions append timestamped JSON lines
  to data/audit.log.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.config_store import ConfigStore, validate_config
from core.demo_feed import DemoFeed
from core.engine import TradingEngine
from core.ladder import PriceLadder
from core.ledger import FillLedger
from core.market_state import MarketState
from core.models import GlobalSettings, StockConfig
from simulator.paper_market import PaperMarket
from adapters.tradex import (LIVE_TRADING_ENABLED, TradeXClient,
                             TradeXError)
from adapters.market_data_ws import TradeXMarketDataFeed

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CONFIG_PATH = os.path.join(DATA_DIR, "config.json")
AUDIT_PATH = os.path.join(DATA_DIR, "audit.log")
SNAPSHOT_PATH = os.path.join(DATA_DIR, "engine_snapshot.json")
STATIC_DIR = os.path.join(BASE_DIR, "frontend", "out")

CONNECTION_STATUS = "DISCONNECTED — SARAL API NOT VERIFIED"
MARKET_DATA_STATUS = "NO FEED"
ORDERS_DISABLED_DETAIL = "LIVE ORDERING DISABLED — SARAL API NOT VERIFIED"

os.makedirs(DATA_DIR, exist_ok=True)

_lock = threading.Lock()
store = ConfigStore(CONFIG_PATH)
store.load()

# In-memory runtime state (paper-only).
trading_flags = {"running": False, "paused": False, "emergency_stopped": False}
ladders: Dict[str, PriceLadder] = {}
ledgers: Dict[str, FillLedger] = {}
simulated_orders: List[dict] = []
simulated_trades: List[dict] = []

# TradeX monitor-only integration.
tradex_client = TradeXClient()
tradex_feed = TradeXMarketDataFeed()
market_state = MarketState(feed=tradex_feed)
tradex_feed.add_callback(market_state.on_quote)

# Paper trading engine (demo feed). Created lazily on /api/trading/start.
engine: Optional[TradingEngine] = None
_engine_thread: Optional[threading.Thread] = None


def _real_feed_active() -> bool:
    """Guard: real TradeX feed wins — demo feed must never drive decisions."""
    return bool(tradex_feed.ws_url) and market_state.is_healthy()


def _ensure_engine(tick_interval: float = 1.0,
                   seed: Optional[int] = None) -> TradingEngine:
    global engine
    if engine is None:
        engine = TradingEngine(
            get_stocks=lambda: store.stocks,
            get_ladder=_get_ladder,
            get_ledger=_get_ledger,
            orders=simulated_orders,
            trades=simulated_trades,
            feed=DemoFeed(seed=seed),
            tick_interval=tick_interval,
            real_feed_active=_real_feed_active,
            snapshot_path=SNAPSHOT_PATH,
        )
    return engine


def _connection_status() -> str:
    if tradex_client.authenticated:
        return "CONNECTED — TradeX (MONITOR-ONLY)"
    if tradex_client.configured:
        err = f": {tradex_client.last_error}" if tradex_client.last_error else ""
        return f"DISCONNECTED — TRADEX NOT AUTHENTICATED{err}"
    return CONNECTION_STATUS


def _market_data_status() -> str:
    if not tradex_feed.ws_url:
        return MARKET_DATA_STATUS
    return market_state.state()


def _get_ladder(cfg: StockConfig) -> PriceLadder:
    lad = ladders.get(cfg.symbol)
    if lad is None or _ladder_config_mismatch(lad, cfg):
        lad = PriceLadder(cfg)
        ladders[cfg.symbol] = lad
    return lad


def _ladder_config_mismatch(lad: PriceLadder, cfg: StockConfig) -> bool:
    c = lad.config
    return (c.reference_price != cfg.reference_price or c.sell_gap != cfg.sell_gap
            or c.buyback_drop != cfg.buyback_drop or c.sell_qty != cfg.sell_qty
            or c.buyback_qty != cfg.buyback_qty
            or c.max_shares_to_sell != cfg.max_shares_to_sell)


def _get_ledger(cfg: StockConfig) -> FillLedger:
    led = ledgers.get(cfg.symbol)
    if led is None or led.starting_inventory != cfg.starting_inventory:
        led = FillLedger(starting_inventory=cfg.starting_inventory,
                         starting_avg_price=cfg.reference_price)
        ledgers[cfg.symbol] = led
    return led


def _audit(action: str, extra: Optional[dict] = None) -> None:
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "action": action}
    if extra:
        record.update(extra)
    with open(AUDIT_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _ledger_summary(cfg: StockConfig, led: FillLedger) -> dict:
    return {
        "inventory": led.inventory,
        "total_buy_qty": led.total_buy_qty,
        "total_sell_qty": led.total_sell_qty,
        "avg_buy_price": round(led.avg_buy_price, 4) if led.avg_buy_price else 0.0,
        "avg_sell_price": round(led.avg_sell_price, 4) if led.avg_sell_price else 0.0,
        "realized_pnl": round(led.realized_pnl, 2),
        # No live feed: unrealized P&L cannot be computed honestly.
        "unrealized_pnl": None,
        "total_pnl": round(led.realized_pnl, 2),
    }


def _ladder_summary(lad: PriceLadder) -> dict:
    done = sum(1 for lv in lad.levels if lv.state.value == "CYCLE_COMPLETE")
    active = sum(1 for lv in lad.levels
                 if lv.state.value not in ("WAITING_TO_SELL", "CYCLE_COMPLETE"))
    next_trigger = next((lv.trigger_price for lv in lad.levels
                         if lv.state.value == "WAITING_TO_SELL"), None)
    return {
        "levels": len(lad.levels),
        "waiting": len(lad.levels) - done - active,
        "active": active,
        "complete": done,
        "next_sell_trigger": next_trigger,
    }


def _stock_snapshot(cfg: StockConfig) -> dict:
    lad = _get_ladder(cfg)
    led = _get_ledger(cfg)
    ltp = None
    ltp_simulated = False
    if engine is not None:
        tick = engine.ltp(cfg.symbol)
        if tick is not None:
            # SIMULATED demo price — clearly flagged, never a real quote.
            ltp, ltp_simulated = tick.price, True
    return {
        "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "ltp": ltp, "bid": None, "ask": None,   # no real feed — never fabricated
        "ltp_simulated": ltp_simulated,
        "ladder": _ladder_summary(lad),
        "ledger": _ledger_summary(cfg, led),
        "status": "Active" if cfg.enabled else "Inactive",
    }


def _find_stock(symbol: str) -> StockConfig:
    sym = symbol.upper()
    for s in store.stocks:
        if s.symbol.upper() == sym:
            return s
    raise HTTPException(status_code=404, detail=f"stock '{symbol}' not found")


app = FastAPI(title="Saral MoneyMaker API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


class StockIn(BaseModel):
    enabled: bool = False
    symbol: str
    exchange: str = "NSE"
    instrument_id: str = ""
    reference_price: float = 0.0
    sell_gap: float = 0.0
    buyback_drop: float = 0.0
    sell_qty: int = 0
    buyback_qty: int = 0
    max_shares_to_sell: int = 0
    starting_inventory: int = 0


class SimulateIn(BaseModel):
    symbol: str
    prices: List[float]


# ---------------------------------------------------------------- state

@app.get("/api/health")
def health():
    return {"status": "ok", "connection": CONNECTION_STATUS,
            "market_data": MARKET_DATA_STATUS}


@app.get("/api/state")
def state():
    with _lock:
        eng = engine
        return {
            "global_settings": store.global_settings.to_dict(),
            "stocks": [_stock_snapshot(s) for s in store.stocks],
            "connection": _connection_status(),
            "market_data": _market_data_status(),
            "engine_status": eng.status if eng else TradingEngine.STOPPED,
            "feed_status": eng.feed_status() if eng else MARKET_DATA_STATUS,
            "trading": dict(trading_flags),
            "live_trading_enabled": False,
            "simulated_orders": simulated_orders[-200:],
            "simulated_trades": simulated_trades[-200:],
        }


@app.get("/api/config")
def get_config():
    return {"global_settings": store.global_settings.to_dict(),
            "stocks": [{k: getattr(s, k) for k in s.__dataclass_fields__}
                       for s in store.stocks]}


@app.post("/api/config")
def post_config(body: dict):
    gs = GlobalSettings.from_dict(body.get("global_settings", {}))
    errors = validate_config(gs, store.stocks)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    with _lock:
        store.save(global_settings=gs)
    _audit("CONFIG_UPDATED", {"scope": "global"})
    return {"ok": True, "global_settings": store.global_settings.to_dict()}


# ---------------------------------------------------------------- stocks

@app.get("/api/stocks")
def list_stocks():
    with _lock:
        return [_stock_snapshot(s) for s in store.stocks]


@app.post("/api/stocks", status_code=201)
def add_stock(body: StockIn):
    with _lock:
        if any(s.symbol.upper() == body.symbol.upper() for s in store.stocks):
            raise HTTPException(status_code=409,
                                detail=f"stock '{body.symbol}' already exists")
        cfg = StockConfig(**body.model_dump())
        errors = validate_config(store.global_settings, store.stocks + [cfg])
        if errors:
            raise HTTPException(status_code=422, detail=errors)
        store.stocks.append(cfg)
        store.save()
        _get_ladder(cfg)
        _get_ledger(cfg)
        _audit("STOCK_ADDED", {"symbol": cfg.symbol})
        return _stock_snapshot(cfg)


@app.put("/api/stocks/{symbol}")
def update_stock(symbol: str, body: StockIn):
    with _lock:
        cfg = _find_stock(symbol)
        updated = StockConfig(**body.model_dump())
        updated.symbol = cfg.symbol  # symbol is the identity; no rename via PUT
        others = [s for s in store.stocks if s is not cfg]
        errors = validate_config(store.global_settings, others + [updated])
        if errors:
            raise HTTPException(status_code=422, detail=errors)
        idx = store.stocks.index(cfg)
        store.stocks[idx] = updated
        store.save()
        _get_ladder(updated)
        _get_ledger(updated)
        _audit("STOCK_UPDATED", {"symbol": updated.symbol})
        return _stock_snapshot(updated)


@app.delete("/api/stocks/{symbol}")
def delete_stock(symbol: str):
    with _lock:
        cfg = _find_stock(symbol)
        store.stocks = [s for s in store.stocks if s is not cfg]
        store.save()
        ladders.pop(cfg.symbol, None)
        ledgers.pop(cfg.symbol, None)
        _audit("STOCK_DELETED", {"symbol": cfg.symbol})
        return {"ok": True}


# ---------------------------------------------------------------- ladder

@app.get("/api/stocks/{symbol}/ladder")
def get_ladder(symbol: str):
    with _lock:
        cfg = _find_stock(symbol)
        lad = _get_ladder(cfg)
        return {"symbol": cfg.symbol, "simulated": False,
                "levels": [lv.to_dict() for lv in lad.levels]}


# ---------------------------------------------------------------- trading

class TradingStartIn(BaseModel):
    # Paper-mode demo feed options (ignored by any future live mode).
    tick_interval: float = 1.0
    seed: Optional[int] = None


def _set_trading(action: str, **flags):
    with _lock:
        trading_flags.update(flags)
        _audit(action, dict(trading_flags))
        return {"ok": True, "trading": dict(trading_flags)}


@app.post("/api/trading/start")
def trading_start(body: Optional[TradingStartIn] = None):
    """Start paper trading with the SIMULATED demo feed (default)."""
    global _engine_thread
    eng = _ensure_engine(tick_interval=body.tick_interval if body else 1.0,
                         seed=body.seed if body else None)
    eng.start()
    if _engine_thread is None or not _engine_thread.is_alive():
        _engine_thread = threading.Thread(
            target=lambda: asyncio.run(eng.run()),
            daemon=True, name="trading-engine")
        _engine_thread.start()
    return _set_trading("TRADING_START", running=True, paused=False,
                        emergency_stopped=False)


@app.post("/api/trading/pause")
def trading_pause():
    if engine is not None:
        engine.pause()
    return _set_trading("TRADING_PAUSE", paused=True)


@app.post("/api/trading/resume")
def trading_resume():
    if engine is not None:
        engine.resume()
    return _set_trading("TRADING_RESUME", running=True, paused=False)


@app.post("/api/trading/emergency-stop")
def trading_emergency_stop():
    if engine is not None:
        engine.emergency_stop()
    return _set_trading("EMERGENCY_STOP", running=False, paused=False,
                        emergency_stopped=True)


# ---------------------------------------------------------------- simulate

@app.post("/api/simulate")
def simulate(body: SimulateIn):
    with _lock:
        cfg = _find_stock(body.symbol)
        lad = PriceLadder(cfg)
        led = FillLedger(starting_inventory=cfg.starting_inventory,
                         starting_avg_price=cfg.reference_price)
        market = PaperMarket(lad, led)
        result = market.run(list(body.prices))
        ts = time.strftime("%H:%M:%S")
        for f in result.fills:
            simulated_trades.append({
                "time": ts, "symbol": cfg.symbol, "side": f.side.value,
                "qty": f.qty, "price": f.price, "level_id": f.level_id,
                "pnl": round(led.realized_pnl, 2)})
            simulated_orders.append({
                "time": ts, "symbol": cfg.symbol, "side": f.side.value,
                "qty": f.qty, "price": f.price, "status": "FILLED (SIMULATED)",
                "filled_qty": f.qty})
        return {
            "simulated": True,
            "symbol": cfg.symbol,
            "prices_seen": result.final_prices_seen,
            "ladder": [lv.to_dict() for lv in lad.levels],
            "ledger": _ledger_summary(cfg, led),
            "fills": [f.to_dict() for f in result.fills],
        }


# ---------------------------------------------------------------- orders

@app.post("/api/orders")
def place_order():
    # Hard server-side block: live ordering disabled (monitor-only system).
    raise HTTPException(status_code=403, detail=ORDERS_DISABLED_DETAIL)


# ---------------------------------------------------------------- tradex

@app.post("/api/tradex/connect")
def tradex_connect():
    """Attempt a real TradeX login. Reports success/failure honestly."""
    try:
        info = tradex_client.login()
    except TradeXError as exc:
        _audit("TRADEX_CONNECT_FAILED", {"error": str(exc)})
        return {"ok": False, "error": str(exc),
                "status": tradex_client.status()}
    feed_result = tradex_feed.start(token=tradex_client.token)
    _audit("TRADEX_CONNECTED", {"user_id": tradex_client.user_id})
    return {"ok": True, "login": info, "feed": feed_result,
            "status": tradex_client.status()}


@app.post("/api/tradex/disconnect")
def tradex_disconnect():
    tradex_feed.stop()
    err = None
    if tradex_client.authenticated:
        try:
            tradex_client.logout()
        except TradeXError as exc:
            err = str(exc)
    market_state.on_disconnect()
    _audit("TRADEX_DISCONNECTED", {"error": err} if err else None)
    return {"ok": err is None, "error": err,
            "status": tradex_client.status()}


@app.get("/api/tradex/status")
def tradex_status():
    return {
        "rest": tradex_client.status(),
        "feed": tradex_feed.status(),
        "market_state": market_state.state(),
        "connection": _connection_status(),
        "live_trading_enabled": LIVE_TRADING_ENABLED,
    }


@app.get("/api/tradex/quotes")
def tradex_quotes():
    return {"state": market_state.state(),
            "quotes": tradex_feed.latest_quotes()}


# ---------------------------------------------------------------- audit

@app.get("/api/audit")
def get_audit(tail: int = 100):
    if not os.path.exists(AUDIT_PATH):
        return {"entries": []}
    with open(AUDIT_PATH, "r", encoding="utf-8") as fh:
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    entries = []
    for ln in lines[-tail:]:
        try:
            entries.append(json.loads(ln))
        except json.JSONDecodeError:
            entries.append({"raw": ln})
    return {"entries": entries}


# ---------------------------------------------------------------- static

if os.path.isdir(STATIC_DIR):
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
else:
    @app.get("/")
    def root():
        return {"detail": "frontend not built — run `npm run build` in frontend/",
                "api": "/api/state"}
