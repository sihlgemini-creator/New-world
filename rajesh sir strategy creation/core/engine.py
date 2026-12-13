"""TradingEngine: drives PriceLadder + simulated fills from a price feed.

PAPER MODE ONLY. With the demo feed enabled it loops in a background asyncio
task: feed tick -> ladder.on_price -> SELL_ORDER/BUYBACK_ORDER actions are
filled PaperMarket-style (at the NEXT tick's price) -> fills recorded into the
FillLedger via ladder.on_sell_fill/on_buyback_fill -> timestamped order and
trade entries appended -> snapshots persisted.

Safety guard: if a real market-data feed ever becomes healthy
(``real_feed_active()`` returns True), the demo feed is immediately
suppressed and no simulated tick is used for any decision (real feed wins).
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from typing import Callable, Dict, List, Optional

from .demo_feed import DemoFeed, Tick
from .ladder import PriceLadder
from .ledger import FillLedger
from .models import Fill, OrderSide, StockConfig


class TradingEngine:
    STOPPED = "STOPPED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    EMERGENCY_STOPPED = "EMERGENCY_STOPPED"

    def __init__(self,
                 get_stocks: Callable[[], List[StockConfig]],
                 get_ladder: Callable[[StockConfig], PriceLadder],
                 get_ledger: Callable[[StockConfig], FillLedger],
                 orders: List[dict],
                 trades: List[dict],
                 feed: Optional[DemoFeed] = None,
                 tick_interval: float = 1.0,
                 real_feed_active: Optional[Callable[[], bool]] = None,
                 snapshot_path: Optional[str] = None):
        self._get_stocks = get_stocks
        self._get_ladder = get_ladder
        self._get_ledger = get_ledger
        self.orders = orders            # shared list of order entries
        self.trades = trades            # shared list of trade entries
        self.feed = feed if feed is not None else DemoFeed()
        self.tick_interval = max(0.01, tick_interval)
        self._real_feed_active = real_feed_active or (lambda: False)
        self.snapshot_path = snapshot_path

        self._lock = threading.RLock()
        self._status = self.STOPPED
        self._tick_index = 0
        self._ltp: Dict[str, Tick] = {}
        self._pending: List[dict] = []   # order dicts awaiting next-tick fill
        self._demo_active = False

    # ---------------------------------------------------------------- control

    @property
    def status(self) -> str:
        return self._status

    @property
    def tick_index(self) -> int:
        return self._tick_index

    def start(self) -> None:
        with self._lock:
            self._status = self.RUNNING

    def pause(self) -> None:
        with self._lock:
            if self._status == self.RUNNING:
                self._status = self.PAUSED

    def resume(self) -> None:
        with self._lock:
            if self._status == self.PAUSED:
                self._status = self.RUNNING

    def emergency_stop(self) -> None:
        with self._lock:
            self._status = self.EMERGENCY_STOPPED
            self._demo_active = False

    def stop(self) -> None:
        with self._lock:
            self._status = self.STOPPED
            self._demo_active = False

    # ---------------------------------------------------------------- state

    def ltp(self, symbol: str) -> Optional[Tick]:
        with self._lock:
            return self._ltp.get(symbol)

    def feed_status(self) -> str:
        with self._lock:
            if self._real_feed_active():
                return "REAL FEED CONNECTED - DEMO FEED DISABLED"
            if self._status in (self.RUNNING, self.PAUSED):
                return "SIMULATED DEMO FEED"
            return "NO FEED"

    # ---------------------------------------------------------------- ticks

    def tick_once(self) -> int:
        """Process one tick for every enabled stock. Returns new order count.

        No-op unless RUNNING. Suppressed entirely while a real feed is
        healthy so simulated prices never influence decisions.
        """
        with self._lock:
            if self._status != self.RUNNING:
                return 0
            if self._real_feed_active():
                self._demo_active = False
                return 0
            self._demo_active = True
            self._tick_index += 1
            new_orders = 0
            for cfg in [s for s in self._get_stocks() if s.enabled]:
                new_orders += self._tick_stock(cfg)
            self._persist()
            return new_orders

    def _tick_stock(self, cfg: StockConfig) -> int:
        lad = self._get_ladder(cfg)
        led = self._get_ledger(cfg)
        tick = self.feed.tick(cfg)
        self._ltp[cfg.symbol] = tick

        now = time.time()
        ts_iso = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now))
        ts_hms = time.strftime("%H:%M:%S", time.localtime(now))

        # 1. New ladder actions become pending orders, fillable next tick.
        new_orders = 0
        for act in lad.on_price(tick.price):
            od = {
                "time": ts_hms, "ts": ts_iso, "symbol": cfg.symbol,
                "side": act.order.side.value, "qty": act.order.qty,
                "price": round(act.order.price, 4),
                "status": "PENDING (SIMULATED)", "filled_qty": 0,
                "level_id": act.order.level_id,
                "fill_tick": self._tick_index + 1,
                "simulated": True,
            }
            self.orders.append(od)
            self._pending.append(od)
            new_orders += 1

        # 2. Fill eligible pending orders at THIS tick's price (next-tick fill).
        still_pending: List[dict] = []
        for od in self._pending:
            if od["symbol"] != cfg.symbol or self._tick_index < od["fill_tick"]:
                still_pending.append(od)
                continue
            fill_qty = od["qty"] - od["filled_qty"]
            if fill_qty <= 0:
                continue
            side = OrderSide(od["side"])
            led.record_fill(Fill(side=side, qty=fill_qty, price=tick.price,
                                 level_id=od["level_id"]))
            if side == OrderSide.SELL:
                lad.on_sell_fill(od["level_id"], fill_qty, tick.price)
            else:
                lad.on_buyback_fill(od["level_id"], fill_qty, tick.price)
            od["filled_qty"] += fill_qty
            od["fill_price"] = tick.price
            od["status"] = "FILLED (SIMULATED)"
            self.trades.append({
                "time": ts_hms, "ts": ts_iso, "symbol": cfg.symbol,
                "side": od["side"], "qty": fill_qty, "price": tick.price,
                "level_id": od["level_id"],
                "pnl": round(led.realized_pnl, 2),
                "simulated": True,
            })
            if od["filled_qty"] < od["qty"]:
                od["fill_tick"] = self._tick_index + 1
                still_pending.append(od)
        self._pending = still_pending
        return new_orders

    # ---------------------------------------------------------------- loop

    async def run(self) -> None:
        """Async tick loop; exits immediately on stop / emergency-stop."""
        while self.status not in (self.STOPPED, self.EMERGENCY_STOPPED):
            if self.status == self.RUNNING:
                self.tick_once()
                await self._interruptible_sleep(self.tick_interval)
            else:  # PAUSED
                await asyncio.sleep(0.05)

    async def _interruptible_sleep(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while self.status == self.RUNNING and time.monotonic() < deadline:
            await asyncio.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    # ---------------------------------------------------------------- snapshot

    def _persist(self) -> None:
        if not self.snapshot_path:
            return
        stocks = {}
        for cfg in [s for s in self._get_stocks() if s.enabled]:
            lad = self._get_ladder(cfg)
            led = self._get_ledger(cfg)
            tick = self._ltp.get(cfg.symbol)
            stocks[cfg.symbol] = {
                "ltp": tick.price if tick else None,
                "ltp_simulated": tick is not None,
                "ladder": lad.to_dict(),
                "ledger": {
                    "inventory": led.inventory,
                    "total_buy_qty": led.total_buy_qty,
                    "total_sell_qty": led.total_sell_qty,
                    "realized_pnl": round(led.realized_pnl, 2),
                },
            }
        data = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "engine_status": self._status,
            "feed_status": self.feed_status(),
            "tick_index": self._tick_index,
            "stocks": stocks,
        }
        tmp = self.snapshot_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp, self.snapshot_path)
