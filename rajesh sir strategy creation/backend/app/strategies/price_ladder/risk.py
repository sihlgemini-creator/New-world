"""Configurable risk limits.

Limits are checked before generating a new order. When a limit is hit the
engine records a risk event and skips generation — state is never discarded.
None means "unlimited".
"""

from __future__ import annotations

from typing import List

from backend.app.strategies.price_ladder.models import LadderConfig


class RiskManager:
    def __init__(self, config: LadderConfig) -> None:
        self._config = config

    def check_new_sell(
        self,
        *,
        active_sell_orders: int,
        current_sell_reservation: int,
        additional_qty: int,
        daily_realized_pnl: float,
    ) -> List[str]:
        violations: List[str] = []
        cfg = self._config
        if (
            cfg.max_active_sell_orders is not None
            and active_sell_orders + 1 > cfg.max_active_sell_orders
        ):
            violations.append(
                f"max_active_sell_orders: {active_sell_orders + 1} > "
                f"{cfg.max_active_sell_orders}"
            )
        if (
            cfg.max_sell_reservation is not None
            and current_sell_reservation + additional_qty > cfg.max_sell_reservation
        ):
            violations.append(
                f"max_sell_reservation: "
                f"{current_sell_reservation + additional_qty} > "
                f"{cfg.max_sell_reservation}"
            )
        if (
            cfg.max_daily_loss is not None
            and daily_realized_pnl <= -abs(cfg.max_daily_loss)
        ):
            violations.append(
                f"max_daily_loss: realized {daily_realized_pnl} <= "
                f"{-abs(cfg.max_daily_loss)}"
            )
        return violations

    def check_new_buyback(
        self,
        *,
        active_buyback_orders: int,
        outstanding_buyback_qty: int,
        additional_qty: int,
    ) -> List[str]:
        violations: List[str] = []
        cfg = self._config
        if (
            cfg.max_active_buyback_orders is not None
            and active_buyback_orders + 1 > cfg.max_active_buyback_orders
        ):
            violations.append(
                f"max_active_buyback_orders: {active_buyback_orders + 1} > "
                f"{cfg.max_active_buyback_orders}"
            )
        if (
            cfg.max_outstanding_buyback_qty is not None
            and outstanding_buyback_qty + additional_qty
            > cfg.max_outstanding_buyback_qty
        ):
            violations.append(
                f"max_outstanding_buyback_qty: "
                f"{outstanding_buyback_qty + additional_qty} > "
                f"{cfg.max_outstanding_buyback_qty}"
            )
        return violations
