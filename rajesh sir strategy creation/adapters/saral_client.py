"""Broker adapter interface.

LIVE TRADING IS DISABLED. Every real-broker implementation is UNVERIFIED:
no endpoints below are confirmed to exist; the TradetronAdapter skeleton raises
NotImplementedError until OAuth access is granted and the real API is
integrated and verified in a sandbox. The paper simulator
(simulator/paper_market.py) is the ONLY execution path currently active.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from core.models import Fill, OrderSide, OrderStatus


class BrokerAdapter(ABC):
    """Abstract interface between the strategy and a broker/exchange API."""

    @abstractmethod
    def place_order(self, symbol: str, side: OrderSide, qty: int,
                    price: float, **kwargs) -> str:
        """Place an order; returns broker order id."""
        raise NotImplementedError

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def order_status(self, order_id: str) -> OrderStatus:
        raise NotImplementedError

    @abstractmethod
    def trades(self) -> List[Fill]:
        raise NotImplementedError

    @abstractmethod
    def positions(self) -> Dict[str, dict]:
        raise NotImplementedError

    @abstractmethod
    def subscribe_quotes(self, symbols: List[str]) -> None:
        raise NotImplementedError


class TradetronAdapter(BrokerAdapter):
    """UNVERIFIED — TODO-IMPLEMENT-AFTER-OAUTH.

    Tradetron API access requires OAuth 2.0 authorization. Until that flow is
    completed and every endpoint is verified in a sandbox environment, ALL
    methods raise NotImplementedError. Do NOT invent or assume endpoints.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "TradetronAdapter is UNVERIFIED and not implemented. "
            "Complete OAuth authorization and verify the API in sandbox "
            "before enabling live trading. Use the paper simulator instead."
        )

    def place_order(self, symbol, side, qty, price, **kwargs):
        raise NotImplementedError

    def cancel_order(self, order_id):
        raise NotImplementedError

    def order_status(self, order_id):
        raise NotImplementedError

    def trades(self):
        raise NotImplementedError

    def positions(self):
        raise NotImplementedError

    def subscribe_quotes(self, symbols):
        raise NotImplementedError
