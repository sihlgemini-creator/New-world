"""Fill-lot to buyback-obligation tracking.

Every confirmed SELL fill lot creates exactly one BuybackObligation keyed by
its fill_id. An obligation completes only when its buy qty has actually
filled; rejected or unfilled buy orders leave it outstanding and visible.
"""

from __future__ import annotations

from typing import Dict, List

from backend.app.strategies.price_ladder.models import (
    BuybackObligation,
    ObligationStatus,
)


class BuybackBook:
    def __init__(self) -> None:
        self._obligations: Dict[str, BuybackObligation] = {}

    def add(self, obligation: BuybackObligation) -> None:
        self._obligations[obligation.obligation_id] = obligation

    def get(self, obligation_id: str) -> BuybackObligation | None:
        return self._obligations.get(obligation_id)

    def get_by_fill_id(self, fill_id: str) -> BuybackObligation | None:
        for ob in self._obligations.values():
            if ob.fill_id == fill_id:
                return ob
        return None

    def all(self) -> List[BuybackObligation]:
        return list(self._obligations.values())

    @property
    def outstanding(self) -> List[BuybackObligation]:
        return [
            ob
            for ob in self._obligations.values()
            if ob.status != ObligationStatus.COMPLETED
        ]

    @property
    def outstanding_qty(self) -> int:
        return sum(ob.remaining_qty for ob in self.outstanding)

    def to_dict(self) -> dict:
        return {
            "obligations": {
                oid: ob.to_dict() for oid, ob in self._obligations.items()
            }
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BuybackBook":
        book = cls()
        for oid, ob_data in data.get("obligations", {}).items():
            book._obligations[oid] = BuybackObligation.from_dict(ob_data)
        return book
