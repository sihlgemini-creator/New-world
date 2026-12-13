"""Pre-trade holdings validation (holdings gate).

Provider selection is driven by the session config's `execution_mode`:
- "paper" -> PaperHoldingsProvider: reads the `paper_holdings` table
  (seedable via POST /api/paper-holdings). A client+symbol with NO row is
  treated as UNVERIFIED (gate passes) — this keeps the paper demo
  unconstrained until holdings are explicitly seeded. An explicit row,
  including qty=0, is enforced.
- "live"  -> TradeXHoldingsProvider: queries the broker via
  adapters/tradex.py (POST /Holdings), mapping rows by nse_code/nse_name/
  symbol and summing free_qty. LIVE ONLY — never used in paper mode. Raises
  HoldingsError with a clear message when TRADEX_BASE_URL is unset.

Required quantity rule (per spec): actual_qty >= qty_per_level AND
actual_qty >= starting_inventory, i.e. required = max(qty_per_level,
starting_inventory).
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from backend.app.database.models import PaperHolding


class HoldingsError(Exception):
    """Holdings could not be verified (e.g. broker API not configured)."""


class HoldingsProvider:
    def get_holdings(
        self, db: Session, client_id: int, symbol: str
    ) -> Optional[int]:
        raise NotImplementedError


class PaperHoldingsProvider(HoldingsProvider):
    def get_holdings(
        self, db: Session, client_id: int, symbol: str
    ) -> Optional[int]:
        row = (
            db.query(PaperHolding)
            .filter(PaperHolding.client_id == client_id,
                    PaperHolding.symbol == symbol)
            .one_or_none()
        )
        return None if row is None else row.qty


class TradeXHoldingsProvider(HoldingsProvider):
    """LIVE ONLY. Raises HoldingsError when TradeX is not configured."""

    def get_holdings(
        self, db: Session, client_id: int, symbol: str
    ) -> Optional[int]:
        from adapters.tradex import TradeXClient, TradeXError

        client = TradeXClient()  # env-driven; raises cleanly on use if unset
        try:
            rows = client.holdings()  # POST /Holdings
        except TradeXError as exc:
            raise HoldingsError(f"live holdings check failed: {exc}") from exc
        total = 0
        wanted = symbol.upper()
        for row in rows or []:
            codes = {
                str(row.get(k, "")).upper()
                for k in ("nse_code", "nse_name", "symbol", "NseCode", "Symbol")
            }
            if wanted not in codes:
                continue
            qty = row.get("free_qty", row.get("FreeQty", row.get("qty", 0)))
            try:
                total += int(qty)
            except (TypeError, ValueError):
                continue
        return total


def provider_for(config_snapshot: dict) -> HoldingsProvider:
    mode = str(config_snapshot.get("execution_mode") or "paper").lower()
    if mode == "live":
        return TradeXHoldingsProvider()
    return PaperHoldingsProvider()


def check_holdings(
    db: Session, client_id: int, config_snapshot: dict
) -> dict:
    """Return {actual_qty, required_qty, sufficient} for the gate.

    actual_qty is None when paper holdings are unverified (no row seeded).
    """
    symbol = config_snapshot["symbol"]
    required = max(
        int(config_snapshot["qty_per_level"]),
        int(config_snapshot.get("starting_inventory", 0)),
    )
    actual = provider_for(config_snapshot).get_holdings(db, client_id, symbol)
    if actual is None:
        return {"actual_qty": None, "required_qty": required, "sufficient": True}
    return {
        "actual_qty": actual,
        "required_qty": required,
        "sufficient": actual >= required,
    }
