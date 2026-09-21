from typing import List
from engine.models import TradeRecord

class TradeIDValidationError(Exception):
    """Custom exception raised when trade ID validation fails."""
    pass

class TradeIDValidator:
    @staticmethod
    def validate_trades(trades: List[TradeRecord]) -> None:
        """
        Validates the trade list to ensure:
        1. All trade_ids are globally unique.
        2. If a parent_trade_id is present, it must refer to a trade_id that exists in the list.
        3. No trade can be its own parent.
        """
        trade_ids = set()
        
        # Check uniqueness of trade IDs
        for trade in trades:
            tid = trade.trade_id
            if tid in trade_ids:
                raise TradeIDValidationError(
                    f"Duplicate Trade ID found: '{tid}'. Every Trade ID must be globally unique."
                )
            trade_ids.add(tid)
            
        # Check parent-child relationships
        for trade in trades:
            parent_id = trade.parent_trade_id
            tid = trade.trade_id
            
            if parent_id is not None and parent_id != "N/A" and parent_id != "":
                if parent_id == tid:
                    raise TradeIDValidationError(
                        f"Self-referential parent-child relationship found: Trade '{tid}' cannot be its own parent."
                    )
                if parent_id not in trade_ids:
                    raise TradeIDValidationError(
                        f"Orphan child trade found: Trade '{tid}' references Parent Trade ID '{parent_id}' which does not exist."
                    )
