from typing import List, Dict, Optional
from engine.logger import get_logger
from engine.models import TradeRecord

logger = get_logger()

class TradebookManager:
    def __init__(self):
        self._trades: Dict[str, TradeRecord] = {}
        self._next_main_trade_num = 1

    def generate_trade_id(self, parent_trade_id: Optional[str] = None) -> str:
        """
        Generates a new hierarchical trade ID.
        If no parent, generates 'Trade 1', 'Trade 2', etc.
        If parent is provided, generates 'Trade 1.1', 'Trade 1.2', etc.
        """
        if not parent_trade_id:
            trade_id = f"Trade {self._next_main_trade_num}"
            self._next_main_trade_num += 1
            return trade_id
        else:
            # We want to find the next sub-index for the parent_trade_id
            # E.g. "Trade 1" -> "Trade 1.1" -> "Trade 1.2"
            sub_count = 1
            prefix = f"{parent_trade_id}."
            for key in self._trades.keys():
                if key.startswith(prefix):
                    try:
                        suffix = key[len(prefix):]
                        num = int(suffix)
                        sub_count = max(sub_count, num + 1)
                    except ValueError:
                        pass
            return f"{parent_trade_id}.{sub_count}"

    def record_trade(self, record: TradeRecord) -> None:
        """
        Records a finalized trade in the tradebook.
        Raises ValueError if the trade ID is already present.
        """
        if record.trade_id in self._trades:
            raise ValueError(f"Trade ID {record.trade_id} already exists in tradebook")
        self._trades[record.trade_id] = record
        logger.info(f"Recorded trade {record.trade_id} in tradebook (Exit: {record.exit_reason}, PnL: {record.pnl:.2f})")

    def get_all_trades(self) -> List[TradeRecord]:
        """Returns all recorded trades."""
        return list(self._trades.values())
