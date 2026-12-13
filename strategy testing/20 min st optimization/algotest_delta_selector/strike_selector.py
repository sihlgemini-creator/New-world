"""
strike_selector.py
------------------
Final mapping for rows already locked by delta_scraper.

New spec (0.35/0.15, nearest-to-target):
  rows[0] = scraper's locked SELL-leg row (delta nearest to +/-0.35)
  rows[1] = scraper's locked BUY-leg row  (delta nearest to +/-0.15)

Nearest-to-target can land slightly ABOVE the target, so validation uses a
tolerance window instead of the old strict "below target" rule.
"""

import logging
from dataclasses import dataclass
from typing import Optional

from delta_scraper import OptionRow

logger = logging.getLogger(__name__)

DELTA_TOLERANCE = 0.15   # accept |abs(delta) - target| <= 0.15


@dataclass
class SelectedStrikes:
    option_type: str

    sell_strike: Optional[float] = None
    sell_delta: Optional[float] = None
    sell_premium: Optional[float] = None

    buy_strike: Optional[float] = None
    buy_delta: Optional[float] = None
    buy_premium: Optional[float] = None

    notes: str = ""

    def is_complete(self) -> bool:
        return self.sell_strike is not None and self.buy_strike is not None

    def to_dict(self) -> dict:
        return {
            "option_type": self.option_type,
            "sell_strike": self.sell_strike,
            "sell_delta": self.sell_delta,
            "sell_premium": self.sell_premium,
            "buy_strike": self.buy_strike,
            "buy_delta": self.buy_delta,
            "buy_premium": self.buy_premium,
            "notes": self.notes,
        }


def select_strikes_by_delta(
    rows: list[OptionRow],
    option_type: str,
    sell_target: float = 0.35,
    buy_target: float = 0.15,
) -> SelectedStrikes:
    """
    Map scraper-locked rows into output fields by position only.

    rows[0] is the scraper's locked SELL (0.35) row.
    rows[1] is the scraper's locked BUY (0.15) row.

    No additional selection, nearest matching, sorting, or same-row reuse.
    """
    result = SelectedStrikes(option_type=option_type)

    if not rows:
        result.notes = "No option rows provided."
        return result

    row_sell = rows[0] if len(rows) >= 1 else None
    row_buy = rows[1] if len(rows) >= 2 else None

    if row_sell is not None and _valid_locked_row(row_sell, option_type):
        if abs(abs(row_sell.delta) - sell_target) <= DELTA_TOLERANCE:
            result.sell_strike = _clean_strike(row_sell.strike)
            result.sell_delta = row_sell.delta
            result.sell_premium = row_sell.ltp
        else:
            result.notes += f"Locked SELL row delta {row_sell.delta} too far from {sell_target}. "
    elif row_sell is not None:
        result.notes += f"Rejected invalid SELL locked row {row_sell}. "

    if row_buy is not None and _valid_locked_row(row_buy, option_type):
        if _same_strike(result.sell_strike, row_buy.strike):
            result.notes += "Rejected same-strike BUY locked row. "
        elif abs(abs(row_buy.delta) - buy_target) <= DELTA_TOLERANCE:
            result.buy_strike = _clean_strike(row_buy.strike)
            result.buy_delta = row_buy.delta
            result.buy_premium = row_buy.ltp
        else:
            result.notes += f"Locked BUY row delta {row_buy.delta} too far from {buy_target}. "
    elif row_buy is not None:
        result.notes += f"Rejected invalid BUY locked row {row_buy}. "

    if result.sell_strike is None:
        result.notes += "No SELL strike found. "

    if result.buy_strike is None:
        result.notes += "No BUY strike found. "

    return result


def log_selection_summary(sel: SelectedStrikes, sell_target: float = 0.35,
                          buy_target: float = 0.15) -> None:
    """Pretty-print the selection result."""
    logger.info("=" * 55)
    logger.info(f"OPTION TYPE : {sel.option_type}")

    logger.info(
        f"SELL ~{sell_target:.2f} : Strike={sel.sell_strike}  "
        f"Delta={sel.sell_delta}  Premium={sel.sell_premium}"
    )
    logger.info(
        f"BUY  ~{buy_target:.2f} : Strike={sel.buy_strike}  "
        f"Delta={sel.buy_delta}  Premium={sel.buy_premium}"
    )

    if sel.notes:
        logger.info(f"NOTES       : {sel.notes}")
    logger.info("=" * 55)


def _valid_locked_row(row: OptionRow, option_type: str) -> bool:
    if row.option_type != option_type:
        return False
    if row.strike is None or row.delta is None or row.ltp is None:
        return False
    if not float(row.strike).is_integer():
        return False
    if int(round(row.strike)) % 50 != 0:
        return False
    if row.strike < 5000 or row.strike > 100000:
        return False
    if row.ltp <= 0:
        return False
    if abs(row.delta) < 0.01 or abs(row.delta) > 0.99:
        return False
    if option_type == "CE" and row.delta <= 0:
        return False
    if option_type == "PE" and row.delta >= 0:
        return False
    return True


def _clean_strike(strike: float) -> float:
    if float(strike).is_integer():
        return int(strike)
    return strike


def _same_strike(left: Optional[float], right: float) -> bool:
    if left is None:
        return False
    return int(round(left)) == int(round(right))
