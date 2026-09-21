"""
strike_selector.py
------------------
Delta matching logic using real chain structure and ordered sequential scanning.
Updated for Target 0.70 and Target 0.30 Deltas.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional
from delta_scraper import OptionRow

logger = logging.getLogger(__name__)


@dataclass
class SelectedStrikes:
    option_type: str

    # -------------------------------------------------
    # 0.70 TARGET
    # -------------------------------------------------
    strike_070: Optional[float] = None
    delta_070: Optional[float] = None
    premium_070: Optional[float] = None

    strike_070_above_1: Optional[float] = None
    delta_070_above_1: Optional[float] = None
    premium_070_above_1: Optional[float] = None

    strike_070_below_1: Optional[float] = None
    delta_070_below_1: Optional[float] = None
    premium_070_below_1: Optional[float] = None

    # -------------------------------------------------
    # 0.30 TARGET
    # -------------------------------------------------
    strike_030: Optional[float] = None
    delta_030: Optional[float] = None
    premium_030: Optional[float] = None

    strike_030_above: Optional[float] = None
    delta_030_above: Optional[float] = None
    premium_030_above: Optional[float] = None

    strike_030_below: Optional[float] = None
    delta_030_below: Optional[float] = None
    premium_030_below: Optional[float] = None

    notes: str = ""

    def is_complete(self) -> bool:
        return all([self.strike_070, self.strike_030])

    def to_dict(self) -> dict:
        return {
            "option_type": self.option_type,
            # -----------------------------
            # 0.70 Target
            # -----------------------------
            "strike_070": self.strike_070,
            "delta_070": self.delta_070,
            "premium_070": self.premium_070,

            "strike_070_above_1": self.strike_070_above_1,
            "delta_070_above_1": self.delta_070_above_1,
            "premium_070_above_1": self.premium_070_above_1,

            "strike_070_below_1": self.strike_070_below_1,
            "delta_070_below_1": self.delta_070_below_1,
            "premium_070_below_1": self.premium_070_below_1,

            # -----------------------------
            # 0.30 Target
            # -----------------------------
            "strike_030": self.strike_030,
            "delta_030": self.delta_030,
            "premium_030": self.premium_030,

            "strike_030_above": self.strike_030_above,
            "delta_030_above": self.delta_030_above,
            "premium_030_above": self.premium_030_above,

            "strike_030_below": self.strike_030_below,
            "delta_030_below": self.delta_030_below,
            "premium_030_below": self.premium_030_below,

            "notes": self.notes
        }


def select_strikes_by_delta(
    rows: list[OptionRow],
    option_type: str
) -> SelectedStrikes:

    result = SelectedStrikes(option_type=option_type)

    if not rows:
        result.notes = "No option rows provided."
        return result

    # ---------------------------------------------------------
    # CLEAN ROWS (0.01 <= delta <= 0.99)
    # ---------------------------------------------------------
    clean_rows = [
        r for r in rows
        if (
            r.delta is not None
            and r.ltp is not None
            and 0.01 <= abs(r.delta) <= 0.99
            and r.ltp > 0
        )
    ]

    if not clean_rows:
        result.notes = "No valid rows after cleaning."
        return result

    # ---------------------------------------------------------
    # PRESERVE REAL OPTION CHAIN STRUCTURE
    # ---------------------------------------------------------
    if option_type == "CE":
        # CE: lower strike -> higher delta
        ordered = sorted(clean_rows, key=lambda x: x.strike)
    else:
        # PE: higher strike -> higher delta
        ordered = sorted(clean_rows, key=lambda x: x.strike, reverse=True)

    logger.info("=" * 70)
    logger.info(f"OPTION TYPE: {option_type}")
    logger.info("ORDERED OPTION CHAIN:")
    
    for r in ordered:
        logger.info(
            f"Strike={r.strike} | "
            f"Delta={r.delta:.4f} | "
            f"LTP={r.ltp}"
        )

    logger.info("=" * 70)

    # If rows locked by scraper are passed directly (e.g., [target_070, target_030])
    if len(rows) >= 1 and rows[0] is not None:
        row0 = rows[0]
        result.strike_070 = row0.strike
        result.delta_070 = row0.delta
        result.premium_070 = row0.ltp

    if len(rows) >= 2 and rows[1] is not None:
        row1 = rows[1]
        result.strike_030 = row1.strike
        result.delta_030 = row1.delta
        result.premium_030 = row1.ltp

    # Fallback scanning if exact targets were not pre-locked
    if result.strike_070 is None:
        for idx, row in enumerate(ordered):
            if abs(row.delta) <= 0.70:
                result.strike_070 = row.strike
                result.delta_070 = row.delta
                result.premium_070 = row.ltp
                if idx > 0:
                    above = ordered[idx - 1]
                    result.strike_070_above_1 = above.strike
                    result.delta_070_above_1 = above.delta
                    result.premium_070_above_1 = above.ltp
                if idx < len(ordered) - 1:
                    below = ordered[idx + 1]
                    result.strike_070_below_1 = below.strike
                    result.delta_070_below_1 = below.delta
                    result.premium_070_below_1 = below.ltp
                break

    if result.strike_030 is None:
        for idx, row in enumerate(ordered):
            if abs(row.delta) <= 0.30:
                result.strike_030 = row.strike
                result.delta_030 = row.delta
                result.premium_030 = row.ltp
                if idx > 0:
                    above = ordered[idx - 1]
                    result.strike_030_above = above.strike
                    result.delta_030_above = above.delta
                    result.premium_030_above = above.ltp
                if idx < len(ordered) - 1:
                    below = ordered[idx + 1]
                    result.strike_030_below = below.strike
                    result.delta_030_below = below.delta
                    result.premium_030_below = below.ltp
                break

    if result.strike_070 is None:
        result.notes += "No strike near/below 0.70 found. "
    if result.strike_030 is None:
        result.notes += "No strike near/below 0.30 found. "

    return result


def log_selection_summary(sel: SelectedStrikes) -> None:
    """Pretty-print the selection result."""
    logger.info("=" * 55)
    logger.info(f"OPTION TYPE : {sel.option_type}")
    
    strike_070_str = f"{sel.strike_070}" if sel.strike_070 is not None else "None"
    strike_030_str = f"{sel.strike_030}" if sel.strike_030 is not None else "None"
    
    logger.info(f"DELTA ~0.70 : Strike={strike_070_str:<8} Delta={sel.delta_070}  Premium={sel.premium_070}")
    logger.info(f"DELTA ~0.30 : Strike={strike_030_str:<8} Delta={sel.delta_030}  Premium={sel.premium_030}")
    
    if sel.notes:
        logger.info(f"NOTES       : {sel.notes}")
    logger.info("=" * 55)
