"""Single-File Complete Python Implementation of TradingView Pine Script v6 'Volume Imbalance' Indicator.

Exact 1:1 Mathematical & Execution Parity with Pine Script:
- Detection Formulas: Type-1 (Classic), Type-2 (Advanced), Type-3 (Advanced)
- Box Coordinates: left = bar_index - 1, right = bar_index + 1, top, bottom
- FIFO Max Boxes Eviction: max_vi_boxes per direction
- Lifecycle Management: Engulf vs Mitigate modes, unmitigated/all extension, touch highlighting
- Historical Batch & Real-Time Live Streaming interfaces.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class VIConfig:
    """Settings matching Pine Script v6 inputs exactly."""
    vi_type: str = "Classic"                   # "None", "Classic", "Advanced"
    max_vi_boxes: int = 100                    # 1 to 500
    vi_mitigation_type: str = "Engulf"         # "Engulf", "Mitigate"
    extend_unmitigated_vi: bool = True         # Extend unmitigated boxes
    extend_all_vi: bool = False                # Extend all boxes
    highlight_box: bool = True                 # Highlight box on touch
    mitigated_box_color_enabled: bool = True   # Change color when mitigated
    float_tolerance: float = 1e-10


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass(frozen=True)
class Bar:
    """Represents a single OHLC candle."""
    bar_index: int
    datetime: Any
    open: float
    high: float
    low: float
    close: float
    volume: Optional[float] = None


@dataclass
class VIBOX:
    """Represents a Pine Script `box` object with lifecycle state."""
    zone_id: str
    direction: str                     # "bullish" | "bearish"
    vi_type: str                       # "Type1" | "Type2" | "Type3"
    created_bar: int                   # bar_index when box was created
    created_time: Any                  # timestamp when created
    top: float                         # box top price coordinate
    bottom: float                      # box bottom price coordinate
    left_bar: int                      # initial left index (created_bar - 1)
    right_bar: int                     # current right index (bar_index + 1)
    mitigated: bool = False
    mitigation_type: Optional[str] = None
    mitigation_bar: Optional[int] = None
    mitigation_time: Optional[Any] = None
    highlighted: bool = False           # Current bar touch highlight state
    status: str = "ACTIVE"              # "ACTIVE" | "MITIGATED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "direction": self.direction,
            "vi_type": self.vi_type,
            "created_bar": self.created_bar,
            "created_time": self.created_time,
            "top": self.top,
            "bottom": self.bottom,
            "left_bar": self.left_bar,
            "right_bar": self.right_bar,
            "status": self.status,
            "mitigated": self.mitigated,
            "mitigation_type": self.mitigation_type,
            "mitigation_bar": self.mitigation_bar,
            "mitigation_time": self.mitigation_time,
            "highlighted": self.highlighted,
        }


# ============================================================================
# DETERMINISTIC PINE SCRIPT DETECTOR & MANAGER
# ============================================================================

class VolumeImbalance:
    """Complete 1:1 Pine Script Volume Imbalance Indicator Engine."""

    def __init__(self, config: Optional[VIConfig] = None):
        self.config = config or VIConfig()

        # Storage matching Pine: var array<box> bullishVIBoxes, bearishVIBoxes
        self.bullish_boxes: List[VIBOX] = []
        self.bearish_boxes: List[VIBOX] = []

        # Historical registry of all detected boxes (never evicted)
        self.all_created_boxes: List[VIBOX] = []

        self.prev_bar: Optional[Bar] = None
        self.current_bar_index: int = -1
        self._seq_counter: int = 0

    def reset(self) -> None:
        """Reset all indicator state."""
        self.bullish_boxes.clear()
        self.bearish_boxes.clear()
        self.all_created_boxes.clear()
        self.prev_bar = None
        self.current_bar_index = -1
        self._seq_counter = 0

    # ------------------------------------------------------------------------
    # Pine Detection Formulas (1:1 Mathematical Parity)
    # ------------------------------------------------------------------------

    @staticmethod
    def is_bullish_type1(curr: Bar, prev: Bar) -> bool:
        """Pine: isBullishVIType1() => open > close[1] and low <= high[1] and close > open and close[1] > open[1]"""
        return (
            curr.open > prev.close
            and curr.low <= prev.high
            and curr.close > curr.open
            and prev.close > prev.open
        )

    @staticmethod
    def is_bearish_type1(curr: Bar, prev: Bar) -> bool:
        """Pine: isBearishVIType1() => open < close[1] and high >= low[1] and close < open and close[1] < open[1]"""
        return (
            curr.open < prev.close
            and curr.high >= prev.low
            and curr.close < curr.open
            and prev.close < prev.open
        )

    @staticmethod
    def is_bullish_type2(curr: Bar, prev: Bar) -> bool:
        """Pine: isBullishVIType2() => open < close[1] and close > open and close[1] > open[1] and high >= low[1]"""
        return (
            curr.open < prev.close
            and curr.close > curr.open
            and prev.close > prev.open
            and curr.high >= prev.low
        )

    @staticmethod
    def is_bearish_type2(curr: Bar, prev: Bar) -> bool:
        """Pine: isBearishVIType2() => open > close[1] and close < open and close[1] < open[1] and low <= high[1]"""
        return (
            curr.open > prev.close
            and curr.close < curr.open
            and prev.close < prev.open
            and curr.low <= prev.high
        )

    @staticmethod
    def is_bullish_type3(curr: Bar, prev: Bar) -> bool:
        """Pine: isBullishVIType3() => (open > close[1] or open < close[1]) and close > open and close[1] < open[1] and high >= low[1] and low <= high[1]"""
        return (
            (curr.open > prev.close or curr.open < prev.close)
            and curr.close > curr.open
            and prev.close < prev.open
            and curr.high >= prev.low
            and curr.low <= prev.high
        )

    @staticmethod
    def is_bearish_type3(curr: Bar, prev: Bar) -> bool:
        """Pine: isBearishVIType3() => (open < close[1] or open > close[1]) and close < open and close[1] > open[1] and low <= high[1] and high >= low[1]"""
        return (
            (curr.open < prev.close or curr.open > prev.close)
            and curr.close < curr.open
            and prev.close > prev.open
            and curr.low <= prev.high
            and curr.high >= prev.low
        )

    # ------------------------------------------------------------------------
    # Core Per-Bar Execution (Strict Pine Script Execution Sequence)
    # ------------------------------------------------------------------------

    def process_bar(self, curr: Bar) -> List[VIBOX]:
        """Execute one bar matching Pine Script's exact evaluation sequence."""
        new_boxes: List[VIBOX] = []
        classic_vi = self.config.vi_type == "Classic"
        advanced_vi = self.config.vi_type == "Advanced"

        if self.prev_bar is not None and self.config.vi_type != "None":
            prev = self.prev_bar

            # 1. CREATE BULLISH VI TYPE-1
            if (classic_vi or advanced_vi) and self.is_bullish_type1(curr, prev):
                self._seq_counter += 1
                b = VIBOX(
                    zone_id=f"VI_BULL_{self._seq_counter}",
                    direction="bullish",
                    vi_type="Type1",
                    created_bar=curr.bar_index,
                    created_time=curr.datetime,
                    top=float(curr.open),
                    bottom=float(prev.close),
                    left_bar=curr.bar_index - 1,
                    right_bar=curr.bar_index + 1,
                )
                self.bullish_boxes.append(b)
                self.all_created_boxes.append(b)
                new_boxes.append(b)

            # 2. CREATE BEARISH VI TYPE-1
            if (classic_vi or advanced_vi) and self.is_bearish_type1(curr, prev):
                self._seq_counter += 1
                b = VIBOX(
                    zone_id=f"VI_BEAR_{self._seq_counter}",
                    direction="bearish",
                    vi_type="Type1",
                    created_bar=curr.bar_index,
                    created_time=curr.datetime,
                    top=float(prev.close),
                    bottom=float(curr.open),
                    left_bar=curr.bar_index - 1,
                    right_bar=curr.bar_index + 1,
                )
                self.bearish_boxes.append(b)
                self.all_created_boxes.append(b)
                new_boxes.append(b)

            # 3. CREATE BULLISH VI TYPE-2
            if advanced_vi and self.is_bullish_type2(curr, prev):
                self._seq_counter += 1
                b = VIBOX(
                    zone_id=f"VI_BULL_{self._seq_counter}",
                    direction="bullish",
                    vi_type="Type2",
                    created_bar=curr.bar_index,
                    created_time=curr.datetime,
                    top=float(prev.close),
                    bottom=float(curr.open),
                    left_bar=curr.bar_index - 1,
                    right_bar=curr.bar_index + 1,
                )
                self.bullish_boxes.append(b)
                self.all_created_boxes.append(b)
                new_boxes.append(b)

            # 4. CREATE BEARISH VI TYPE-2
            if advanced_vi and self.is_bearish_type2(curr, prev):
                self._seq_counter += 1
                b = VIBOX(
                    zone_id=f"VI_BEAR_{self._seq_counter}",
                    direction="bearish",
                    vi_type="Type2",
                    created_bar=curr.bar_index,
                    created_time=curr.datetime,
                    top=float(curr.open),
                    bottom=float(prev.close),
                    left_bar=curr.bar_index - 1,
                    right_bar=curr.bar_index + 1,
                )
                self.bearish_boxes.append(b)
                self.all_created_boxes.append(b)
                new_boxes.append(b)

            # 5. CREATE BULLISH VI TYPE-3
            if advanced_vi and self.is_bullish_type3(curr, prev):
                self._seq_counter += 1
                top_v = max(curr.open, prev.close)
                bot_v = min(curr.open, prev.close)
                b = VIBOX(
                    zone_id=f"VI_BULL_{self._seq_counter}",
                    direction="bullish",
                    vi_type="Type3",
                    created_bar=curr.bar_index,
                    created_time=curr.datetime,
                    top=float(top_v),
                    bottom=float(bot_v),
                    left_bar=curr.bar_index - 1,
                    right_bar=curr.bar_index + 1,
                )
                self.bullish_boxes.append(b)
                self.all_created_boxes.append(b)
                new_boxes.append(b)

            # 6. CREATE BEARISH VI TYPE-3
            if advanced_vi and self.is_bearish_type3(curr, prev):
                self._seq_counter += 1
                top_v = min(curr.open, prev.close)
                bot_v = max(curr.open, prev.close)
                b = VIBOX(
                    zone_id=f"VI_BEAR_{self._seq_counter}",
                    direction="bearish",
                    vi_type="Type3",
                    created_bar=curr.bar_index,
                    created_time=curr.datetime,
                    top=float(top_v),
                    bottom=float(bot_v),
                    left_bar=curr.bar_index - 1,
                    right_bar=curr.bar_index + 1,
                )
                self.bearish_boxes.append(b)
                self.all_created_boxes.append(b)
                new_boxes.append(b)

            # 7. FIFO REMOVAL OF OLD BOXES
            while len(self.bullish_boxes) > self.config.max_vi_boxes:
                self.bullish_boxes.pop(0)

            while len(self.bearish_boxes) > self.config.max_vi_boxes:
                self.bearish_boxes.pop(0)

            # 8. BULLISH VI MANAGEMENT
            for box in reversed(self.bullish_boxes):
                already_mitigated = box.mitigated
                box_low = box.bottom
                box_high = box.top

                bullish_mitigation = False
                if self.config.vi_mitigation_type == "Engulf":
                    bullish_mitigation = curr.close < box_low
                elif self.config.vi_mitigation_type == "Mitigate":
                    bullish_mitigation = curr.low <= box_high

                if not already_mitigated and bullish_mitigation:
                    box.mitigated = True
                    box.status = "MITIGATED"
                    box.mitigation_type = self.config.vi_mitigation_type
                    box.mitigation_bar = curr.bar_index
                    box.mitigation_time = curr.datetime
                    box.highlighted = False

                if self.config.extend_all_vi:
                    box.right_bar = curr.bar_index + 1
                elif (
                    self.config.extend_unmitigated_vi
                    and not already_mitigated
                    and not bullish_mitigation
                ):
                    box.right_bar = curr.bar_index + 1

                is_now_mitigated = box.mitigated
                if self.config.highlight_box and not is_now_mitigated:
                    touched = (curr.low <= box_high) and (curr.close >= box_low)
                    box.highlighted = touched
                else:
                    box.highlighted = False

            # 9. BEARISH VI MANAGEMENT
            for box in reversed(self.bearish_boxes):
                already_mitigated = box.mitigated
                box_low = box.bottom
                box_high = box.top

                bearish_mitigation = False
                if self.config.vi_mitigation_type == "Engulf":
                    bearish_mitigation = curr.close > box_high
                elif self.config.vi_mitigation_type == "Mitigate":
                    bearish_mitigation = curr.high >= box_high

                if not already_mitigated and bearish_mitigation:
                    box.mitigated = True
                    box.status = "MITIGATED"
                    box.mitigation_type = self.config.vi_mitigation_type
                    box.mitigation_bar = curr.bar_index
                    box.mitigation_time = curr.datetime
                    box.highlighted = False

                if self.config.extend_all_vi:
                    box.right_bar = curr.bar_index + 1
                elif (
                    self.config.extend_unmitigated_vi
                    and not already_mitigated
                    and not bearish_mitigation
                ):
                    box.right_bar = curr.bar_index + 1

                is_now_mitigated = box.mitigated
                if self.config.highlight_box and not is_now_mitigated:
                    touched = (curr.high >= box_low) and (curr.close <= box_high)
                    box.highlighted = touched
                else:
                    box.highlighted = False

        self.prev_bar = curr
        self.current_bar_index = curr.bar_index
        return new_boxes

    # ------------------------------------------------------------------------
    # Public Batch & Stream Interfaces
    # ------------------------------------------------------------------------

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run complete historical DataFrame and return DataFrame of all detected zones."""
        self.reset()
        df_clean = df.copy()

        # Ensure column standard naming
        rename_map = {c: str(c).lower().strip() for c in df_clean.columns}
        df_clean.rename(columns=rename_map, inplace=True)

        if "datetime" not in df_clean.columns:
            df_clean["datetime"] = pd.date_range("2026-01-01", periods=len(df_clean), freq="15min")
        else:
            df_clean["datetime"] = pd.to_datetime(df_clean["datetime"])

        df_clean.sort_values("datetime", inplace=True)
        df_clean.reset_index(drop=True, inplace=True)

        for i, row in df_clean.iterrows():
            bar = Bar(
                bar_index=int(i),
                datetime=row["datetime"],
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]) if "volume" in row and pd.notna(row["volume"]) else None,
            )
            self.process_bar(bar)

        return pd.DataFrame([b.to_dict() for b in self.all_created_boxes])

    def get_active_boxes(self) -> List[VIBOX]:
        """Get all currently active unmitigated boxes in the window."""
        return [b for b in (self.bullish_boxes + self.bearish_boxes) if not b.mitigated]

    def get_all_boxes(self) -> List[VIBOX]:
        """Get all created historical boxes."""
        return list(self.all_created_boxes)
