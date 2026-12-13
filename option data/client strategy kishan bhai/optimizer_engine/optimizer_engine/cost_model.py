"""Cost model per spec section 9. Implemented but ALL defaults are 0, so
results are GROSS P&L (user decision). Applied adversely on entry and exit.
"""
from dataclasses import dataclass


@dataclass
class CostModel:
    brokerage_per_trade_pct: float = 0.0
    slippage_pct: float = 0.0
    exchange_txn_pct: float = 0.0
    stt_pct: float = 0.0
    gst_pct: float = 0.0
    stamp_duty_pct: float = 0.0
    sebi_charges_flat: float = 0.0
    label: str = "gross"

    @classmethod
    def from_config(cls, cfg):
        c = cfg.get("cost_model", {})
        return cls(
            brokerage_per_trade_pct=c.get("brokerage_per_trade_pct", 0.0),
            slippage_pct=c.get("slippage_pct", 0.0),
            exchange_txn_pct=c.get("exchange_txn_pct", 0.0),
            stt_pct=c.get("stt_pct", 0.0),
            gst_pct=c.get("gst_pct", 0.0),
            stamp_duty_pct=c.get("stamp_duty_pct", 0.0),
            sebi_charges_flat=c.get("sebi_charges_flat", 0.0),
            label=c.get("label", "gross"),
        )

    def round_turn_cost_pct(self):
        """Total % drag on a round trip (both sides combined), excluding
        slippage which is applied in the simulator at fill prices."""
        rt = (self.brokerage_per_trade_pct * 2
              + self.exchange_txn_pct * 2
              + self.stt_pct + self.stamp_duty_pct)
        rt *= (1.0 + self.gst_pct / 100.0) if self.gst_pct else 1.0
        return rt
