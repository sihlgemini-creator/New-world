"""Transaction costs, slippage, and lot-size history."""
import bisect
from datetime import datetime


class CostModel:
    def __init__(self, cfg):
        self.c = cfg
        # Determine effective cost parameters based on cost_mode
        mode = getattr(cfg, "cost_mode", "zero_cost")
        if mode == "zero_cost":
            self.brokerage = 0.0
            self.stt_sell = 0.0
            self.exchange_txn = 0.0
            self.gst = 0.0
            self.sebi = 0.0
            self.stamp_duty = 0.0
            self.slippage_pct = 0.0
        elif mode == "realistic_cost":
            self.brokerage = 20.0
            self.stt_sell = 0.0625
            self.exchange_txn = 0.053
            self.gst = 18.0
            self.sebi = 10.0
            self.stamp_duty = 0.0001
            self.slippage_pct = 0.5
        elif mode == "custom_cost":
            self.brokerage = float(cfg.brokerage_per_order)
            self.stt_sell = float(cfg.stt_sell_pct)
            self.exchange_txn = float(cfg.exchange_txn_pct)
            self.gst = float(cfg.gst_pct)
            self.sebi = float(cfg.sebi_per_crore)
            self.stamp_duty = float(cfg.stamp_duty_buy_pct)
            self.slippage_pct = float(cfg.slippage_pct)
        else:
            raise ValueError(f"Unknown cost_mode: '{mode}'. Must be 'zero_cost', 'realistic_cost', or 'custom_cost'")

        items = sorted((datetime.strptime(d, "%Y-%m-%d").date(), q)
                       for d, q in cfg.lot_sizes.items())
        self._lot_dates = [d for d, _ in items]
        self._lot_vals = [q for _, q in items]

    def lot_size(self, on_date):
        """Units per lot. In 'fixed65' mode the configured fixed lot size is
        returned for every date (requested scenario, not historical sizing).
        In 'historical' mode the verified NSE schedule is used and an error is
        raised for dates before the verified range."""
        if self.c.lot_size_mode == "fixed65":
            return self.c.fixed_lot_size
        if on_date < self._lot_dates[0]:
            raise ValueError(
                f"No verified NIFTY lot size for {on_date} (schedule starts {self._lot_dates[0]})")
        i = bisect.bisect_right(self._lot_dates, on_date) - 1
        return self._lot_vals[max(i, 0)]

    def leg_costs(self, side, premium, qty, n_orders=1):
        """side: 'BUY' or 'SELL'. Returns dict of charge components in Rs."""
        if getattr(self.c, "cost_mode", "zero_cost") == "zero_cost":
            return {"brokerage": 0.0, "stt": 0.0, "exchange_txn": 0.0,
                    "gst": 0.0, "sebi": 0.0, "stamp_duty": 0.0, "total": 0.0}

        turnover = premium * qty
        brokerage = self.brokerage * n_orders
        stt = turnover * self.stt_sell / 100 if side == "SELL" else 0.0
        txn = turnover * self.exchange_txn / 100
        gst = (brokerage + txn) * self.gst / 100
        sebi = turnover * self.sebi / 1e7
        stamp = turnover * self.stamp_duty / 100 if side == "BUY" else 0.0
        total = brokerage + stt + txn + gst + sebi + stamp
        return {"brokerage": brokerage, "stt": stt, "exchange_txn": txn,
                "gst": gst, "sebi": sebi, "stamp_duty": stamp, "total": total}

    def slippage(self, side, premium):
        """Adverse slippage in Rs per unit."""
        if getattr(self.c, "cost_mode", "zero_cost") == "zero_cost":
            return 0.0
        return premium * self.slippage_pct / 100
