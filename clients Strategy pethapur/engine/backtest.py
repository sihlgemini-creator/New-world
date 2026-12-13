"""Main backtest loop: positions, expiry management, P&L, signal audit."""
from dataclasses import dataclass, field

import pandas as pd

from .data_loader import load_st_file, merge_st, generate_signals
from .option_store import OptionStore
from .costs import CostModel


def symbol_for(expiry, strike, opt_type):
    exp = pd.Timestamp(expiry)
    return f"NIFTY{exp.strftime('%d%b%y').upper()}{int(strike)}{opt_type}.NFO"


@dataclass
class Leg:
    name: str
    opt_type: str            # CE / PE
    side: str                # BUY / SELL
    expiry: pd.Timestamp
    strike: float
    lots: int
    lot_size: int
    qty: int                 # units = lot_size * lots (fixed for the leg's life)
    entry_time: pd.Timestamp
    entry_premium: float     # candle open
    entry_dev: float
    entry_slippage: float
    entry_fill: float
    entry_costs: dict
    exit_time: pd.Timestamp = None
    exit_premium: float = None    # candle open
    exit_slippage: float = None
    exit_fill: float = None
    exit_costs: dict = None
    exit_reason: str = None
    mtm_price: float = None       # mark-to-market at backtest end (NOT a fill)
    last_quote_time: pd.Timestamp = None
    valuation_status: str = "VALUED"   # VALUED, STALE_QUOTE, MISSING_QUOTE, UNRESOLVED
    quote_age_days: float = None
    state: str = "OPEN"           # OPEN, EXIT_PENDING, CLOSED, UNRESOLVED_AT_END
    entry_candle_high: float = None
    entry_candle_low: float = None
    exit_candle_high: float = None
    exit_candle_low: float = None

    def __post_init__(self):
        if self.qty != self.lots * self.lot_size:
            raise ValueError(
                f"Leg {self.name} quantity {self.qty} != lots ({self.lots}) * lot_size ({self.lot_size})")

    @property
    def symbol(self):
        return symbol_for(self.expiry, self.strike, self.opt_type)

    @property
    def resolved(self):
        return self.exit_fill is not None

    def realized_pnl(self):
        if not self.resolved:
            return None
        return (self.entry_fill - self.exit_fill) * self.qty if self.side == "SELL" \
            else (self.exit_fill - self.entry_fill) * self.qty

    def net_realized_pnl(self):
        gross = self.realized_pnl()
        if gross is None:
            return None
        costs = (self.entry_costs["total"] if self.entry_costs else 0) + \
                (self.exit_costs["total"] if self.exit_costs else 0)
        return gross - costs

    def unrealized_pnl(self):
        if self.resolved or self.mtm_price is None:
            return None
        return (self.entry_fill - self.mtm_price) * self.qty if self.side == "SELL" \
            else (self.mtm_price - self.entry_fill) * self.qty


class Backtester:
    def __init__(self, cfg):
        self.cfg = cfg
        self.store = OptionStore(cfg.paths.cache_dir)
        self.costs = CostModel(cfg.costs)
        self.audit = {"missing_timestamps": [], "ohlc_mismatch": {}, "invalid_trend_rows": 0,
                      "duplicate_st_timestamps": [], "duplicate_option_rows": 0,
                      "conflicting_option_quotes": 0,
                      "skipped_structures": [], "invalid_signals": 0,
                      "expiry_forced_exits": 0, "unfilled_legs": 0, "exit_retries": 0,
                      "exit_attempts": [], "failed_exit_attempts": [], "skipped_reverse_entries": [],
                      "premium_deviations": [], "no_quote_exits": [], "unresolved_at_end": [],
                      "mtm_valuations": [], "lot_size_usage": {}}
        self.trades = []
        self.leg_rows = []
        self.signal_audit = []
        self._trade_id = 0
        self._vix = None
        self._sig_delay_left = 0

    def _vix_blocked(self, ts):
        """True when India VIX (last quote at/before ts) is inside the configured
        blocked entry band."""
        s = self.cfg.strategy
        if s.vix_csv is None or s.vix_block_min is None or s.vix_block_max is None:
            return False
        if self._vix is None:
            v = pd.read_csv(s.vix_csv, parse_dates=["date"]).sort_values("date")
            self._vix = v.set_index("date")["close"]
        sub = self._vix.loc[:ts]
        if not len(sub):
            return False
        px = float(sub.iloc[-1])
        return s.vix_block_min <= px <= s.vix_block_max

    # ---------- helpers ----------
    def _expiries(self, ts):
        exps = self.store.available_expiries(ts)
        today = ts.normalize()
        return [pd.Timestamp(e) for e in exps if pd.Timestamp(e) >= today]

    # ---------- structure building ----------
    def _select_legs(self, kind, exec_ts):
        if exec_ts.strftime("%H:%M") == "09:15":
            exec_ts = exec_ts.replace(hour=9, minute=20)
        s = self.cfg.strategy
        opt_type = "PE" if kind == "CONFIRM_GREEN" else "CE"
        exps = self._expiries(exec_ts)
        if len(exps) < 2:
            return None, f"need 2 expiries, found {len(exps)}"
        cur, nxt = exps[0], exps[1]
        specs = [("short", opt_type, "SELL", cur, s.short_target, s.short_lots),
                 ("hedge", opt_type, "BUY", cur, s.hedge_target, s.hedge_lots),
                 ("next_expiry", opt_type, "BUY", nxt, s.next_expiry_target, s.next_expiry_lots)]
        legs = []
        lot = self.costs.lot_size(exec_ts.date())   # raises if date unverifiable
        for name, ot, side, exp, target, lots in specs:
            row, dev = self.store.select(exec_ts, exp, ot, target, s.max_deviation)
            if row is None:
                return None, f"leg {name}: no {ot} exp={exp.date()} within {s.max_deviation} of target {target} (best dev={dev})"
            legs.append({"name": name, "opt_type": ot, "side": side, "expiry": exp,
                         "strike": float(row.strike), "lots": lots, "lot_size": lot,
                         "candle_open": float(row.open),
                         "candle_high": float(row.high) if "high" in row else float(row.open),
                         "candle_low": float(row.low) if "low" in row else float(row.open),
                         "dev": dev, "target": target})
            self.audit["premium_deviations"].append(
                {"time": str(exec_ts), "leg": name, "target": target,
                 "actual": float(row.open), "dev": dev, "lot_size": lot})
        return legs, None

    def _open_structure(self, kind, sig, exec_ts, audit_ctx=None):
        if exec_ts.strftime("%H:%M") == "09:15":
            exec_ts = exec_ts.replace(hour=9, minute=20)
        if self._vix_blocked(exec_ts):
            s = self.cfg.strategy
            reason = (f"VIX filter: VIX at entry inside blocked band "
                      f"[{s.vix_block_min}, {s.vix_block_max}]")
            self.audit["skipped_structures"].append({"time": str(exec_ts), "kind": kind, "reason": reason})
            if audit_ctx is not None:
                audit_ctx["reverse_status"] = "SKIPPED"
                self._audit_signal(sig, kind, None, None, reason, **audit_ctx)
            return None
        legs, reason = self._select_legs(kind, exec_ts)
        if legs is None:
            self.audit["skipped_structures"].append({"time": str(exec_ts), "kind": kind, "reason": reason})
            if audit_ctx is not None:
                audit_ctx["reverse_status"] = "SKIPPED"
                self._audit_signal(sig, kind, None, None, reason, **audit_ctx)
            return None
        self._trade_id += 1
        structure = {"trade_id": self._trade_id,
                     "direction": "PE" if kind == "CONFIRM_GREEN" else "CE",
                     "signal_time": sig["signal_time"], "exec_time": exec_ts,
                     "open_time": exec_ts, "dir_a": sig.get("dir_a"), "dir_b": sig.get("dir_b"),
                     "close_time": None, "state": "OPEN", "unresolved": False, "legs": []}
        for spec in legs:
            qty = spec["lots"] * spec["lot_size"]
            if self.cfg.costs.lot_size_mode == "fixed65":
                if spec["lot_size"] != 65:
                    raise ValueError(f"Fixed 65 scenario violation: leg {spec['name']} lot size is {spec['lot_size']}, expected 65")
                if qty != spec["lots"] * 65:
                    raise ValueError(f"Fixed 65 scenario violation: leg {spec['name']} qty {qty} != lots ({spec['lots']}) * 65")
            elif spec["lot_size"] != self.costs.lot_size(exec_ts.date()):
                raise ValueError(f"leg {spec['name']}: lot size {spec['lot_size']} overrides configured scenario")
            slip = self.costs.slippage(spec["side"], spec["candle_open"])
            fill = spec["candle_open"] - slip if spec["side"] == "SELL" else spec["candle_open"] + slip
            entry_costs = self.costs.leg_costs(spec["side"], fill, qty)
            structure["legs"].append(Leg(
                spec["name"], spec["opt_type"], spec["side"], spec["expiry"],
                spec["strike"], spec["lots"], spec["lot_size"], qty, exec_ts,
                spec["candle_open"], spec["dev"], slip, fill, entry_costs,
                entry_candle_high=spec.get("candle_high"),
                entry_candle_low=spec.get("candle_low"),
                state="OPEN"))
            self.audit["lot_size_usage"][spec["lot_size"]] = \
                self.audit["lot_size_usage"].get(spec["lot_size"], 0) + 1
        if audit_ctx is not None:
            audit_ctx.setdefault("reverse_status", "OPENED")
            self._audit_signal(sig, kind, structure, legs, None, **audit_ctx)
        return structure

    def _try_exit_legs(self, structure, ts, reason, retry=False):
        """Attempt to exit all unresolved legs at candle-open of ts (09:15 shifted to 09:20).
        Returns True when the structure is fully resolved."""
        if ts.strftime("%H:%M") == "09:15":
            ts = ts.replace(hour=9, minute=20)
        all_done = True
        for leg in structure["legs"]:
            if leg.resolved:
                continue
            px = self.store.price(ts, leg.expiry, leg.opt_type, leg.strike, field="open")
            px_h = self.store.price(ts, leg.expiry, leg.opt_type, leg.strike, field="high")
            px_l = self.store.price(ts, leg.expiry, leg.opt_type, leg.strike, field="low")
            self.audit.setdefault("exit_attempts", []).append(
                {"trade_id": structure["trade_id"], "leg": leg.name, "symbol": leg.symbol,
                 "time": str(ts), "reason": reason, "retry": retry,
                 "success": px is not None, "fill_price": px})
            if px is None:
                all_done = False
                leg.state = "EXIT_PENDING"
                self.audit["failed_exit_attempts"].append(
                    {"trade_id": structure["trade_id"], "leg": leg.name, "symbol": leg.symbol,
                     "time": str(ts), "reason": "NO_QUOTE", "retry": retry})
                continue
            side = "BUY" if leg.side == "SELL" else "SELL"
            slip = self.costs.slippage(side, px)
            fill = px + slip if side == "BUY" else px - slip
            leg.exit_time = ts
            leg.exit_premium = px
            leg.exit_candle_high = px_h if px_h is not None else px
            leg.exit_candle_low = px_l if px_l is not None else px
            leg.exit_slippage = slip
            leg.exit_fill = fill
            leg.exit_costs = self.costs.leg_costs(side, fill, leg.qty)
            leg.exit_reason = reason
            leg.state = "CLOSED"
        return all_done

    def _close_structure_at_close(self, structure, ts, reason):
        """Close all unresolved legs at the given candle's CLOSE price (close-based
        TP/SL exit: detection and fill both happen on the same candle close)."""
        all_done = True
        for leg in structure["legs"]:
            if leg.resolved:
                continue
            px = self.store.price(ts, leg.expiry, leg.opt_type, leg.strike, field="close")
            if px is None:
                all_done = False
                leg.state = "EXIT_PENDING"
                self.audit["failed_exit_attempts"].append(
                    {"trade_id": structure["trade_id"], "leg": leg.name, "symbol": leg.symbol,
                     "time": str(ts), "reason": "NO_QUOTE_CLOSE", "retry": False})
                continue
            side = "BUY" if leg.side == "SELL" else "SELL"
            slip = self.costs.slippage(side, px)
            fill = px + slip if side == "BUY" else px - slip
            leg.exit_time = ts
            leg.exit_premium = px
            leg.exit_slippage = slip
            leg.exit_fill = fill
            leg.exit_costs = self.costs.leg_costs(side, fill, leg.qty)
            leg.exit_reason = reason
            leg.state = "CLOSED"
        if all_done:
            structure["state"] = "CLOSED"
            structure["unresolved"] = False
            structure["close_time"] = ts
            self._record(structure)
        else:
            structure["state"] = "EXIT_PENDING"
            structure["unresolved"] = True
        return all_done

    def _leg_tp_sl_hit(self, structure, ts):
        """Check the configured leg's candle CLOSE at ts against TP/SL levels.
        SELL leg: TP below entry, SL above. BUY leg: TP above entry, SL below.
        Returns exit reason string ('<LEG>_TP'/'<LEG>_SL') or None."""
        leg_name = self.cfg.strategy.tp_sl_leg
        if leg_name is None:
            return None
        tp = self.cfg.strategy.leg_tp_pct
        sl = self.cfg.strategy.leg_sl_pct
        if tp is None and sl is None:
            return None
        leg = next((l for l in structure["legs"] if l.name == leg_name), None)
        if leg is None or leg.resolved:
            return None
        close_px = self.store.price(ts, leg.expiry, leg.opt_type, leg.strike, field="close")
        if close_px is None:
            return None
        e = leg.entry_fill
        if leg.side == "SELL":
            if sl is not None and close_px >= e * (1.0 + sl):
                return f"{leg_name.upper()}_SL"
            if tp is not None and close_px <= e * (1.0 - tp):
                return f"{leg_name.upper()}_TP"
        else:
            if sl is not None and close_px <= e * (1.0 - sl):
                return f"{leg_name.upper()}_SL"
            if tp is not None and close_px >= e * (1.0 + tp):
                return f"{leg_name.upper()}_TP"
        return None

    def _close_structure(self, structure, exit_ts, reason, retry=False):
        if exit_ts.strftime("%H:%M") == "09:15":
            exit_ts = exit_ts.replace(hour=9, minute=20)
        done = self._try_exit_legs(structure, exit_ts, reason, retry=retry)
        if done:
            structure["state"] = "CLOSED"
            structure["unresolved"] = False
            structure["close_time"] = exit_ts
            self._record(structure)
        else:
            structure["state"] = "EXIT_PENDING"
            structure["unresolved"] = True
        return done

    def _record(self, structure):
        realized_gross = charges = unrealized = 0.0
        rows = []
        for leg in structure["legs"]:
            pnl = leg.realized_pnl()
            unrl = leg.unrealized_pnl()
            costs = (leg.entry_costs["total"] if leg.entry_costs else 0) \
                  + (leg.exit_costs["total"] if leg.exit_costs else 0)
            realized_gross += pnl if pnl is not None else 0
            unrealized += unrl if unrl is not None else 0
            charges += costs
            net_leg = (pnl - costs) if pnl is not None else None
            rows.append({"trade_id": structure["trade_id"], "leg": leg.name, "symbol": leg.symbol,
                         "opt_type": leg.opt_type, "side": leg.side, "expiry": pd.Timestamp(leg.expiry),
                         "strike": leg.strike, "lots": leg.lots, "lot_size": leg.lot_size,
                         "qty": leg.qty,
                         "entry_time": leg.entry_time, "entry_candle_open": leg.entry_premium,
                         "entry_candle_high": getattr(leg, "entry_candle_high", None),
                         "entry_candle_low": getattr(leg, "entry_candle_low", None),
                         "entry_slippage": leg.entry_slippage, "entry_fill": leg.entry_fill,
                         "exit_time": leg.exit_time, "exit_candle_open": leg.exit_premium,
                         "exit_candle_high": getattr(leg, "exit_candle_high", None),
                         "exit_candle_low": getattr(leg, "exit_candle_low", None),
                         "exit_slippage": leg.exit_slippage, "exit_fill": leg.exit_fill,
                         "entry_deviation": leg.entry_dev, "exit_reason": leg.exit_reason,
                         "mtm_price": leg.mtm_price, "mtm_time": leg.last_quote_time,
                         "valuation_status": getattr(leg, "valuation_status", "VALUED" if leg.resolved else "UNRESOLVED"),
                         "quote_age_days": getattr(leg, "quote_age_days", None),
                         "entry_costs": leg.entry_costs["total"] if leg.entry_costs else None,
                         "exit_costs": leg.exit_costs["total"] if leg.exit_costs else None,
                         "gross_realized_pnl": pnl, "net_realized_pnl": net_leg,
                         "realized_leg_pnl": pnl, "unrealized_leg_pnl": unrl,
                         "state": getattr(leg, "state", "CLOSED" if leg.resolved else "OPEN"),
                         "open": not leg.resolved})
        net = realized_gross - charges
        reasons = {r["exit_reason"] for r in rows if r["exit_reason"]}
        struct_state = structure.get("state")
        if not struct_state:
            struct_state = "CLOSED" if structure.get("close_time") is not None else "UNRESOLVED_AT_END"
        status = "COMPLETED" if structure.get("close_time") is not None else "UNRESOLVED"
        
        # Underlying NIFTY High and Low tracking across trade holding period
        underlying_entry_high = underlying_entry_low = underlying_exit_high = underlying_exit_low = None
        underlying_trade_high = underlying_trade_low = None
        if hasattr(self, "merged_df") and self.merged_df is not None:
            m_df = self.merged_df
            op_time = structure.get("open_time", structure.get("exec_time"))
            cl_time = structure.get("close_time")
            if op_time is not None:
                en_bar = m_df[m_df.time == op_time]
                if len(en_bar):
                    underlying_entry_high = float(en_bar.iloc[0]["high"]) if "high" in en_bar.columns else float(en_bar.iloc[0]["open"])
                    underlying_entry_low = float(en_bar.iloc[0]["low"]) if "low" in en_bar.columns else float(en_bar.iloc[0]["open"])
                if cl_time is not None:
                    ex_bar = m_df[m_df.time == cl_time]
                    if len(ex_bar):
                        underlying_exit_high = float(ex_bar.iloc[0]["high"]) if "high" in ex_bar.columns else float(ex_bar.iloc[0]["open"])
                        underlying_exit_low = float(ex_bar.iloc[0]["low"]) if "low" in ex_bar.columns else float(ex_bar.iloc[0]["open"])
                    t_span = m_df[(m_df.time >= op_time) & (m_df.time <= cl_time)]
                    if len(t_span):
                        underlying_trade_high = float(t_span["high"].max()) if "high" in t_span.columns else float(t_span["open"].max())
                        underlying_trade_low = float(t_span["low"].min()) if "low" in t_span.columns else float(t_span["open"].min())

        self.trades.append({"trade_id": structure["trade_id"], "direction": structure["direction"],
                            "signal_time": structure.get("signal_time"), "exec_time": structure.get("exec_time"),
                            "entry_time": structure.get("open_time", structure.get("exec_time")), "exit_time": structure.get("close_time"),
                            "underlying_entry_high": underlying_entry_high, "underlying_entry_low": underlying_entry_low,
                            "underlying_exit_high": underlying_exit_high, "underlying_exit_low": underlying_exit_low,
                            "underlying_trade_high": underlying_trade_high, "underlying_trade_low": underlying_trade_low,
                            "dir_a": structure.get("dir_a"), "dir_b": structure.get("dir_b"),
                            "realized_gross_pnl": realized_gross, "charges": charges,
                            "realized_net_pnl": net, "unrealized_pnl": unrealized,
                            "exit_reason": "/".join(sorted(reasons)),
                            "n_legs_open": sum(r["open"] for r in rows),
                            "status": status,
                            "state": struct_state})
        self.leg_rows.extend(rows)

    # ---------- signal audit ----------
    def _audit_signal(self, sig, kind, structure, legs, skip_reason,
                      prev_structure=None, exit_status=None, reverse_status=None,
                      exit_detail=None):
        def fmt(legname):
            if not legs:
                return None
            spec = next(l for l in legs if l["name"] == legname)
            return {"symbol": symbol_for(spec["expiry"], spec["strike"], spec["opt_type"]),
                    "expiry": str(spec["expiry"].date()), "strike": spec["strike"],
                    "target": spec["target"], "candle_open": spec["candle_open"],
                    "candle_high": spec.get("candle_high"), "candle_low": spec.get("candle_low"),
                    "lot_size": spec["lot_size"], "lots": spec["lots"]}
        self.signal_audit.append({
            "signal_time": sig["signal_time"], "signal_known_time": sig["signal_known_time"],
            "signal_candle_high": sig.get("signal_candle_high"), "signal_candle_low": sig.get("signal_candle_low"),
            "signal_candle_close": sig.get("signal_candle_close"),
            "st_a_before": "GREEN" if sig.get("prev_dir_a") == 1 else ("RED" if sig.get("prev_dir_a") == -1 else "MIXED"),
            "st_a_after": "GREEN" if sig.get("dir_a") == 1 else "RED",
            "st_b_before": "GREEN" if sig.get("prev_dir_b") == 1 else ("RED" if sig.get("prev_dir_b") == -1 else "MIXED"),
            "st_b_after": "GREEN" if sig.get("dir_b") == 1 else "RED",
            "confirmed_direction": "GREEN" if kind == "CONFIRM_GREEN" else "RED",
            "signal_type": kind,
            "exec_time": sig["exec_time"], "exec_candle_open": sig.get("exec_candle_open"),
            "exec_candle_high": sig.get("exec_candle_high"), "exec_candle_low": sig.get("exec_candle_low"),
            "exec_candle_close": sig.get("exec_candle_close"),
            "prev_structure": prev_structure, "exit_status": exit_status,
            "exit_detail": exit_detail, "reverse_status": reverse_status,
            "short": fmt("short"), "hedge": fmt("hedge"), "next_expiry": fmt("next_expiry"),
            "trade_id": structure["trade_id"] if structure else None,
            "skip_reason": skip_reason})

    # ---------- main loop ----------
    def run(self, start=None, end=None):
        cfg = self.cfg
        audit = self.audit
        a = load_st_file(cfg.paths.st_a, audit)
        b = load_st_file(cfg.paths.st_b, audit)
        merged = merge_st(a, b, audit)
        self.merged_df = merged
        # truncate only at the end; KEEP pre-start history so the joint state at
        # the start date is correct, then filter executions to [start, end].
        if end:
            end_dt = pd.Timestamp(end)
            if end_dt.time() == pd.Timestamp("00:00:00").time():
                end_ts = end_dt + pd.Timedelta(days=1)   # inclusive full end date
            else:
                end_ts = end_dt + pd.Timedelta(seconds=1)
            merged = merged[merged.time < end_ts].reset_index(drop=True)
        else:
            end_ts = merged.time.iloc[-1] + pd.Timedelta(seconds=1)
        sigs = generate_signals(merged, audit,
                                candle_minutes=cfg.strategy.candle_minutes).dropna(subset=["exec_time"])
        if start:
            sigs = sigs[sigs.exec_time >= pd.Timestamp(start)]
        sigs = sigs[sigs.exec_time < end_ts]
        sim_bars = merged.time.apply(lambda t: t.replace(hour=9, minute=20) if t.strftime("%H:%M") == "09:15" else t)
        if start:
            sim_bars = sim_bars[sim_bars >= pd.Timestamp(start)]
        sim_bars = sim_bars.reset_index(drop=True)
        self.trading_days = sorted(set(sim_bars.dt.normalize()))
        sig_by_ts = {}
        for _, r in sigs.iterrows():
            sig_by_ts.setdefault(r.exec_time, []).append(r)
        expiry_bar = cfg.strategy.expiry_exit_time
        last_bar = merged.time.iloc[-1]

        # fine-grained TP/SL monitoring bars (option-data closes between 30-min bars)
        mon_ts = []
        if cfg.strategy.monitor_minutes < cfg.strategy.candle_minutes:
            for y in range(merged.time.iloc[0].year, merged.time.iloc[-1].year + 1):
                df_y = self.store._year(y)
                if df_y is not None:
                    mon_ts.extend(pd.DatetimeIndex(df_y["dt"].unique()))
            mon_ts = sorted(set(mon_ts))
        import bisect
        last_bar_ts = None

        open_struct = None
        for ts in sim_bars:
            # 0.1 fine-grained TP/SL monitoring: check option closes between bars
            if open_struct is not None and mon_ts \
                    and not open_struct.get("unresolved") \
                    and open_struct.get("state") != "EXIT_PENDING":
                lo = bisect.bisect_right(mon_ts, last_bar_ts) if last_bar_ts is not None else 0
                hi = bisect.bisect_right(mon_ts, ts)
                entry_ts = open_struct.get("open_time", open_struct.get("exec_time"))
                for k in range(lo, hi):
                    mts = mon_ts[k]
                    if mts <= entry_ts:
                        continue
                    hit = self._leg_tp_sl_hit(open_struct, mts)
                    if hit is not None:
                        if self._close_structure_at_close(open_struct, mts, hit):
                            open_struct = None
                        else:
                            open_struct["unresolved"] = True
                            open_struct["state"] = "EXIT_PENDING"
                        break
            last_bar_ts = ts
            # 0. retry unresolved legs of a partially closed structure
            if open_struct is not None and (open_struct.get("unresolved") or open_struct.get("state") == "EXIT_PENDING"):
                # Check if any unresolved leg has passed its expiry date (contract life ended, cannot trade post-expiry)
                has_expired_legs = any(not leg.resolved and ts.normalize() > pd.Timestamp(leg.expiry).normalize()
                                       for leg in open_struct["legs"])
                if has_expired_legs:
                    open_struct["state"] = "UNRESOLVED_AT_END"
                    open_struct["unresolved"] = False
                    open_struct["close_time"] = None
                    for leg in open_struct["legs"]:
                        if not leg.resolved:
                            leg.state = "UNRESOLVED_AT_END"
                            mtm, mtm_ts, age_days, val_status = self._last_quote_before(leg, ts)
                            leg.mtm_price = mtm
                            leg.last_quote_time = mtm_ts
                            leg.valuation_status = val_status
                            leg.quote_age_days = age_days
                            audit["mtm_valuations"].append(
                                {"trade_id": open_struct["trade_id"], "leg": leg.name, "symbol": leg.symbol,
                                 "mtm_price": mtm, "mtm_time": str(mtm_ts) if mtm_ts is not None else None,
                                 "quote_age_days": age_days, "valuation_status": val_status,
                                 "reason": "EXPIRED_UNRESOLVED"})
                    self._record(open_struct)
                    open_struct = None
                else:
                    self.audit["exit_retries"] += 1
                    if self._try_exit_legs(open_struct, ts, "RETRY", retry=True):
                        open_struct["unresolved"] = False
                        open_struct["state"] = "CLOSED"
                        open_struct["close_time"] = ts
                        self._record(open_struct)
                        open_struct = None
                    else:
                        continue   # no new entries while exposure unresolved
            # 0.5 close-based short-leg TP/SL check (whole structure exits at this candle's close)
            if open_struct is not None and not open_struct.get("unresolved") \
                    and open_struct.get("state") != "EXIT_PENDING":
                hit = self._leg_tp_sl_hit(open_struct, ts)
                if hit is not None:
                    if self._close_structure_at_close(open_struct, ts, hit):
                        open_struct = None
                    else:
                        open_struct["unresolved"] = True
                        open_struct["state"] = "EXIT_PENDING"
                        continue
            # 1. expiry-day forced exit (structure with a leg expiring today)
            if open_struct is not None and ts.strftime("%H:%M") == expiry_bar:
                if any(not leg.resolved and pd.Timestamp(leg.expiry).normalize() == ts.normalize()
                       for leg in open_struct["legs"]):
                    audit["expiry_forced_exits"] += 1
                    if self._close_structure(open_struct, ts, "EXPIRY_DAY"):
                        open_struct = None
                    else:
                        open_struct["unresolved"] = True
                        open_struct["state"] = "EXIT_PENDING"
                        continue
            # 2. signals executing at this candle open
            for sig in sig_by_ts.get(ts, []):
                opposite = {"CONFIRM_GREEN": "CE", "CONFIRM_RED": "PE"}[sig.kind]
                same = {"CONFIRM_GREEN": "PE", "CONFIRM_RED": "CE"}[sig.kind]
                prev_desc = None
                if open_struct is not None:
                    prev_desc = f"{open_struct['direction']}#{open_struct['trade_id']}"
                delay = self.cfg.strategy.signal_reentry_delay
                if open_struct is not None and open_struct["direction"] == opposite:
                    # exit existing structure first
                    done = self._close_structure(open_struct, ts, "SIGNAL")
                    exit_status = "EXIT_FILLED" if done else "EXIT_UNRESOLVED"
                    exit_detail = {"time": str(ts),
                                   "legs_resolved": sum(l.resolved for l in open_struct["legs"]),
                                   "legs_total": len(open_struct["legs"])}
                    if not done:
                        open_struct["unresolved"] = True
                        open_struct["state"] = "EXIT_PENDING"
                        # block reverse entry while exposure unresolved
                        audit["skipped_reverse_entries"].append(
                            {"time": str(ts), "signal": sig.kind,
                             "trade_id": open_struct["trade_id"],
                             "reason": "prior structure unresolved (missing exit quotes)"})
                        self._audit_signal(sig, kind=sig.kind, structure=None, legs=None,
                                           skip_reason=None, prev_structure=prev_desc,
                                           exit_status=exit_status, exit_detail=exit_detail,
                                           reverse_status="BLOCKED_UNRESOLVED")
                        continue
                    old = open_struct
                    open_struct = None
                    if delay > 0 and done:
                        # signal-exit re-entry delay: skip this immediate reverse entry
                        # (delay=1 -> only this entry; delay=N -> also skip N-1 later signals)
                        self._sig_delay_left = delay - 1
                        audit.setdefault("delayed_signal_entries", []).append(
                            {"time": str(ts), "signal": sig.kind,
                             "reason": f"SIGNAL exit re-entry delay ({delay})"})
                        self._audit_signal(sig, kind=sig.kind, structure=None, legs=None,
                                           skip_reason=None, prev_structure=prev_desc,
                                           exit_status=exit_status, exit_detail=exit_detail,
                                           reverse_status="DELAYED")
                        continue
                    # reverse entry at the same eligible execution time
                    ctx = {"prev_structure": prev_desc, "exit_status": exit_status,
                           "exit_detail": exit_detail}
                    open_struct = self._open_structure(sig.kind, sig, ts, audit_ctx=ctx)
                    ctx["reverse_status"] = "OPENED" if open_struct else "SKIPPED"
                    continue
                if open_struct is not None and open_struct["direction"] == same:
                    audit["invalid_signals"] += 1   # duplicate same-side confirmation
                    continue
                # flat: fresh entry (consume signal re-entry delay if pending)
                if self._sig_delay_left > 0:
                    self._sig_delay_left -= 1
                    audit.setdefault("delayed_signal_entries", []).append(
                        {"time": str(ts), "signal": sig.kind,
                         "reason": "re-entry delay pending"})
                    self._audit_signal(sig, kind=sig.kind, structure=None, legs=None,
                                       skip_reason=None, prev_structure=prev_desc,
                                       exit_status="NO_POSITION", exit_detail=None,
                                       reverse_status="DELAYED")
                    continue
                ctx = {"prev_structure": prev_desc, "exit_status": "NO_POSITION",
                       "exit_detail": None}
                open_struct = self._open_structure(sig.kind, sig, ts, audit_ctx=ctx)
        # 3. end of data: never abandon exposure; mark-to-market, don't invent exit fill
        if open_struct is not None:
            open_struct["state"] = "UNRESOLVED_AT_END"
            open_struct["close_time"] = None
            for leg in open_struct["legs"]:
                if not leg.resolved:
                    leg.state = "UNRESOLVED_AT_END"
                    mtm, mtm_ts, age_days, val_status = self._last_quote_before(leg, last_bar)
                    leg.mtm_price = mtm
                    leg.last_quote_time = mtm_ts
                    leg.valuation_status = val_status
                    leg.quote_age_days = age_days
                    audit["mtm_valuations"].append(
                        {"trade_id": open_struct["trade_id"], "leg": leg.name, "symbol": leg.symbol,
                         "mtm_price": mtm, "mtm_time": str(mtm_ts) if mtm_ts is not None else None,
                         "quote_age_days": age_days, "valuation_status": val_status,
                         "reason": "END_OF_DATA"})
            self._record(open_struct)
            open_struct = None
        audit["duplicate_option_rows"] = int(sum(self.store._dups.values()))
        audit["conflicting_option_quotes"] = int(sum(self.store._conflicts.values()))
        for t in self.trades:
            if t["n_legs_open"] > 0:
                audit["unresolved_at_end"].append(
                    {"trade_id": t["trade_id"], "direction": t["direction"],
                     "entry_time": str(t["entry_time"]), "n_legs_open": t["n_legs_open"],
                     "unrealized_pnl": t["unrealized_pnl"]})
        return (pd.DataFrame(self.trades), pd.DataFrame(self.leg_rows), self.audit,
                pd.DataFrame(self.signal_audit))

    def _last_quote_before(self, leg, ts):
        """Most recent candle close price at or before ts (for MTM only).
        Returns (price, quote_ts, age_days, valuation_status)."""
        for year in (ts.year, ts.year - 1):
            df = self.store._year(year)
            if df is None:
                continue
            row = self.store.last_quote_before(ts, leg.expiry, leg.opt_type, leg.strike) \
                if year == ts.year else \
                self.store.last_quote_before(pd.Timestamp(year, 12, 31, 23, 59),
                                             leg.expiry, leg.opt_type, leg.strike)
            if row is not None:
                quote_ts = pd.Timestamp(row["dt"])
                age_days = max(0.0, (ts - quote_ts).total_seconds() / 86400.0)
                status = "VALUED" if age_days <= 1.0 else "STALE_QUOTE"
                return float(row["close"]), quote_ts, age_days, status
        return None, None, None, "MISSING_QUOTE"
