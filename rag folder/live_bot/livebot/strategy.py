"""Strategy engine: the Section C2/C4/5.3 state machine.

Every method takes an explicit `now` so tests can drive time deterministically
and the runner can stay a thin orchestration loop.

State:
  signal   — {side: "BULL"|"BEAR"|None, status: NONE/PENDING/PENDING_ST/CONFIRMED}
  trigger  — armed 3-point trigger dict, or None
  position — open position dict, or None
"""

from __future__ import annotations

from datetime import datetime, timedelta

from .constants import (
    PENDING_ST_MAX_CANDLES,
    TP_FACTOR,
    SL_FACTOR,
    TRIGGER_DROP_POINTS,
    TRIGGER_EXPIRY_SECONDS,
)
from .ist import at_hm, EOD_SQUAREOFF_HM
from .strikes import NoValidSpread, select_base_hedge

# supertrend UP -> bullish -> passive put-credit spread; DOWN -> bearish ->
# directional spread (see constants.py mapping note).
ST_TO_SIDE = {"UP": "BULL", "DOWN": "BEAR"}
SIDE_TO_ST = {v: k for k, v in ST_TO_SIDE.items()}
OPPOSITE = {"BULL": "BEAR", "BEAR": "BULL"}


class StrategyEngine:
    def __init__(self, capital: float = 400_000.0, on_event=None) -> None:
        self.signal: dict = {"side": None, "status": "NONE", "since": None, "st_watch": 0}
        self.trigger: dict | None = None
        self.position: dict | None = None
        self.trade_history: list[dict] = []
        self.equity = float(capital)
        self.daily_pnl = 0.0
        self._emit = on_event or (lambda e: None)

    # ------------------------------------------------------------------ utils

    def confirmed_side(self) -> str | None:
        return self.signal["side"] if self.signal["status"] == "CONFIRMED" else None

    def _reset_signal(self, reason: str, now: datetime) -> None:
        self._emit({"type": "SIGNAL_RESET", "reason": reason, "at": now.isoformat()})
        self.signal = {"side": None, "status": "NONE", "since": None, "st_watch": 0}

    # ----------------------------------------------------------------- signal

    def on_2m_close(self, st_dir_10m: str | None, now: datetime) -> str | None:
        """Feed the latest completed-10M supertrend direction at a 2M close.

        Returns "CONFIRMED" when a fresh confirmation happens, else None.
        """
        side = ST_TO_SIDE.get(st_dir_10m) if st_dir_10m else None
        s = self.signal

        if s["side"] is None:
            if side:
                self.signal = {"side": side, "status": "PENDING", "since": now, "st_watch": 0}
                self._emit({"type": "SIGNAL_PENDING", "side": side, "at": now.isoformat()})
            return None

        opp = OPPOSITE[s["side"]]
        if s["status"] == "PENDING":
            if side == s["side"]:
                return self._confirm(now)
            if side == opp:
                s["status"] = "PENDING_ST"
                s["st_watch"] = 1
                self._emit({"type": "SIGNAL_PENDING_ST", "side": s["side"], "watch": 1, "at": now.isoformat()})
            return None

        if s["status"] == "PENDING_ST":
            if side == s["side"]:
                return self._confirm(now)
            if side == opp:
                s["st_watch"] += 1
                if s["st_watch"] >= PENDING_ST_MAX_CANDLES:
                    self._reset_signal("opposite supertrend through C1..C4", now)
                else:
                    self._emit({"type": "SIGNAL_PENDING_ST", "side": s["side"], "watch": s["st_watch"], "at": now.isoformat()})
            return None

        return None  # CONFIRMED and still tracked (may be consumed by exits)

    def consume_confirmed_signal(self) -> str | None:
        """Read and clear a CONFIRMED signal (used for opposite-signal exits)."""
        if self.signal["status"] != "CONFIRMED":
            return None
        side = self.signal["side"]
        self.signal = {"side": None, "status": "NONE", "since": None, "st_watch": 0}
        return side

    def _confirm(self, now: datetime) -> str:
        self.signal["status"] = "CONFIRMED"
        self.signal["confirmation_time"] = now
        self._emit({
            "type": "SIGNAL_CONFIRMED",
            "side": self.signal["side"],
            "confirmation_time": now.isoformat(),
        })
        return "CONFIRMED"

    # ---------------------------------------------------------------- trigger

    def arm_trigger(self, chain: list[dict], spot: float, now: datetime,
                    base_delta: float, hedge_delta: float) -> dict:
        """ARM the 3-point trigger at the same boundary as confirmation
        (no additional 2M wait): lock 0.35d base + 0.15d hedge, compute the
        target spread, and start the 3600s expiry."""
        side = self.signal["side"]
        base, hedge = select_base_hedge(chain, side, spot, base_delta, hedge_delta)
        initial = round(base["premium"] - hedge["premium"], 2)
        self.trigger = {
            "side": side,
            "base_strike": base["strike"],
            "hedge_strike": hedge["strike"],
            "base_right": base["right"],
            "initial_spread": initial,
            "target_spread": round(initial - TRIGGER_DROP_POINTS, 2),
            "armed_at": now,
            "expires_at": now + timedelta(seconds=TRIGGER_EXPIRY_SECONDS),
        }
        self._emit({
            "type": "TRIGGER_ARMED",
            "side": side,
            "base_strike": base["strike"],
            "hedge_strike": hedge["strike"],
            "initial_spread": initial,
            "target_spread": self.trigger["target_spread"],
            "expires_at": self.trigger["expires_at"].isoformat(),
            "at": now.isoformat(),
        })
        return self.trigger

    def poll_trigger(self, current_spread: float, now: datetime,
                     hawkes_blocks: bool) -> str | None:
        """Called on every spread poll while armed. Returns FIRED / EXPIRED /
        REJECTED_HAWKES, or None while still waiting."""
        t = self.trigger
        if t is None:
            return None
        if now >= t["expires_at"]:
            self.trigger = None
            self._emit({"type": "TRIGGER_EXPIRED", "at": now.isoformat()})
            return "EXPIRED"
        if current_spread <= t["target_spread"]:
            if hawkes_blocks:
                self.trigger = None
                self._reset_signal("15M Hawkes BLOCKED at trigger time", now)
                self._emit({"type": "TRIGGER_REJECTED_HAWKES", "at": now.isoformat()})
                return "REJECTED_HAWKES"
            self._emit({
                "type": "TRIGGER_FIRED",
                "spread": current_spread,
                "target": t["target_spread"],
                "at": now.isoformat(),
            })
            return "FIRED"
        return None

    def clear_trigger(self) -> None:
        self.trigger = None

    # --------------------------------------------------------------- position

    def open_position(self, plan: dict, qty: int, entry_spread: float,
                      now: datetime) -> dict:
        side = plan.get("side") or self.trigger["side"]
        kind = "PASSIVE" if side == "BULL" else "DIRECTIONAL"
        self.position = {
            "kind": kind,
            "side": side,
            "spread_type": plan["spread_type"],
            "short_strike": plan["short_strike"],
            "long_strike": plan["long_strike"],
            "qty": qty,
            "entry_spread": entry_spread,
            "opened_at": now,
        }
        self._emit({
            "type": "POSITION_OPENED",
            "kind": kind,
            "spread_type": plan["spread_type"],
            "short_strike": plan["short_strike"],
            "long_strike": plan["long_strike"],
            "qty": qty,
            "entry_spread": entry_spread,
            "at": now.isoformat(),
        })
        return self.position

    def manage_position(self, current_spread: float, now: datetime) -> dict | None:
        """Exit logic. PASSIVE: TP/SL on the spread value. DIRECTIONAL: only an
        opposite confirmed signal (fed via on_2m_close + consume_confirmed_signal)
        or the 15:15 IST square-off."""
        p = self.position
        if p is None:
            return None

        if p["kind"] == "PASSIVE":
            if current_spread <= p["entry_spread"] * TP_FACTOR:
                return self._close("TP", current_spread, now)
            if current_spread >= p["entry_spread"] * SL_FACTOR:
                return self._close("SL", current_spread, now)
            return None

        # DIRECTIONAL
        if now >= at_hm(now, EOD_SQUAREOFF_HM):
            return self._close("EOD_1515", current_spread, now)
        return None

    def close_on_opposite_signal(self, confirmed_side: str, current_spread: float,
                                 now: datetime) -> dict | None:
        """Directional exit #1: an opposite CONFIRMED signal closes the trade."""
        p = self.position
        if p is None or p["kind"] != "DIRECTIONAL":
            return None
        if confirmed_side == OPPOSITE[p["side"]]:
            return self._close("OPPOSITE_SIGNAL", current_spread, now)
        return None

    def _close(self, reason: str, exit_spread: float, now: datetime) -> dict:
        p = self.position
        # Both kinds are marked as spread value vs entry (credit spreads profit
        # as the spread compresses; the proxy is documented in the README).
        pnl_points = p["entry_spread"] - exit_spread
        pnl = round(pnl_points * p["qty"], 2)
        self.daily_pnl = round(self.daily_pnl + pnl, 2)
        self.equity = round(self.equity + pnl, 2)
        self.trade_history.append({"win": pnl > 0, "pnl": pnl, "reason": reason})
        event = {
            "type": "POSITION_CLOSED",
            "reason": reason,
            "exit_spread": exit_spread,
            "pnl": pnl,
            "daily_pnl": self.daily_pnl,
            "at": now.isoformat(),
        }
        self._emit(event)
        self.position = None
        return event

    # ------------------------------------------------------------------ state

    def snapshot(self, now: datetime) -> dict:
        return {
            "at": now.isoformat(),
            "signal": {k: (v.isoformat() if isinstance(v, datetime) else v)
                       for k, v in self.signal.items()},
            "trigger": ({"armed_at": t["armed_at"].isoformat(),
                         "expires_at": t["expires_at"].isoformat(),
                         **{k: v for k, v in t.items()
                            if k not in ("armed_at", "expires_at")}}
                        if (t := self.trigger) else None),
            "position": ({**p, "opened_at": p["opened_at"].isoformat()}
                         if (p := self.position) else None),
            "daily_pnl": self.daily_pnl,
            "equity": self.equity,
            "trades": len(self.trade_history),
        }


def spread_from_chain(chain: list[dict], short_strike, long_strike, right: str) -> float:
    """Live spread value for a locked pair (premiums from the latest chain)."""
    by_key = {(o["strike"], o["right"]): o.get("premium", 0.0) for o in chain}
    return round(by_key.get((short_strike, right), 0.0) - by_key.get((long_strike, right), 0.0), 2)
