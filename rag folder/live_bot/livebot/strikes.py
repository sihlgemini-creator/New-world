"""Section 5.3 strike selection and rolling Kelly position sizing."""

from __future__ import annotations

from .constants import (
    DEFAULT_PAYOFF,
    DEFAULT_WIN_RATE,
    HEDGE_DISTANCE,
    HEDGE_DISTANCE_WIDE,
    KELLY_CAP,
    LOT_SIZE,
    SHORT_PREMIUM_TARGET,
    SL_FACTOR,
    SPREAD_BAND,
)


class NoValidSpread(Exception):
    """Raised when the option chain yields no spread inside the rules."""


def _side_options(chain: list[dict], side: str) -> list[dict]:
    right = "PE" if side == "BULL" else "CE"
    opts = [o for o in chain if o.get("right") == right]
    return sorted(opts, key=lambda o: o["strike"])


def select_base_hedge(chain: list[dict], side: str, spot: float,
                      base_delta: float, hedge_delta: float) -> tuple[dict, dict]:
    """Pick the 0.35d base and 0.15d hedge that arm the 3-point trigger."""
    opts = _side_options(chain, side)

    def _dist(o, target):
        return abs(abs(o.get("delta", 0.5)) - target)

    base = min(opts, key=lambda o: _dist(o, base_delta))
    hedge = min(
        (o for o in opts if o["strike"] != base["strike"]),
        key=lambda o: _dist(o, hedge_delta),
        default=None,
    )
    if hedge is None:
        raise NoValidSpread("chain too small to pair base+hedge")
    return base, hedge


def section_53_select(chain: list[dict], side: str,
                      spot: float | None = None) -> dict:
    """Section 5.3: ~85-premium short leg, 200/250-point hedge distance,
    spread value inside the 37-45 band (above 45 -> shift short one strike
    further OTM; below 37 -> widen hedge distance to 250).
    """
    opts = _side_options(chain, side)
    if len(opts) < 3:
        raise NoValidSpread("not enough strikes on the %s side" % side)

    # Short leg: premium closest to 85 on the correct side.
    idx = min(range(len(opts)), key=lambda i: abs(opts[i].get("premium", 0.0) - SHORT_PREMIUM_TARGET))

    def _plan(i: int, distance: int) -> dict:
        short = opts[i]
        if side == "BULL":  # PE credit spread: long leg further OTM (lower strike)
            long = min(opts, key=lambda o: abs(o["strike"] - (short["strike"] - distance)))
        else:               # CE credit spread: long leg further OTM (higher strike)
            long = min(opts, key=lambda o: abs(o["strike"] - (short["strike"] + distance)))
        if long["strike"] == short["strike"]:
            raise NoValidSpread("long leg collided with short strike")
        return {
            "spread_type": "PUT_CREDIT_SPREAD" if side == "BULL" else "CALL_CREDIT_SPREAD",
            "short_strike": short["strike"],
            "long_strike": long["strike"],
            "short_premium": short.get("premium", 0.0),
            "long_premium": long.get("premium", 0.0),
            "spread_value": round(short.get("premium", 0.0) - long.get("premium", 0.0), 2),
        }

    lo, hi = SPREAD_BAND
    for _ in range(len(opts)):  # bounded: keep shifting short if spread too rich
        plan = _plan(idx, HEDGE_DISTANCE)
        if plan["spread_value"] <= hi:
            break
        # spread above 45 -> one strike further OTM
        idx = idx - 1 if side == "BULL" else idx + 1
        if not (0 <= idx < len(opts)):
            raise NoValidSpread("no strike keeps spread value <= %g" % hi)
    else:
        raise NoValidSpread("exhausted chain while compressing spread value")

    if plan["spread_value"] < lo:
        # spread below 37 -> widen the long-leg distance to 250 points
        plan = _plan(idx, HEDGE_DISTANCE_WIDE)

    if not (lo <= plan["spread_value"] <= hi):
        raise NoValidSpread(
            "spread value %.2f outside band %g-%g" % (plan["spread_value"], lo, hi)
        )
    return plan


def kelly_fraction(history: list[dict]) -> float:
    """Rolling Kelly f* = W - (1-W)/R, floored at 0 and capped at KELLY_CAP."""
    if not history:
        f = DEFAULT_WIN_RATE - (1 - DEFAULT_WIN_RATE) / DEFAULT_PAYOFF
    else:
        wins = [t for t in history if t.get("win")]
        losses = [t for t in history if not t.get("win")]
        w = len(wins) / len(history)
        avg_win = sum(t["pnl"] for t in wins) / len(wins) if wins else 0.0
        avg_loss = abs(sum(t["pnl"] for t in losses) / len(losses)) if losses else 0.0
        r = (avg_win / avg_loss) if avg_loss > 0 else DEFAULT_PAYOFF
        f = w - (1 - w) / max(r, 1e-9)
    return max(0.0, min(f, KELLY_CAP))


def position_qty(equity: float, entry_spread: float, history: list[dict],
                 sl_points: float | None = None) -> int:
    """Risk-based quantity: risk_budget / stop distance, in whole lots."""
    risk_budget = equity * kelly_fraction(history)
    sl_dist = sl_points if sl_points is not None else entry_spread * (SL_FACTOR - 1.0)
    units = int(risk_budget / max(sl_dist, 0.05))
    lots = max(1, units // LOT_SIZE)
    return lots * LOT_SIZE
