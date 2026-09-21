"""S3/S4: build the credit-spread legs and wait for spread compression."""

from __future__ import annotations

from datetime import timedelta

from .. import runtime
from ..constants import (
    SHORT_LEG_MAX_PREMIUM,
    SPREAD_COMPRESSION_MAX_WAIT_MINUTES,
    SPREAD_COMPRESSION_TARGET_POINTS,
    SPREAD_VALUE_MAX,
    SPREAD_VALUE_MIN,
    STRIKE_GAP_FALLBACK_POINTS,
    STRIKE_GAP_INITIAL_POINTS,
)
from ..llm import make_rationale
from . import now_ist, now_ist_iso, parse_ts

_STRIKE_STEP = 50


def _pick_short(chain, side):
    right = "PE" if side == "BUY" else "CE"
    target_delta = 0.50 if side == "BUY" else -0.50
    candidates = [
        o for o in chain if o["right"] == right and o["premium"] <= SHORT_LEG_MAX_PREMIUM
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda o: abs(o["delta"] - target_delta))


def _pick_long(chain, side, short_strike, gap_points):
    right = "PE" if side == "BUY" else "CE"
    # BUY (put spread): long leg sits BELOW the short strike.
    # SELL (call spread): long leg sits ABOVE the short strike.
    offset = -gap_points if side == "BUY" else gap_points
    long_strike = short_strike + offset
    for o in chain:
        if o["right"] == right and o["strike"] == long_strike:
            return o
    return None


def _select_legs(chain, side):
    """Apply S4: pick short, then fit the long leg into the 37-45 spread band."""
    gap = STRIKE_GAP_INITIAL_POINTS
    short = _pick_short(chain, side)
    if short is None:
        return None
    long = _pick_long(chain, side, short["strike"], gap)
    if long is None:
        return None
    spread_value = round(short["premium"] - long["premium"], 2)

    if spread_value > SPREAD_VALUE_MAX:
        # Move ONE strike lower (one 50-point step) and recheck.
        short2 = _pick_short(
            [o for o in chain if o["right"] == short["right"] and o["strike"] == short["strike"] - _STRIKE_STEP]
            or [],
            side,
        )
        if short2 is not None:
            long2 = _pick_long(chain, side, short2["strike"], gap)
            if long2 is not None:
                sv2 = round(short2["premium"] - long2["premium"], 2)
                if SPREAD_VALUE_MIN <= sv2 <= SPREAD_VALUE_MAX:
                    short, long, spread_value = short2, long2, sv2
    elif spread_value < SPREAD_VALUE_MIN:
        # Increase distance from 200 to 250 points and recheck.
        gap = STRIKE_GAP_FALLBACK_POINTS
        long2 = _pick_long(chain, side, short["strike"], gap)
        if long2 is not None:
            sv2 = round(short["premium"] - long2["premium"], 2)
            if SPREAD_VALUE_MIN <= sv2 <= SPREAD_VALUE_MAX:
                long, spread_value, gap = long2, sv2, gap

    if not (SPREAD_VALUE_MIN <= spread_value <= SPREAD_VALUE_MAX):
        return None
    return {
        "spread_type": "PUT_CREDIT_SPREAD" if side == "BUY" else "CALL_CREDIT_SPREAD",
        "short_strike": short["strike"],
        "long_strike": long["strike"],
        "short_premium": short["premium"],
        "long_premium": long["premium"],
        "gap_points": gap,
        "spread_value": spread_value,
    }


def _rationale(plan):
    rules = list(runtime.get_retriever().get_section("S3")) + list(
        runtime.get_retriever().get_section("S4")
    )
    return make_rationale(
        "option_validator",
        rules,
        {"decision": plan.get("status"), **{k: plan.get(k) for k in (
            "spread_type", "short_strike", "long_strike", "spread_value",
            "initial_spread_value", "target_spread_value")}},
    )


def option_validator(state: dict) -> dict:
    md = state.get("market_data") or {}
    side = (state.get("signal") or {}).get("side")
    chain = md.get("option_chain") or []
    current_spread = md.get("spread_value")
    plan = dict(state.get("option_plan") or {})

    active = plan.get("status") in ("WAITING_COMPRESSION", "READY") and plan.get(
        "initial_spread_value"
    ) is not None

    if active:
        if plan["status"] == "READY":
            decision_path, decision = "option_validator:PASS", "option plan READY (compression met)"
        elif current_spread is not None and current_spread <= plan["target_spread_value"]:
            plan["status"] = "READY"
            decision_path, decision = "option_validator:PASS", (
                f"spread {current_spread} <= target {plan['target_spread_value']}: compression met"
            )
        elif now_ist() - parse_ts(plan["wait_started_at"]) > timedelta(
            minutes=SPREAD_COMPRESSION_MAX_WAIT_MINUTES
        ):
            plan["status"] = "CANCELLED"
            decision_path, decision = "option_validator:FAIL", "compression wait exceeded 60 min: CANCELLED"
        else:
            plan["status"] = "WAITING_COMPRESSION"
            decision_path, decision = "option_validator:FAIL", (
                f"waiting compression: spread {current_spread} > target {plan['target_spread_value']}"
            )
    else:
        legs = _select_legs(chain, side)
        if legs is None:
            plan = {"side": side, "status": "INVALID"}
            decision_path, decision = "option_validator:FAIL", "no valid legs inside 37-45 spread band: INVALID"
        else:
            plan.update(legs)
            plan["side"] = side
            plan["initial_spread_value"] = current_spread
            plan["target_spread_value"] = round(
                current_spread - SPREAD_COMPRESSION_TARGET_POINTS, 2
            )
            plan["wait_started_at"] = now_ist_iso()
            plan["status"] = "WAITING_COMPRESSION"
            decision_path, decision = "option_validator:FAIL", (
                f"legs selected ({plan['spread_type']} {plan['short_strike']}/{plan['long_strike']}); "
                f"compression wait started at {current_spread}, target {plan['target_spread_value']}"
            )

    return {
        "option_plan": plan,
        "decision": decision,
        "decision_path": [decision_path],
        "llm_rationale": [_rationale(plan)],
    }
