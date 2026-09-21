"""S5: Hawkeye intensity filter (STANDARD vs BULL_BEAR rules)."""

from __future__ import annotations

from .. import runtime
from ..constants import (
    BULL_BEAR_HAWKEYE_MAX,
    BULL_BEAR_HAWKEYE_MIN,
    BULL_BEAR_INTENSITY_SCORES,
    STANDARD_HAWKEYE_MIN,
    STANDARD_INTENSITY_SCORE_MAX,
    STANDARD_NORMAL_MIN,
)
from ..llm import make_rationale


def _passes(trade_class, score, hawkeye, normal):
    if trade_class == "STANDARD":
        return (
            0 <= score <= STANDARD_INTENSITY_SCORE_MAX
            and hawkeye > STANDARD_HAWKEYE_MIN
            and normal > STANDARD_NORMAL_MIN
        )
    if trade_class == "BULL_BEAR":
        return (
            score in BULL_BEAR_INTENSITY_SCORES
            and BULL_BEAR_HAWKEYE_MIN <= hawkeye <= BULL_BEAR_HAWKEYE_MAX
        )
    return False


def hawkeye_filter(state: dict) -> dict:
    md = state.get("market_data") or {}
    classification = md.get("trade_class", "STANDARD")
    score = md.get("intensity_score", 0)
    hawkeye = md.get("hawkeye_intensity", 0.0)
    normal = md.get("normal_intensity", 0.0)
    passed = _passes(classification, score, hawkeye, normal)

    result = {
        "hawkeye": {
            "classification": classification,
            "score": score,
            "hawkeye_intensity": hawkeye,
            "normal_intensity": normal,
            "passed": passed,
        },
        "decision": (
            f"hawkeye filter PASS ({classification}: score={score}, h={hawkeye}, n={normal})"
            if passed
            else f"hawkeye filter REJECT ({classification}: score={score}, h={hawkeye}, n={normal})"
        ),
        "decision_path": ["hawkeye_filter:PASS" if passed else "hawkeye_filter:FAIL"],
    }
    rules = list(runtime.get_retriever().get_section("S5"))
    result["llm_rationale"] = [
        make_rationale(
            "hawkeye_filter",
            rules,
            {"decision": "PASS" if passed else "FAIL", **result["hawkeye"]},
        )
    ]
    return result
