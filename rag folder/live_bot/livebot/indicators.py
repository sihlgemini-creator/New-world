"""Technical indicators: 10M supertrend and 15M Hawkes intensity.

Both are pure functions over bar lists (dicts with high/low/close) so tests
can drive them with synthetic series.
"""

from __future__ import annotations


def supertrend_direction(
    bars: list[dict], period: int = 10, multiplier: float = 3.0
) -> list[str]:
    """Return the supertrend direction ("UP"/"DOWN") for every bar.

    Standard final-band recursion: the upper band ratchets down and the lower
    band ratchets up; a close through the opposite final band flips direction.
    """
    n = len(bars)
    if n == 0:
        return []
    if n < period + 1:
        return ["UP" if bars[i]["close"] > (bars[i]["high"] + bars[i]["low"]) / 2 else "DOWN"
               for i in range(n)]

    tr = [0.0] * n
    for i in range(n):
        if i == 0:
            tr[i] = bars[i]["high"] - bars[i]["low"]
        else:
            pc = bars[i - 1]["close"]
            tr[i] = max(
                bars[i]["high"] - bars[i]["low"],
                abs(bars[i]["high"] - pc),
                abs(bars[i]["low"] - pc),
            )

    atr = [0.0] * n
    atr[period - 1] = sum(tr[:period]) / period
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    final_upper = [0.0] * n
    final_lower = [0.0] * n
    direction = ["UP"] * n

    for i in range(period - 1, n):
        mid = (bars[i]["high"] + bars[i]["low"]) / 2
        upper = mid + multiplier * atr[i]
        lower = mid - multiplier * atr[i]

        if i == period - 1:
            final_upper[i] = upper
            final_lower[i] = lower
            direction[i] = "UP" if bars[i]["close"] > mid else "DOWN"
            continue

        fu_prev, fl_prev = final_upper[i - 1], final_lower[i - 1]
        final_upper[i] = upper if (upper < fu_prev or bars[i - 1]["close"] > fu_prev) else fu_prev
        final_lower[i] = lower if (lower > fl_prev or bars[i - 1]["close"] < fl_prev) else fl_prev

        close = bars[i]["close"]
        if bars[i - 1]["close"] <= fu_prev and close > final_upper[i]:
            direction[i] = "UP"
        elif bars[i - 1]["close"] >= fl_prev and close < final_lower[i]:
            direction[i] = "DOWN"
        else:
            direction[i] = direction[i - 1]

    return direction


def hawkes_events(bars: list[dict], k: float = 0.6) -> list[int]:
    """Indices of 'exciting' bars (range > k * mean range) — Hawkes events."""
    if not bars:
        return []
    mean_range = sum(b["high"] - b["low"] for b in bars) / len(bars)
    if mean_range <= 0:
        return []
    return [i for i, b in enumerate(bars) if (b["high"] - b["low"]) > k * mean_range]


def hawkes_intensity(
    events: list[int], upto_index: int, mu: float, alpha: float, beta: float
) -> float:
    """Decaying self-exciting intensity at bar index `upto_index`:
    lam = mu + sum(alpha * exp(-beta * (upto_index - t_i))) over events t_i <= upto.
    """
    lam = mu
    for t in events:
        if t <= upto_index:
            lam += alpha * 2.718281828459045 ** (-beta * (upto_index - t))
    return lam
