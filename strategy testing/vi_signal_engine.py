"""Retest / confirmation signal layer for Volume Imbalance zones.

CRITICAL NO-LOOK-AHEAD RULES (PART 5, enforced by construction):
  - A signal at bar t only uses bars <= t.
  - Entry happens ONLY on the bar AFTER the rejection candle (signal_bar ==
    retest_bar + 1), and only if that bar actually reaches the entry level:
    its high (long) / low (short) is the ONLY future information used.
  - Gap-through handling: if the signal bar OPENS beyond the entry level
    (long: open > entry level), the fill price is the OPEN, recorded in
    `entry_price_filled` with `gap_filled=True`. No theoretical entries.
  - All zone features come from bars <= the zone creation bar.
  - EMAs are computed with pandas ewm (bar t uses data <= t) -- causal.
  - After a zone's FIRST confirmed signal, scanning of that zone STOPS
    (PART 6): exactly one confirmed signal (one trade) per zone.

Architecture: ONE forward pass records the FULL event lifecycle of every
zone as rows in a "candidates" DataFrame. NO quality / body / CLV / trend
thresholds are baked in here -- everything is recorded and filtered later
(vectorized) in vi_backtest.run_optimization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class SignalConfig:
    max_bars_retest: int = 96        # scan creation+1 .. creation+max_bars_retest
    enter_pct: float = 0.3           # "enter_pct" mode penetration fraction
    ema_periods: Tuple[int, ...] = (20, 50, 100, 200)


# ============================================================================
# CANDIDATE GENERATION (single forward pass)
# ============================================================================

def generate_candidates(zones_df: pd.DataFrame,
                        bars_df: pd.DataFrame,
                        config: Optional[SignalConfig] = None
                        ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Record the full retest/rejection/confirmation lifecycle of every zone.

    Returns (candidates_df, lifecycle_stats_df). Each row of candidates_df is
    one retest event with all four mode flags; confirmed rows additionally
    carry signal_bar / signal_time / entry_price and an EMA snapshot at the
    signal bar (so trend filters are post-hoc booleans).
    """
    cfg = config or SignalConfig()
    bars = bars_df.reset_index(drop=True)
    n = len(bars)
    o = bars["open"].to_numpy(dtype=float)
    h = bars["high"].to_numpy(dtype=float)
    l = bars["low"].to_numpy(dtype=float)
    c = bars["close"].to_numpy(dtype=float)
    dt = bars["datetime"]

    ema = {p: bars["close"].ewm(span=p, adjust=False).mean().to_numpy()
           for p in cfg.ema_periods}

    rows = []
    counts = {
        "total_zones": 0, "never_retested": 0,
        "retested_failed": 0, "candidate_never_confirmed": 0,
        "zones_confirmed": 0,
    }

    for z in zones_df.itertuples(index=False):
        counts["total_zones"] += 1
        c0 = int(z.created_bar)
        top = float(z.top)
        bot = float(z.bottom)
        is_long = z.direction == "bullish"
        size = top - bot
        mib = z.mitigation_bar
        mib = int(mib) if pd.notna(mib) else None

        # scan window: creation+1 .. creation+max_bars, capped by mitigation
        end = min(c0 + cfg.max_bars_retest, n - 1)
        if mib is not None:
            end = min(end, mib - 1)

        ever_touched = False
        ever_candidate = False
        ever_confirmed = False

        for t in range(c0 + 1, end + 1):
            btouch = (l[t] <= top) and (h[t] >= bot)
            if not btouch:
                continue
            ever_touched = True

            if is_long:
                directional = c[t] > o[t]
                touch_valid = directional and (c[t] >= bot)  # TOUCH validity
                beyond = c[t] > top
                penetrated = l[t] < top          # real wick INTO the zone
                enter = (top - l[t]) >= cfg.enter_pct * size
            else:
                directional = c[t] < o[t]
                touch_valid = directional and (c[t] <= top)
                beyond = c[t] < bot
                penetrated = h[t] > bot
                enter = (h[t] - bot) >= cfg.enter_pct * size

            # PART 4 -- strict, genuinely different mode definitions:
            # TOUCH:        touch + directional + TOUCH validity (may close
            #               INSIDE the zone).
            # ENTER_PCT:    penetrates >= enter_pct of the zone from its edge,
            #               with TOUCH validity.
            # REJECTION:    real wick penetration (low<top / high>bot) AND
            #               close back beyond the FAR edge (close>top /
            #               close<bottom) AND directional. The strict
            #               geometry IS the validity -- no TOUCH-style gate.
            # CLOSE_OUTSIDE: any touch + close beyond far edge + directional
            #               (does NOT require real wick penetration).
            f_touch = bool(btouch and touch_valid)
            f_enter = bool(btouch and enter and touch_valid)
            f_rejection = bool(penetrated and beyond and directional)
            f_closeout = bool(btouch and beyond and directional)

            rng_t = h[t] - l[t]
            body_eff_t = abs(c[t] - o[t]) / rng_t if rng_t > 0 else 0.0
            clv_t = (c[t] - l[t]) / rng_t if rng_t > 0 else 0.0

            row = {
                "zone_id": z.zone_id,
                "created_bar": c0,
                "vi_created_time": z.created_time,
                "direction": z.direction,
                "vi_type": z.vi_type,
                "vi_top": top,
                "vi_bottom": bot,
                "retest_bar": t,
                "retest_time": dt.iloc[t],
                "retest_dist": t - c0,
                "f_touch": f_touch,
                "f_enter": f_enter,
                "f_rejection": f_rejection,
                "f_closeout": f_closeout,
                "rej_open": o[t], "rej_high": h[t],
                "rej_low": l[t], "rej_close": c[t],
                "rej_body_efficiency": body_eff_t,
                "rej_clv": clv_t,
                "rej_valid": bool(touch_valid),
                "confirmed": False,
                "confirmation_bar": np.nan,
                "signal_bar": np.nan,
                "signal_time": pd.NaT,
                "entry_price": np.nan,
                "entry_price_filled": np.nan,
                "gap_filled": False,
                "close_at_signal": np.nan,
                "first_signal": False,
            }
            for p in cfg.ema_periods:
                row[f"ema{p}"] = np.nan
            row["ema_fast"] = np.nan
            row["ema_slow"] = np.nan

            if (f_touch or f_enter or f_rejection or f_closeout):
                ever_candidate = True
                # PART 5/8 -- confirmation: ONLY the next bar is consulted.
                # Entry only if the next bar actually reaches the level; if it
                # gaps through, fill at its OPEN instead (no theoretical entries).
                if t + 1 < n and (mib is None or t + 1 <= mib):
                    tn = t + 1
                    if is_long:
                        if o[tn] > h[t]:
                            filled, gap = o[tn], True
                        elif h[tn] >= h[t]:
                            filled, gap = h[t], False
                        else:
                            filled, gap = np.nan, False
                    else:
                        if o[tn] < l[t]:
                            filled, gap = o[tn], True
                        elif l[tn] <= l[t]:
                            filled, gap = l[t], False
                        else:
                            filled, gap = np.nan, False
                    if np.isfinite(filled):
                        row["confirmed"] = True
                        row["confirmation_bar"] = tn
                        row["signal_bar"] = tn
                        row["signal_time"] = dt.iloc[tn]
                        row["entry_price"] = h[t] if is_long else l[t]
                        row["entry_price_filled"] = filled
                        row["gap_filled"] = gap
                        row["close_at_signal"] = c[tn]
                        for p in cfg.ema_periods:
                            row[f"ema{p}"] = ema[p][tn]
                        # ema_fast/ema_slow = default trend pair (20/50); the
                        # full ema20/50/100/200 columns support filter-time
                        # trend selection (20/50, 50/100, 50/200).
                        row["ema_fast"] = ema[20][tn]
                        row["ema_slow"] = ema[50][tn]
                        ever_confirmed = True
            rows.append(row)
            if ever_confirmed:
                break  # PART 6: first confirmed signal ends this zone's scan

        if not ever_touched:
            counts["never_retested"] += 1
        elif not ever_candidate:
            counts["retested_failed"] += 1
        elif not ever_confirmed:
            counts["candidate_never_confirmed"] += 1
        else:
            counts["zones_confirmed"] += 1

    cand = pd.DataFrame(rows)
    if len(cand):
        # post-hoc trend booleans (causal EMA snapshot at the signal bar)
        close_sig = cand["close_at_signal"].to_numpy(dtype=float)
        for f, s in ((20, 50), (50, 100), (50, 200)):
            ef = cand[f"ema{f}"].to_numpy(dtype=float)
            es = cand[f"ema{s}"].to_numpy(dtype=float)
            is_long = (cand["direction"] == "bullish").to_numpy()
            long_ok = (close_sig > ef) & (ef > es)
            short_ok = (close_sig < ef) & (ef < es)
            cand[f"trend_{f}_{s}"] = np.where(is_long, long_ok, short_ok)
        # first_signal per zone (earliest confirmed signal)
        conf_mask = cand["confirmed"].fillna(False).astype(bool)
        if conf_mask.any():
            idx = (cand.loc[conf_mask]
                   .sort_values("signal_bar")
                   .groupby("zone_id").head(1).index)
            cand.loc[idx, "first_signal"] = True

    stats = pd.DataFrame([{"stat": k, "value": v} for k, v in counts.items()])
    return cand, stats
