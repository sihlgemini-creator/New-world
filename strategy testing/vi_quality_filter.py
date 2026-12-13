"""VI Price Quality Score layer for Volume Imbalance zones.

The score is OHLC-based ONLY (candle geometry + zone size); it contains no
volume information and is therefore named "VI Price Quality Score".

IMPORTANT (user decision): the input data has NO volume column anywhere.
Consequences, implemented here:
  - `rvol` is emitted as 1.0 (neutral) for every zone.
  - `volume_expansion` is emitted as 1.0 (neutral) for every zone.
  - `volume_score` is EXCLUDED from `total_vi_quality_score` (NaN) and the
    remaining weights are renormalized over the available sub-scores.
Volume-based filtering is disabled because the input dataset contains no
volume; the RVOL dimension was removed from the optimization grid entirely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class QualityConfig:
    """Every threshold is a tunable field; there are no hidden 'optimal' values.

    Score ramps: score = 100 * clip((value - floor) / (target - floor), 0, 1)
    i.e. score 0 at/below `floor`, score 100 at/above `target`, linear between.
    """
    # body efficiency ramp (|close-open| / (high-low))
    eff_floor: float = 0.40
    eff_target: float = 0.80
    # directional CLV ramp (clv_dir: 1-clv for bearish, clv for bullish)
    clv_floor: float = 0.50
    clv_target: float = 0.85
    # zone size (% of creation close): full score at/below zone_good_pct,
    # linear decay to 0 at zone_max_pct, 0 above zone_max_pct
    zone_good_pct: float = 0.30
    zone_max_pct: float = 1.00
    # sub-score weights (points). volume weight stays 0 -> excluded and the
    # remaining weights are renormalized so the total is always 0-100.
    w_candle: float = 25.0
    w_efficiency: float = 20.0
    w_clv: float = 15.0
    w_zone: float = 40.0
    w_volume: float = 0.0
    # grade cutoffs
    grade_a_plus: float = 80.0
    grade_a: float = 70.0
    grade_b: float = 60.0


# ============================================================================
# SCORING
# ============================================================================

def _ramp(value: np.ndarray, floor: float, target: float) -> np.ndarray:
    """Soft linear ramp: 0 at/below floor, 100 at/above target, clamped."""
    if target <= floor:
        raise ValueError("target must be > floor")
    return np.clip((value - floor) / (target - floor), 0.0, 1.0) * 100.0


def _grade(score: float, cfg: QualityConfig) -> str:
    if score >= cfg.grade_a_plus:
        return "A+"
    if score >= cfg.grade_a:
        return "A"
    if score >= cfg.grade_b:
        return "B"
    return "NO TRADE"


def score_quality(zones_df: pd.DataFrame,
                  bars_df: pd.DataFrame,
                  config: Optional[QualityConfig] = None) -> pd.DataFrame:
    """Join each zone to its creation candle (bar at created_bar) and score it.

    bars_df must be sorted by datetime with a positional index equal to bar_index.
    """
    cfg = config or QualityConfig()

    bars = bars_df.reset_index(drop=True)
    o = bars["open"].to_numpy(dtype=float)
    h = bars["high"].to_numpy(dtype=float)
    l = bars["low"].to_numpy(dtype=float)
    c = bars["close"].to_numpy(dtype=float)

    z = zones_df.copy()
    cb = z["created_bar"].to_numpy(dtype=int)

    # --- creation candle primitives (guarded against high == low) ---
    rng = h[cb] - l[cb]
    body = np.abs(c[cb] - o[cb])
    body_eff = np.where(rng > 0, body / np.where(rng > 0, rng, 1.0), 0.0)
    clv = np.where(rng > 0, (c[cb] - l[cb]) / np.where(rng > 0, rng, 1.0), 0.0)
    is_bull = (z["direction"].to_numpy() == "bullish")
    clv_dir = np.where(is_bull, clv, 1.0 - clv)  # directional correctness ~1

    # --- volume (UNAVAILABLE -> neutral, excluded from total) ---
    rvol = np.ones(len(z), dtype=float)
    volume_expansion = np.ones(len(z), dtype=float)
    volume_score = np.full(len(z), np.nan)  # excluded, kept as NaN on purpose

    # --- zone size ---
    zone_size = (z["top"].to_numpy(dtype=float)
                 - z["bottom"].to_numpy(dtype=float))
    close_at_creation = c[cb]
    zone_size_pct = np.where(close_at_creation != 0,
                             zone_size / close_at_creation * 100.0, 0.0)

    # --- sub-scores 0..100 ---
    efficiency_score = _ramp(body_eff, cfg.eff_floor, cfg.eff_target)
    clv_score = _ramp(clv_dir, cfg.clv_floor, cfg.clv_target)
    # candle score: confirmatory candle quality (direction already in clv_dir)
    candle_score = (efficiency_score + clv_score) / 2.0
    # zone score: 100 at/below zone_good_pct, linear to 0 at zone_max_pct
    zone_score = np.where(
        zone_size_pct <= cfg.zone_good_pct, 100.0,
        np.where(zone_size_pct >= cfg.zone_max_pct, 0.0,
                 100.0 * (cfg.zone_max_pct - zone_size_pct)
                 / (cfg.zone_max_pct - cfg.zone_good_pct)))

    # --- weighted total over AVAILABLE sub-scores (volume excluded) ---
    parts = []
    weights = []
    for arr, w in ((candle_score, cfg.w_candle),
                   (efficiency_score, cfg.w_efficiency),
                   (clv_score, cfg.w_clv),
                   (zone_score, cfg.w_zone),
                   (volume_score, cfg.w_volume)):
        if w > 0:
            parts.append(arr * w)
            weights.append(w)
    weight_sum = float(sum(weights))
    total = np.zeros(len(z), dtype=float)
    for p in parts:
        total += np.nan_to_num(p, nan=0.0)
    total = total / weight_sum

    out = pd.DataFrame({
        "zone_id": z["zone_id"].values,
        "created_bar": cb,
        "datetime": z["created_time"].values,
        "direction": z["direction"].values,
        "vi_type": z["vi_type"].values,
        "top": z["top"].to_numpy(dtype=float),
        "bottom": z["bottom"].to_numpy(dtype=float),
        "rvol": rvol,
        "body_efficiency": body_eff,
        "clv": clv,
        "clv_dir": clv_dir,
        "volume_expansion": volume_expansion,
        "volume_score": volume_score,
        "zone_size": zone_size,
        "zone_size_pct": zone_size_pct,
        "efficiency_score": efficiency_score,
        "clv_score": clv_score,
        "candle_score": candle_score,
        "zone_score": zone_score,
        "quality_score": total,
    })
    out["quality_grade"] = [_grade(s, cfg) for s in total]
    return out


# ============================================================================
# SUMMARY STATISTICS
# ============================================================================

def summarize(zones_df: pd.DataFrame) -> pd.DataFrame:
    """Summary stats as a two-column (stat, value) DataFrame."""
    rows = []

    def add(stat, value):
        rows.append({"stat": stat, "value": value})

    n = len(zones_df)
    add("total_zones", n)
    for d in ("bullish", "bearish"):
        add(f"zones_{d}", int((zones_df["direction"] == d).sum()))
    for t in ("Type1", "Type2", "Type3"):
        add(f"zones_{t}", int((zones_df["vi_type"] == t).sum()))
    for d in ("bullish", "bearish"):
        for t in ("Type1", "Type2", "Type3"):
            add(f"zones_{d}_{t}",
                int(((zones_df["direction"] == d)
                     & (zones_df["vi_type"] == t)).sum()))

    # RVOL thresholds -- DATA HAS NO VOLUME: rvol is neutral 1.0 everywhere,
    # so this is all-or-none (only the 1.0 threshold passes anything).
    for thr in (1.0, 1.2, 1.5, 1.8, 2.0, 2.5):
        add(f"zones_rvol_ge_{thr}",
            int((zones_df["rvol"] >= thr).sum()))

    for thr in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        col = "body_efficiency"
        if col in zones_df.columns:
            add(f"zones_{col}_ge_{thr:.2f}",
                int((zones_df[col] >= thr).sum()))

    for thr in (60, 65, 70, 75, 80, 85):
        add(f"zones_quality_ge_{thr}",
            int((zones_df["quality_score"] >= thr).sum()))

    for g in ("A+", "A", "B", "NO TRADE"):
        add(f"zones_grade_{g.replace(' ', '_')}",
            int((zones_df["quality_grade"] == g).sum()))

    add("mean_quality_score", float(zones_df["quality_score"].mean()))
    add("median_quality_score", float(zones_df["quality_score"].median()))
    add("mean_zone_size_pct", float(zones_df["zone_size_pct"].mean()))

    return pd.DataFrame(rows)
