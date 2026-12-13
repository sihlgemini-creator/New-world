#!/usr/bin/env python3
"""
supertrend.py

Modular Supertrend calculation used by both the live strategy and the optimizer.

- IncrementalSupertrend: event-driven state machine.
- supertrend_vectorized: numpy loop producing EXACTLY the same series, used to
  precompute indicator results for whole parameter grids in one pass.
- classify_dual: combines a fast and a slow Supertrend into GREEN / RED / MIXED.
- STSeriesCache: fingerprinted, versioned disk cache so each
  (timeframe, length, multiplier) is computed only once, and stale results are
  NEVER returned when input data, parameters or the algorithm version change.

ATR CONVENTION (applies identically to both implementations)
- True Range: TR[0] = high-low; TR[i] = max(h-l, |h-prev_close|, |l-prev_close|).
- ATR is Wilder RMA seeded with the SMA of the first `length` true-range
  observations: ATR[length-1] = mean(TR[0..length-1]); afterwards
  ATR[i] = (ATR[i-1]*(length-1) + TR[i]) / length.
- The first `length`-1 candles are warm-up (direction 0 / NA).
- All recursion is strictly causal: the value at candle i uses only candles <= i.

NOTE: this implements the classic Pine-style supertrend rules, but exact
TradingView parity is NOT claimed - it has not been diffed against an exported
TradingView series on identical data.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

GREEN, RED, MIXED, NA = "GREEN", "RED", "MIXED", "NA"

CACHE_VERSION = 3  # bump whenever the algorithm or candle rules change


# ---------------------------------------------------------------------------
# INCREMENTAL (LIVE) SUPERTREND
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class IncrementalSTResult:
    bucket_start: object
    st_value: float
    st_direction: int  # 1 = GREEN, -1 = RED, 0 = warm-up NA
    st_color: str


class IncrementalSupertrend:
    """
    Incremental Supertrend state machine.
    Direction: 1 for GREEN (bullish), -1 for RED (bearish), 0 during warm-up.
    """

    def __init__(self, length: int = 10, multiplier: float = 3.0):
        if length < 1:
            raise ValueError("Supertrend length must be >= 1")
        self.length = length
        self.multiplier = multiplier
        self.alpha = 1.0 / length
        self.count = 0
        self.prev_close: Optional[float] = None
        self.atr_rma: Optional[float] = None
        self.tr_sum = 0.0
        self.prev_fu = 0.0
        self.prev_fl = 0.0
        self.direction = 1

    def update(self, candle) -> IncrementalSTResult:
        self.count += 1
        high, low, close = candle.high, candle.low, candle.close

        if self.prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self.prev_close), abs(low - self.prev_close))

        if self.count < self.length:
            # warm-up: collect TRs for the SMA seed, no bands yet
            self.tr_sum += tr
            self.prev_close = close
            return IncrementalSTResult(candle.bucket_start, np.nan, 0, NA)
        elif self.count == self.length:
            # seed Wilder RMA with the SMA of the first `length` TRs
            self.tr_sum += tr
            self.atr_rma = self.tr_sum / self.length
        else:
            self.atr_rma = (1.0 - self.alpha) * self.atr_rma + self.alpha * tr

        hl2 = (high + low) / 2.0
        raw_upper = hl2 + self.multiplier * self.atr_rma
        raw_lower = hl2 - self.multiplier * self.atr_rma

        prev_close_val = self.prev_close if self.prev_close is not None else close

        fl_i = raw_lower if (raw_lower > self.prev_fl or prev_close_val < self.prev_fl) else self.prev_fl
        fu_i = raw_upper if (raw_upper < self.prev_fu or prev_close_val > self.prev_fu) else self.prev_fu

        if self.direction == -1:
            self.direction = 1 if close > self.prev_fu else -1
        else:
            self.direction = -1 if close < self.prev_fl else 1

        st_val = fl_i if self.direction == 1 else fu_i

        self.prev_fl = fl_i
        self.prev_fu = fu_i
        self.prev_close = close
        color = GREEN if self.direction == 1 else RED

        return IncrementalSTResult(candle.bucket_start, st_val, self.direction, color)


# ---------------------------------------------------------------------------
# VECTORIZED SUPERTREND (BIT-IDENTICAL SERIES, FOR GRID PRECOMPUTE)
# ---------------------------------------------------------------------------
def supertrend_vectorized(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                          length: int, multiplier: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (st_values, directions) arrays mirroring IncrementalSupertrend exactly.
    directions: 1 = GREEN, -1 = RED, 0 = warm-up NA (first length-1 candles).
    """
    n = len(close)
    st_val = np.full(n, np.nan)
    direction = np.zeros(n, dtype=np.int8)

    if n == 0:
        return st_val, direction

    alpha = 1.0 / length
    atr = 0.0
    tr_sum = 0.0
    prev_close = 0.0
    have_prev = False
    prev_fu = 0.0
    prev_fl = 0.0
    dirn = 1

    for i in range(n):
        h, l, c = high[i], low[i], close[i]
        if not have_prev:
            tr = h - l
            have_prev = True
        else:
            tr = max(h - l, abs(h - prev_close), abs(l - prev_close))

        if i + 1 < length:
            tr_sum += tr
            prev_close = c
            continue
        elif i + 1 == length:
            tr_sum += tr
            atr = tr_sum / length
        else:
            atr = (1.0 - alpha) * atr + alpha * tr

        hl2 = (h + l) / 2.0
        raw_upper = hl2 + multiplier * atr
        raw_lower = hl2 - multiplier * atr

        fl_i = raw_lower if (raw_lower > prev_fl or prev_close < prev_fl) else prev_fl
        fu_i = raw_upper if (raw_upper < prev_fu or prev_close > prev_fu) else prev_fu

        if dirn == -1:
            dirn = 1 if c > prev_fu else -1
        else:
            dirn = -1 if c < prev_fl else 1

        st_val[i] = fl_i if dirn == 1 else fu_i
        direction[i] = dirn

        prev_fl = fl_i
        prev_fu = fu_i
        prev_close = c

    return st_val, direction


# ---------------------------------------------------------------------------
# DUAL (FAST + SLOW) TIMEFRAME CLASSIFIER
# ---------------------------------------------------------------------------
def classify_dual(fast_dir: np.ndarray, slow_dir: np.ndarray) -> np.ndarray:
    """
    Combines fast and slow Supertrend directions into a single timeframe color:
      +1 GREEN  (both bullish)
      -1 RED    (both bearish)
       0 MIXED  (disagree or either in warm-up)
    """
    out = np.zeros(len(fast_dir), dtype=np.int8)
    out[(fast_dir == 1) & (slow_dir == 1)] = 1
    out[(fast_dir == -1) & (slow_dir == -1)] = -1
    return out


COLOR_TO_INT = {GREEN: 1, RED: -1, MIXED: 0, NA: 0}
INT_TO_COLOR = {1: GREEN, -1: RED, 0: MIXED}


# ---------------------------------------------------------------------------
# FINGERPRINTED, VERSIONED DISK CACHE
# ---------------------------------------------------------------------------
def data_fingerprint(tf: str, length: int, mult: float,
                     high: np.ndarray, low: np.ndarray, close: np.ndarray) -> str:
    """
    Deterministic fingerprint of indicator inputs. Two datasets with equal
    lengths but different prices produce different fingerprints, so stale
    cached series can never be served for changed data.
    """
    h = hashlib.sha256()
    h.update(f"v{CACHE_VERSION}|{tf}|{length}|{mult:.4f}|{len(close)}".encode())
    for arr in (high, low, close):
        h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


class STSeriesCache:
    """
    Computes and caches Supertrend series per (timeframe, length, multiplier).
    Every cached file stores the input fingerprint + cache version; a mismatch
    forces recomputation. Persisted as .npz so repeated runs skip recomputation.
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: Dict[Tuple[str, int, float], Tuple[np.ndarray, np.ndarray]] = {}
        self._fps: Dict[Tuple[str, int, float], str] = {}

    def _path(self, tf: str, length: int, mult: float) -> Path:
        return self.cache_dir / f"st_{tf}_{length}_{mult:.2f}.npz"

    def get(self, tf: str, length: int, mult: float,
            high: np.ndarray, low: np.ndarray, close: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        key = (tf, int(length), round(float(mult), 2))
        fp = data_fingerprint(tf, length, mult, high, low, close)
        if key in self._mem and self._fps.get(key) == fp:
            return self._mem[key]
        p = self._path(tf, length, mult)
        if p.exists():
            try:
                z = np.load(p, allow_pickle=False)
                if (len(z["st_val"]) == len(close)
                        and str(z["fingerprint"]) == fp
                        and int(z["version"]) == CACHE_VERSION):
                    vals, dirs = z["st_val"], z["dir"]
                    self._mem[key] = (vals, dirs)
                    self._fps[key] = fp
                    return vals, dirs
            except Exception:
                pass  # corrupt or legacy cache file -> recompute
        vals, dirs = supertrend_vectorized(high, low, close, int(length), float(mult))
        np.savez_compressed(p, st_val=vals, dir=dirs,
                            fingerprint=np.array(fp), version=np.array(CACHE_VERSION))
        self._mem[key] = (vals, dirs)
        self._fps[key] = fp
        return vals, dirs
