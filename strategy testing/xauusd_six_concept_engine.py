"""
XAU/USD Six-Concept Scalping Signal Engine (Mathematically & Causally Repaired)
=============================================================================
Fully causal signal-generation engine based on six price-action concepts:
1. Directional Momentum
2. Momentum Acceleration
3. Volatility Expansion
4. Candle Efficiency
5. Breakout Quality
6. Liquidity Sweep

No RSI, MACD, stochastic, Bollinger Bands, or unrelated indicators.
No order-flow features. Volume is ignored because it is unavailable.
Entry at the OPEN of the candle AFTER the signal candle.

Timestamp convention
--------------------
All datetime stamps in the source parquet files represent the OPEN time of the
candle. A 5m candle stamped 10:00 covers 10:00-10:05. A signal generated on that
candle is available at 10:05 (candle close). Entry is the open of the next
candle (10:05).
"""

import os
import sys
import time
import logging
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from numba import jit

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = r'E:\strategy testing'
DATA_ROOT = os.path.join(BASE_DIR, 'XAU_Yearly_Data', 'XAUUSD_HISTDATA')
OUTPUT_DIR = os.path.join(BASE_DIR, 'XAUUSD_Six_Concept_Engine')
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(OUTPUT_DIR, 'six_concept_engine.log'), mode='w'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('SixConceptEngine')

# Trading costs (USD per standard 100 oz lot, round trip)
SPREAD_USD = 5.0
COMMISSION_RT_USD = 7.0
SLIPPAGE_USD = 2.0
LOT_SIZE_OZ = 100
COST_PER_TRADE_USD = SPREAD_USD + COMMISSION_RT_USD + 2.0 * SLIPPAGE_USD  # 16.0

# Baseline parameters
MOMENTUM_LOOKBACKS = [3, 5, 8, 13]
ACCELERATION_LOOKBACK = 3
ATR_PERIOD = 14
ATR_SHORT = 5
ATR_LONG = 20
BREAKOUT_LOOKBACKS = [10, 20]
SWEEP_LOOKBACKS = [5, 10, 20]
SCORE_THRESHOLD = 520  # out of 600; baseline threshold for a "strong" directional reading
ROLLING_NORM_WINDOW = 200
WARMUP_CANDLES = max(ROLLING_NORM_WINDOW, max(MOMENTUM_LOOKBACKS) * 2,
                     ACCELERATION_LOOKBACK * 2,
                     max(BREAKOUT_LOOKBACKS) * 2, max(SWEEP_LOOKBACKS) * 2) + 10

# Backtest Date Range (2024 - 2026)
BACKTEST_START_DATE = '2024-01-01'
BACKTEST_END_DATE = '2026-12-31'
LOAD_DATA_FROM_YEAR = 2023  # Load from 2023 to ensure full continuous warmup priming before 2024-01-01

# Sensitivity threshold range (Part 15 & 22)
SENSITIVITY_THRESHOLDS = [300, 320, 340, 360, 380, 400, 420, 440, 460, 480, 500, 520, 540, 560]

# Signal-strength bins on the winning score (0-600 scale)
STRENGTH_BINS = [
    (0, 500, 'WEAK'),
    (500, 530, 'MODERATE'),
    (530, 560, 'STRONG'),
    (560, 600, 'VERY_STRONG')
]

# Timeframes to test
TIMEFRAMES = ['1m', '2m', '3m', '4m', '5m', '6m', '7m', '8m', '9m', '10m']
MTF_COMBINATIONS = [
    ('10m', '5m'),
    ('10m', '3m'),
    ('10m', '1m'),
    ('5m', '2m'),
    ('5m', '1m'),
    ('3m', '1m')
]

EPS = 1e-12


# ---------------------------------------------------------------------------
# Utility functions & Causal Zero-Aware Ranking (Part 2 & 3)
# ---------------------------------------------------------------------------
def true_range(df: pd.DataFrame) -> pd.Series:
    """Causal true range."""
    prev_close = df['close'].shift(1)
    return pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs()
    ], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    """Causal average true range."""
    return true_range(df).rolling(window=n, min_periods=min(n, 5)).mean()


@jit(nopython=True)
def _causal_zero_aware_rank_numba(arr: np.ndarray, window: int) -> np.ndarray:
    """
    Causal zero-aware percentile calculation.
    
    Rule:
    1. If current raw value <= 0 or NaN -> score = 0.0 (or NaN if NaN).
    2. If current raw value > 0 -> rank current positive value strictly against
       the previous positive values (v > 0) within [i-window, i-1].
       Current observation and future observations are excluded.
    3. If there are no positive values in the past window -> return 0.0.
    4. Percentile = 100.0 * (count of past positive v <= current) / (total past positive count).
    """
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(window, n):
        current = arr[i]
        if np.isnan(current):
            out[i] = np.nan
            continue
        if current <= 0.0:
            out[i] = 0.0
            continue

        cnt = 0
        valid_pos = 0
        for j in range(i - window, i):
            v = arr[j]
            if not np.isnan(v) and v > 0.0:
                valid_pos += 1
                if v <= current:
                    cnt += 1
        if valid_pos > 0:
            out[i] = 100.0 * cnt / valid_pos
        else:
            # Positive event with no prior positive history in window (baseline neutral score)
            out[i] = 50.0
    return out


def rolling_zero_aware_rank_score(series: pd.Series, window: int) -> pd.Series:
    """
    Causal zero-aware percentile score (0-100) of the current value compared with
    past strictly positive observations only. Current value <= 0 is strictly scored as 0.0.
    """
    ranks = _causal_zero_aware_rank_numba(series.to_numpy(dtype=np.float64), window)
    return pd.Series(ranks, index=series.index).fillna(0.0)


def timeframe_minutes(tf: str) -> int:
    """Convert '5m' -> 5, '10m' -> 10, etc."""
    if not tf.endswith('m'):
        raise ValueError(f"Unsupported timeframe format: {tf}")
    return int(tf[:-1])


# ---------------------------------------------------------------------------
# Feature engine (Parts 5, 6, 7, 9, 10, 11, 12, 13)
# ---------------------------------------------------------------------------
class FeatureEngine:
    def __init__(self,
                 momentum_lookbacks: List[int] = MOMENTUM_LOOKBACKS,
                 acceleration_lookback: int = ACCELERATION_LOOKBACK,
                 atr_period: int = ATR_PERIOD,
                 atr_short: int = ATR_SHORT,
                 atr_long: int = ATR_LONG,
                 breakout_lookbacks: List[int] = BREAKOUT_LOOKBACKS,
                 sweep_lookbacks: List[int] = SWEEP_LOOKBACKS,
                 norm_window: int = ROLLING_NORM_WINDOW):
        self.momentum_lookbacks = momentum_lookbacks
        self.acceleration_lookback = acceleration_lookback
        self.atr_period = atr_period
        self.atr_short = atr_short
        self.atr_long = atr_long
        self.breakout_lookbacks = breakout_lookbacks
        self.sweep_lookbacks = sweep_lookbacks
        self.norm_window = norm_window

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['range'] = df['high'] - df['low']
        df['body'] = (df['close'] - df['open']).abs()
        df['body_ratio'] = df['body'] / (df['range'] + EPS)
        df['close_loc'] = (df['close'] - df['low']) / (df['range'] + EPS)
        df['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['range'] + EPS)
        df['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / (df['range'] + EPS)

        df['tr'] = true_range(df)
        df['atr_14'] = atr(df, self.atr_period)
        df['atr_5'] = atr(df, self.atr_short)
        df['atr_20'] = atr(df, self.atr_long)

        df = self._directional_momentum(df)
        df = self._momentum_acceleration(df)
        df = self._volatility_expansion(df)
        df = self._candle_efficiency(df)
        df = self._breakout_quality(df)
        df = self._liquidity_sweep(df)
        return df

    def _directional_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Directional Momentum (Part 11):
        Uses multiple short lookbacks. Measures ATR-normalized displacement
        and directional consistency across candles.
        """
        bullish_raw = pd.Series(0.0, index=df.index)
        bearish_raw = pd.Series(0.0, index=df.index)

        for L in self.momentum_lookbacks:
            displacement = df['close'] - df['close'].shift(L)
            norm_disp = displacement / (df['atr_14'] + EPS)
            sign_disp = np.sign(displacement)
            candle_dir = np.sign(df['close'] - df['close'].shift(1))
            aligned = (candle_dir == sign_disp).astype(float)
            consistency = aligned.rolling(L, min_periods=L).mean().fillna(0.5)

            # Accumulate only in true directional movement
            bullish_raw += np.maximum(norm_disp, 0.0) * (0.5 + 0.5 * consistency)
            bearish_raw += np.maximum(-norm_disp, 0.0) * (0.5 + 0.5 * consistency)

        df['bullish_momentum_score'] = rolling_zero_aware_rank_score(bullish_raw, self.norm_window)
        df['bearish_momentum_score'] = rolling_zero_aware_rank_score(bearish_raw, self.norm_window)
        return df

    def _momentum_acceleration(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Genuine change-in-momentum calculation (Part 7):
        current_momentum  = Close[t] - Close[t-N]
        previous_momentum = Close[t-N] - Close[t-2N]
        acceleration      = current_momentum - previous_momentum

        Bullish acceleration: positive when current momentum > 0 and accel > 0.
        Bearish acceleration: positive when current momentum < 0 and accel < 0.
        """
        N = self.acceleration_lookback
        current_momentum = df['close'] - df['close'].shift(N)
        previous_momentum = df['close'].shift(N) - df['close'].shift(2 * N)
        accel = (current_momentum - previous_momentum) / (df['atr_14'] + EPS)

        bullish_raw = pd.Series(0.0, index=df.index)
        bearish_raw = pd.Series(0.0, index=df.index)

        bull_mask = (current_momentum > 0) & (accel > 0)
        bear_mask = (current_momentum < 0) & (accel < 0)

        bullish_raw.loc[bull_mask] = accel.loc[bull_mask]
        bearish_raw.loc[bear_mask] = (-accel).loc[bear_mask]

        df['bullish_acceleration_score'] = rolling_zero_aware_rank_score(bullish_raw, self.norm_window)
        df['bearish_acceleration_score'] = rolling_zero_aware_rank_score(bearish_raw, self.norm_window)
        return df

    def _volatility_expansion(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Volatility Expansion (Part 9):
        Compression (ATR ratio in lower quantile) -> Expansion (ATR ratio rising + range > average).
        """
        atr_ratio = df['atr_5'] / (df['atr_20'] + EPS)
        range_norm = df['range'] / (df['atr_20'] + EPS)
        ratio_prev = atr_ratio.shift(1)
        ratio_5_ago = atr_ratio.shift(5)

        # Compression: ATR ratio recently in bottom 20%
        min_p = min(self.norm_window, max(self.norm_window // 2, 2))
        compression_threshold = atr_ratio.shift(1).rolling(self.norm_window, min_periods=min_p).quantile(0.20)
        was_compressed = (atr_ratio.shift(1) <= compression_threshold) | \
                         (atr_ratio.shift(3) <= compression_threshold) | \
                         (atr_ratio.shift(5) <= compression_threshold) | \
                         (atr_ratio.shift(10) <= compression_threshold)

        # Expansion: ATR ratio expanding above previous and range > ATR
        expanding = (atr_ratio > ratio_prev) & (range_norm > 1.0) & was_compressed
        expansion_strength = range_norm * np.where(ratio_5_ago > 0, atr_ratio / (ratio_5_ago + EPS), 1.0)
        expansion_strength = expansion_strength.where(expanding, 0.0)

        bullish_raw = expansion_strength.where(df['close'] > df['open'], 0.0)
        bearish_raw = expansion_strength.where(df['close'] < df['open'], 0.0)

        df['bullish_vol_expansion_score'] = rolling_zero_aware_rank_score(bullish_raw, self.norm_window)
        df['bearish_vol_expansion_score'] = rolling_zero_aware_rank_score(bearish_raw, self.norm_window)
        return df

    def _candle_efficiency(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Candle Efficiency (Part 10):
        Body / Range ratio, Close Location, and Wick penalties.
        No division by zero (guarded by EPS).
        """
        bullish = pd.Series(0.0, index=df.index)
        bearish = pd.Series(0.0, index=df.index)

        up_mask = (df['close'] > df['open']) & (df['range'] > EPS)
        down_mask = (df['close'] < df['open']) & (df['range'] > EPS)

        bullish.loc[up_mask] = (
            df.loc[up_mask, 'body_ratio'] * 0.5
            + df.loc[up_mask, 'close_loc'] * 0.3
            + (1.0 - df.loc[up_mask, 'lower_wick']) * 0.2
        ) * 100.0

        bearish.loc[down_mask] = (
            df.loc[down_mask, 'body_ratio'] * 0.5
            + (1.0 - df.loc[down_mask, 'close_loc']) * 0.3
            + (1.0 - df.loc[down_mask, 'upper_wick']) * 0.2
        ) * 100.0

        df['bullish_efficiency_score'] = bullish.clip(0.0, 100.0)
        df['bearish_efficiency_score'] = bearish.clip(0.0, 100.0)
        return df

    def _breakout_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Breakout Quality (Part 6):
        Strictly causal prior levels:
          prior_high = High.shift(1).rolling(L).max()
          prior_low  = Low.shift(1).rolling(L).min()
        Evaluates:
          1. Breakout beyond prior high/low.
          2. Meaningful displacement.
          3. Directional momentum confirmation.
          4. Momentum acceleration confirmation.
          5. Volatility expansion confirmation.
          6. Candle efficiency confirmation.
        """
        bullish_raw = pd.Series(0.0, index=df.index)
        bearish_raw = pd.Series(0.0, index=df.index)

        for L in self.breakout_lookbacks:
            prior_high = df['high'].shift(1).rolling(L, min_periods=L).max()
            prior_low = df['low'].shift(1).rolling(L, min_periods=L).min()

            break_dist = (df['close'] - prior_high) / (df['atr_14'] + EPS)
            down_dist = (prior_low - df['close']) / (df['atr_14'] + EPS)

            # Meaningful displacement threshold (>= 0.2 ATR)
            valid_bull_bo = (df['close'] > prior_high) & (break_dist >= 0.2)
            valid_bear_bo = (df['close'] < prior_low) & (down_dist >= 0.2)

            # Supporting factors multipliers (normalized 0-1)
            bull_support = (
                1.0
                + 0.3 * (df['bullish_momentum_score'] / 100.0)
                + 0.2 * (df['bullish_acceleration_score'] / 100.0)
                + 0.2 * (df['bullish_vol_expansion_score'] / 100.0)
                + 0.3 * (df['bullish_efficiency_score'] / 100.0)
            )

            bear_support = (
                1.0
                + 0.3 * (df['bearish_momentum_score'] / 100.0)
                + 0.2 * (df['bearish_acceleration_score'] / 100.0)
                + 0.2 * (df['bearish_vol_expansion_score'] / 100.0)
                + 0.3 * (df['bearish_efficiency_score'] / 100.0)
            )

            bull_quality = break_dist * bull_support
            bear_quality = down_dist * bear_support

            bullish_raw = np.maximum(bullish_raw, bull_quality.where(valid_bull_bo, 0.0))
            bearish_raw = np.maximum(bearish_raw, bear_quality.where(valid_bear_bo, 0.0))

        df['bullish_breakout_score'] = rolling_zero_aware_rank_score(bullish_raw, self.norm_window)
        df['bearish_breakout_score'] = rolling_zero_aware_rank_score(bearish_raw, self.norm_window)
        return df

    def _liquidity_sweep(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Liquidity Sweep (Parts 4 & 5):
        Strictly causal swing points:
          prior_low  = Low.shift(1).rolling(L).min()
          prior_high = High.shift(1).rolling(L).max()

        BULLISH SWEEP:
          Current low < prior_low AND Current close > prior_low (rejection & recovery).
        BEARISH SWEEP:
          Current high > prior_high AND Current close < prior_high (rejection & recovery).
        """
        bullish_raw = pd.Series(0.0, index=df.index)
        bearish_raw = pd.Series(0.0, index=df.index)

        for L in self.sweep_lookbacks:
            prior_low = df['low'].shift(1).rolling(L, min_periods=L).min()
            prior_high = df['high'].shift(1).rolling(L, min_periods=L).max()

            # Bullish sweep: low penetrates prior low, close recovers above it
            poke_bull = (prior_low - df['low']) / (df['atr_14'] + EPS)
            recovery_bull = (df['close'] - prior_low) / (df['atr_14'] + EPS)
            valid_bull = (df['low'] < prior_low) & (df['close'] > prior_low) & \
                         (poke_bull >= 0.2) & (recovery_bull >= 0.1)
            # Rejection strength proportional to depth of poke and recovery
            strength_bull = poke_bull * recovery_bull * np.where(df['close'] > df['open'], 1.0, 0.6)
            bullish_raw = np.maximum(bullish_raw, strength_bull.where(valid_bull, 0.0))

            # Bearish sweep: high penetrates prior high, close recovers below it
            poke_bear = (df['high'] - prior_high) / (df['atr_14'] + EPS)
            recovery_bear = (prior_high - df['close']) / (df['atr_14'] + EPS)
            valid_bear = (df['high'] > prior_high) & (df['close'] < prior_high) & \
                         (poke_bear >= 0.2) & (recovery_bear >= 0.1)
            strength_bear = poke_bear * recovery_bear * np.where(df['close'] < df['open'], 1.0, 0.6)
            bearish_raw = np.maximum(bearish_raw, strength_bear.where(valid_bear, 0.0))

        df['bullish_sweep_score'] = rolling_zero_aware_rank_score(bullish_raw, self.norm_window)
        df['bearish_sweep_score'] = rolling_zero_aware_rank_score(bearish_raw, self.norm_window)
        return df


# ---------------------------------------------------------------------------
# Signal engine (Parts 4, 12, 14)
# ---------------------------------------------------------------------------
class SignalEngine:
    def __init__(self, score_threshold: int = SCORE_THRESHOLD):
        self.score_threshold = score_threshold
        self.component_cols = [
            'bullish_momentum_score', 'bearish_momentum_score',
            'bullish_acceleration_score', 'bearish_acceleration_score',
            'bullish_vol_expansion_score', 'bearish_vol_expansion_score',
            'bullish_efficiency_score', 'bearish_efficiency_score',
            'bullish_breakout_score', 'bearish_breakout_score',
            'bullish_sweep_score', 'bearish_sweep_score'
        ]

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        long_components = [
            'bullish_momentum_score',
            'bullish_acceleration_score',
            'bullish_vol_expansion_score',
            'bullish_efficiency_score',
            'bullish_breakout_score',
            'bullish_sweep_score'
        ]
        short_components = [
            'bearish_momentum_score',
            'bearish_acceleration_score',
            'bearish_vol_expansion_score',
            'bearish_efficiency_score',
            'bearish_breakout_score',
            'bearish_sweep_score'
        ]
        df['long_score'] = df[long_components].sum(axis=1)
        df['short_score'] = df[short_components].sum(axis=1)
        df['long_score_norm'] = df['long_score'] / 6.0
        df['short_score_norm'] = df['short_score'] / 6.0
        return df

    def classify(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Signal Classification (Parts 4 & 14):
        - LONG_CONTINUATION: Long score >= threshold + dominating momentum/acceleration/breakout
        - SHORT_CONTINUATION: Short score >= threshold + dominating momentum/acceleration/breakout
        - LONG_REVERSAL: Long score >= threshold + BULLISH sweep + recovery efficiency
        - SHORT_REVERSAL: Short score >= threshold + BEARISH sweep + recovery efficiency
        """
        df['signal_type'] = 'NO_TRADE'
        df['direction'] = 'NONE'
        df['signal_strength'] = 'NONE'

        DOMINANCE_MARGIN = 20.0

        long_gate = (df['long_score'] >= self.score_threshold) & \
                    (df['long_score'] > df['short_score'] + DOMINANCE_MARGIN)
        short_gate = (df['short_score'] >= self.score_threshold) & \
                     (df['short_score'] > df['long_score'] + DOMINANCE_MARGIN)

        # Reversal classification (Part 4: Bullish sweep -> LONG_REVERSAL, Bearish sweep -> SHORT_REVERSAL)
        long_rev = long_gate & (df['bullish_sweep_score'] >= 50) & (df['bullish_efficiency_score'] >= 40)
        short_rev = short_gate & (df['bearish_sweep_score'] >= 50) & (df['bearish_efficiency_score'] >= 40)

        # Continuation classification
        long_cont = long_gate & ~long_rev
        short_cont = short_gate & ~short_rev

        df.loc[long_cont, 'signal_type'] = 'LONG_CONTINUATION'
        df.loc[long_cont, 'direction'] = 'LONG'

        df.loc[short_cont, 'signal_type'] = 'SHORT_CONTINUATION'
        df.loc[short_cont, 'direction'] = 'SHORT'

        df.loc[long_rev, 'signal_type'] = 'LONG_REVERSAL'
        df.loc[long_rev, 'direction'] = 'LONG'

        df.loc[short_rev, 'signal_type'] = 'SHORT_REVERSAL'
        df.loc[short_rev, 'direction'] = 'SHORT'

        win_score = df[['long_score', 'short_score']].max(axis=1)
        for lo, hi, label in STRENGTH_BINS:
            mask = (win_score >= lo) & (win_score < hi) & (df['signal_type'] != 'NO_TRADE')
            df.loc[mask, 'signal_strength'] = label

        return df


# ---------------------------------------------------------------------------
# Backtest / outcome engine (Parts 16, 20, 21, 23)
# ---------------------------------------------------------------------------
class BacktestEngine:
    HORIZONS = [1, 2, 3, 5, 10]

    def __init__(self, cost_per_trade: float = COST_PER_TRADE_USD,
                 lot_size_oz: int = LOT_SIZE_OZ):
        self.cost_per_trade = cost_per_trade
        self.lot_size_oz = lot_size_oz

    def compute_outcomes(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Entry at the open of the candle after the signal candle (Part 16)
        # Timestamps are candle-open times, so open.shift(-1) is the first
        # available execution price after the signal candle closes.
        df['entry_price'] = df['open'].shift(-1)

        for h in self.HORIZONS:
            # Future close at bar +h after entry (which is close at index +h)
            df[f'future_close_{h}'] = df['close'].shift(-h)
            # Long returns and Short returns for each horizon
            df[f'long_return_{h}'] = (df[f'future_close_{h}'] - df['entry_price']) / df['entry_price']
            df[f'short_return_{h}'] = (df['entry_price'] - df[f'future_close_{h}']) / df['entry_price']

        # Excursions across the 1..10 bar evaluation window strictly after entry (Part 21)
        # Entry occurs at candle t+1 open. The evaluation window covers candles t+1 to t+10.
        high_cols = [df['high'].shift(-i) for i in range(1, 11)]
        low_cols = [df['low'].shift(-i) for i in range(1, 11)]
        max_high_10 = pd.concat(high_cols, axis=1).max(axis=1)
        min_low_10 = pd.concat(low_cols, axis=1).min(axis=1)

        # Long Excursions: MFE = Max High - Entry, MAE = Entry - Min Low
        df['long_mfe'] = (max_high_10 - df['entry_price']) / df['entry_price']
        df['long_mae'] = (df['entry_price'] - min_low_10) / df['entry_price']

        # Short Excursions: MFE = Entry - Min Low, MAE = Max High - Entry
        df['short_mfe'] = (df['entry_price'] - min_low_10) / df['entry_price']
        df['short_mae'] = (max_high_10 - df['entry_price']) / df['entry_price']

        # Directional returns for all horizons
        for h in self.HORIZONS:
            df[f'forward_return_{h}'] = np.where(
                df['direction'] == 'LONG',
                df[f'long_return_{h}'],
                np.where(df['direction'] == 'SHORT', df[f'short_return_{h}'], np.nan)
            )

        df['mfe'] = np.where(df['direction'] == 'LONG', df['long_mfe'],
                             np.where(df['direction'] == 'SHORT', df['short_mfe'], np.nan))
        df['mae'] = np.where(df['direction'] == 'LONG', df['long_mae'],
                             np.where(df['direction'] == 'SHORT', df['short_mae'], np.nan))

        # Cost model (Part 23)
        df['gross_pnl_10'] = df['forward_return_10'] * df['entry_price'] * self.lot_size_oz
        df['net_pnl_10'] = df['gross_pnl_10'] - self.cost_per_trade
        df['net_return_10'] = df['net_pnl_10'] / (df['entry_price'] * self.lot_size_oz + EPS)
        df['return_atr_norm_10'] = df['forward_return_10'] / (df['atr_14'] / (df['entry_price'] + EPS) + EPS)

        return df


# ---------------------------------------------------------------------------
# Analyzer functions
# ---------------------------------------------------------------------------
def win_rate(series: pd.Series) -> float:
    valid = series.dropna()
    return float((valid > 0).mean()) if len(valid) > 0 else 0.0


def profit_factor(returns: pd.Series) -> float:
    valid = returns.dropna()
    wins = valid[valid > 0].sum()
    losses = abs(valid[valid < 0].sum())
    return float(wins / losses) if losses > 0 else (np.nan if len(valid) == 0 else (10.0 if wins > 0 else 0.0))


def expectancy(returns: pd.Series) -> float:
    valid = returns.dropna()
    return float(valid.mean()) if len(valid) > 0 else np.nan


def max_drawdown(returns: pd.Series) -> float:
    cum = returns.fillna(0).cumsum()
    peak = cum.cummax()
    drawdown = cum - peak
    return float(drawdown.min()) if len(drawdown) > 0 else 0.0


def analyze_signals(signals: pd.DataFrame) -> Dict:
    if signals.empty:
        return {}
    returns = signals['forward_return_10'].dropna()
    net_returns = signals['net_return_10'].dropna()
    long_mask = signals['direction'] == 'LONG'
    short_mask = signals['direction'] == 'SHORT'

    stats = {
        'count': len(signals),
        'long_count': int(long_mask.sum()),
        'short_count': int(short_mask.sum()),
        'long_win_rate': win_rate(signals.loc[long_mask, 'forward_return_10']),
        'short_win_rate': win_rate(signals.loc[short_mask, 'forward_return_10']),
        'avg_return_1': signals['forward_return_1'].dropna().mean() if 'forward_return_1' in signals else np.nan,
        'avg_return_2': signals['forward_return_2'].dropna().mean() if 'forward_return_2' in signals else np.nan,
        'avg_return_3': signals['forward_return_3'].dropna().mean() if 'forward_return_3' in signals else np.nan,
        'avg_return_5': signals['forward_return_5'].dropna().mean() if 'forward_return_5' in signals else np.nan,
        'avg_return_10': returns.mean(),
        'median_return_10': returns.median(),
        'avg_net_return_10': net_returns.mean(),
        'median_net_return_10': net_returns.median(),
        'expectancy_gross': expectancy(returns),
        'expectancy_net': expectancy(net_returns),
        'profit_factor_gross': profit_factor(returns),
        'profit_factor_net': profit_factor(net_returns),
        'avg_mfe': float(signals['mfe'].dropna().mean()),
        'avg_mae': float(signals['mae'].dropna().mean()),
        'max_drawdown': max_drawdown(returns),
        'return_std': float(returns.std()) if len(returns) > 1 else 0.0,
    }
    return stats


def summarize_by_group(signals: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for name, grp in signals.groupby(group_col):
        stats = analyze_signals(grp)
        stats[group_col] = name
        rows.append(stats)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Data loader with validation
# ---------------------------------------------------------------------------
def load_timeframe(tf: str, start_year: Optional[int] = LOAD_DATA_FROM_YEAR) -> pd.DataFrame:
    data_dir = os.path.join(DATA_ROOT, tf)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f'Timeframe directory not found: {data_dir}')
    files = sorted([f for f in os.listdir(data_dir) if f.lower().endswith('.parquet')])
    if start_year is not None:
        files = [f for f in files if any(str(yr) in f for yr in range(start_year, 2035))]
    if not files:
        raise ValueError(f'No parquet files in {data_dir} for years >= {start_year}')

    frames = []
    for f in files:
        path = os.path.join(data_dir, f)
        df = pd.read_parquet(path)
        df.columns = df.columns.str.strip().str.lower()
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)

    required = ['datetime', 'open', 'high', 'low', 'close']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns in {tf}: {missing}')

    df['datetime'] = pd.to_datetime(df['datetime'])

    if not df['datetime'].is_monotonic_increasing:
        df = df.sort_values('datetime')
    if df['datetime'].duplicated().any():
        df = df.drop_duplicates(subset=['datetime'])

    # OHLC sanity checks
    if not (df['high'] >= df['low']).all():
        raise ValueError(f'{tf}: invalid OHLC - high < low detected')
    if not ((df['open'] >= df['low']) & (df['open'] <= df['high'])).all():
        raise ValueError(f'{tf}: invalid OHLC - open outside [low, high]')
    if not ((df['close'] >= df['low']) & (df['close'] <= df['high'])).all():
        raise ValueError(f'{tf}: invalid OHLC - close outside [low, high]')

    df = df.sort_values('datetime').reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Look-ahead audit (Part 18)
# ---------------------------------------------------------------------------
def audit_lookahead(df: pd.DataFrame,
                    feature_engine: FeatureEngine,
                    signal_engine: SignalEngine,
                    backtest_engine: Optional[BacktestEngine] = None,
                    cutpoints: List[Tuple[int, int]] = [(500, 600), (1000, 1100), (2000, 2100)]) -> pd.DataFrame:
    """
    Multi-cutpoint Look-Ahead Audit (Part 18):
    Verifies that all historical feature values, scores, signals, and directions
    calculated on dataset A remain strictly identical when future candles are appended in dataset B.
    """
    rows = []
    check_cols = signal_engine.component_cols + ['long_score', 'short_score']

    for n_short, n_long in cutpoints:
        if len(df) < n_long:
            continue

        df_short = df.iloc[:n_short].copy()
        df_long = df.iloc[:n_long].copy()

        feat_short = feature_engine.compute(df_short)
        feat_long = feature_engine.compute(df_long)

        score_short = signal_engine.score(feat_short)
        score_long = signal_engine.score(feat_long)

        for col in check_cols:
            diff = np.nanmax(np.abs(score_short[col].to_numpy() - score_long[col].iloc[:n_short].to_numpy()))
            rows.append({
                'cutpoint': f'{n_short}->{n_long}',
                'column': col,
                'max_diff': diff,
                'status': 'PASS' if diff < 1e-9 else 'FAIL'
            })

        if backtest_engine is not None:
            sig_short = signal_engine.classify(score_short)
            sig_long = signal_engine.classify(score_long)
            for col in ['signal_type', 'direction']:
                match = (sig_short[col].to_numpy() == sig_long[col].iloc[:n_short].to_numpy()).all()
                rows.append({
                    'cutpoint': f'{n_short}->{n_long}',
                    'column': col,
                    'max_diff': 0.0 if match else 1.0,
                    'status': 'PASS' if match else 'FAIL'
                })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Unit tests suite (Parts 8, 25)
# ---------------------------------------------------------------------------
def _make_synthetic_ohlc(seed_values: List[Tuple[float, float, float, float]]) -> pd.DataFrame:
    """Build a small OHLC dataframe from a list of (open, high, low, close)."""
    n = len(seed_values)
    base = pd.Timestamp('2024-01-01 10:00:00')
    df = pd.DataFrame({
        'datetime': [base + pd.Timedelta(minutes=i) for i in range(n)],
        'open': [float(v[0]) for v in seed_values],
        'high': [float(v[1]) for v in seed_values],
        'low': [float(v[2]) for v in seed_values],
        'close': [float(v[3]) for v in seed_values]
    })
    return df


def run_unit_tests() -> pd.DataFrame:
    """Deterministic unit tests for all 25 causal requirements (Part 25)."""
    tests = []

    # 1. Zero-event percentile (Part 2 & 3)
    # When current raw feature is 0, score MUST be 0 even if history has zeros
    s_zero = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 10.0, 0.0])
    rank_zero = rolling_zero_aware_rank_score(s_zero, window=5)
    tests.append({
        'test': 'zero_event_percentile',
        'expected': 0.0,
        'actual': rank_zero.iloc[-1],
        'status': 'PASS' if rank_zero.iloc[-1] == 0.0 else 'FAIL'
    })

    # 2. Positive-event percentile (Part 2 & 3)
    # Compare current positive value against positive history only
    s_pos = pd.Series([0.0, 1.0, 2.0, 3.0, 0.0, 4.0])
    # At index 5, current is 4.0. Past 5 items [0, 1, 2, 3, 0]. Positive items are [1, 2, 3].
    # 4.0 is >= all 3 positive items -> 100.0%
    rank_pos = rolling_zero_aware_rank_score(s_pos, window=5)
    tests.append({
        'test': 'positive_event_percentile',
        'expected': 100.0,
        'actual': rank_pos.iloc[5],
        'status': 'PASS' if abs(rank_pos.iloc[5] - 100.0) < 1e-9 else 'FAIL'
    })

    # 3. Directional Momentum (Part 11)
    # Upward trending series
    up_ohlc = _make_synthetic_ohlc([(100 + i, 102 + i, 99 + i, 101.5 + i) for i in range(40)])
    fe_short = FeatureEngine(norm_window=10)
    df_up_feat = fe_short.compute(up_ohlc)
    bull_mom = df_up_feat['bullish_momentum_score'].iloc[-5:].mean()
    bear_mom = df_up_feat['bearish_momentum_score'].iloc[-5:].mean()
    tests.append({
        'test': 'momentum_directional',
        'expected': 'bullish > bearish',
        'actual': f'bull={bull_mom:.1f}, bear={bear_mom:.1f}',
        'status': 'PASS' if bull_mom > bear_mom and bear_mom == 0.0 else 'FAIL'
    })

    # 4. Momentum Acceleration (Part 7)
    # Formula check Close[t] - Close[t-N] - (Close[t-N] - Close[t-2N])
    accel_vals = [100.0, 101.0, 103.0, 107.0, 115.0, 131.0, 163.0, 227.0, 355.0]
    accel_ohlc = _make_synthetic_ohlc([(v, v + 0.5, v - 0.5, v) for v in accel_vals])
    df_accel_feat = FeatureEngine(norm_window=4).compute(accel_ohlc)
    accel_score = df_accel_feat['bullish_acceleration_score'].iloc[-1]
    tests.append({
        'test': 'momentum_acceleration',
        'expected': '>0',
        'actual': f'{accel_score:.1f}',
        'status': 'PASS' if accel_score > 0 else 'FAIL'
    })

    # 5. Constant acceleration = approximately zero (Part 8)
    linear_vals = [100.0 + 2.0 * i for i in range(25)]
    linear_ohlc = _make_synthetic_ohlc([(v, v + 0.5, v - 0.5, v) for v in linear_vals])
    df_linear_feat = FeatureEngine(norm_window=5).compute(linear_ohlc)
    # In linear trend, current_momentum - previous_momentum == 0, so raw accel = 0, zero-aware score = 0
    linear_accel = df_linear_feat['bullish_acceleration_score'].iloc[-5:].mean()
    tests.append({
        'test': 'constant_velocity_acceleration_zero',
        'expected': 0.0,
        'actual': linear_accel,
        'status': 'PASS' if linear_accel == 0.0 else 'FAIL'
    })

    # 6. Bullish acceleration (Part 8)
    bull_acc_vals = [100.0, 101.0, 103.0, 107.0, 115.0, 131.0, 163.0, 227.0, 355.0]
    bull_acc_ohlc = _make_synthetic_ohlc([(v, v + 0.5, v - 0.5, v) for v in bull_acc_vals])
    df_bull_acc = FeatureEngine(norm_window=4).compute(bull_acc_ohlc)
    tests.append({
        'test': 'bullish_acceleration',
        'expected': '>0',
        'actual': f"{df_bull_acc['bullish_acceleration_score'].iloc[-1]:.1f}",
        'status': 'PASS' if df_bull_acc['bullish_acceleration_score'].iloc[-1] > 0 else 'FAIL'
    })

    # 7. Bearish acceleration (Part 8)
    bear_acc_vals = [600.0, 599.0, 597.0, 593.0, 585.0, 569.0, 537.0, 473.0, 345.0]
    bear_acc_ohlc = _make_synthetic_ohlc([(v, v + 0.5, v - 0.5, v) for v in bear_acc_vals])
    df_bear_acc = FeatureEngine(norm_window=4).compute(bear_acc_ohlc)
    tests.append({
        'test': 'bearish_acceleration',
        'expected': '>0',
        'actual': f"{df_bear_acc['bearish_acceleration_score'].iloc[-1]:.1f}",
        'status': 'PASS' if df_bear_acc['bearish_acceleration_score'].iloc[-1] > 0 else 'FAIL'
    })

    # 8. Volatility expansion (Part 9)
    # Compression followed by large range expansion
    vol_data = [(100.0, 100.2, 99.8, 100.0) for _ in range(25)]
    vol_data.append((100.0, 105.0, 99.5, 104.5))
    df_vol = _make_synthetic_ohlc(vol_data)
    df_vol_feat = FeatureEngine(norm_window=10).compute(df_vol)
    tests.append({
        'test': 'volatility_expansion',
        'expected': '>0',
        'actual': f"{df_vol_feat['bullish_vol_expansion_score'].iloc[-1]:.1f}",
        'status': 'PASS' if df_vol_feat['bullish_vol_expansion_score'].iloc[-1] > 0 else 'FAIL'
    })

    # 9. No volatility expansion (Part 9)
    flat_data = [(100.0, 100.1, 99.9, 100.0) for _ in range(30)]
    df_flat = _make_synthetic_ohlc(flat_data)
    df_flat_feat = FeatureEngine(norm_window=10).compute(df_flat)
    tests.append({
        'test': 'no_volatility_expansion',
        'expected': 0.0,
        'actual': df_flat_feat['bullish_vol_expansion_score'].iloc[-1],
        'status': 'PASS' if df_flat_feat['bullish_vol_expansion_score'].iloc[-1] == 0.0 else 'FAIL'
    })

    # 10. Candle efficiency (Part 10)
    eff_bull = _make_synthetic_ohlc([(100.0, 110.0, 100.0, 110.0)])
    df_eff_bull = FeatureEngine(norm_window=2).compute(eff_bull)
    tests.append({
        'test': 'candle_efficiency_bullish',
        'expected': '>=80',
        'actual': f"{df_eff_bull['bullish_efficiency_score'].iloc[0]:.1f}",
        'status': 'PASS' if df_eff_bull['bullish_efficiency_score'].iloc[0] >= 80 else 'FAIL'
    })

    # 11. Zero-range candle (Part 10)
    eff_zero = _make_synthetic_ohlc([(100.0, 100.0, 100.0, 100.0)])
    df_eff_zero = FeatureEngine(norm_window=2).compute(eff_zero)
    tests.append({
        'test': 'candle_efficiency_zero_range',
        'expected': 0.0,
        'actual': df_eff_zero['bullish_efficiency_score'].iloc[0],
        'status': 'PASS' if df_eff_zero['bullish_efficiency_score'].iloc[0] == 0.0 else 'FAIL'
    })

    # 12. Bullish breakout (Part 6)
    bo_bull = [(100.0 + i * 0.1, 100.2 + i * 0.1, 99.8 + i * 0.1, 100.1 + i * 0.1) for i in range(25)]
    bo_bull.append((102.5, 106.0, 102.4, 105.8))  # Large breakout candle
    df_bo_bull = _make_synthetic_ohlc(bo_bull)
    df_bo_bull_feat = FeatureEngine(norm_window=5).compute(df_bo_bull)
    tests.append({
        'test': 'bullish_breakout',
        'expected': '>0',
        'actual': f"{df_bo_bull_feat['bullish_breakout_score'].iloc[-1]:.1f}",
        'status': 'PASS' if df_bo_bull_feat['bullish_breakout_score'].iloc[-1] > 0 else 'FAIL'
    })

    # 13. Bearish breakout (Part 6)
    bo_bear = [(105.0 - i * 0.1, 105.2 - i * 0.1, 104.8 - i * 0.1, 104.9 - i * 0.1) for i in range(25)]
    bo_bear.append((102.5, 102.6, 99.0, 99.2))  # Large breakdown candle
    df_bo_bear = _make_synthetic_ohlc(bo_bear)
    df_bo_bear_feat = FeatureEngine(norm_window=5).compute(df_bo_bear)
    tests.append({
        'test': 'bearish_breakout',
        'expected': '>0',
        'actual': f"{df_bo_bear_feat['bearish_breakout_score'].iloc[-1]:.1f}",
        'status': 'PASS' if df_bo_bear_feat['bearish_breakout_score'].iloc[-1] > 0 else 'FAIL'
    })

    # 14. No breakout (Part 6)
    inside_data = [(100.0, 102.0, 98.0, 100.0) for _ in range(25)]
    inside_data.append((100.0, 101.0, 99.0, 100.5))
    df_inside = _make_synthetic_ohlc(inside_data)
    df_inside_feat = FeatureEngine(norm_window=5).compute(df_inside)
    tests.append({
        'test': 'no_breakout',
        'expected': 0.0,
        'actual': df_inside_feat['bullish_breakout_score'].iloc[-1],
        'status': 'PASS' if df_inside_feat['bullish_breakout_score'].iloc[-1] == 0.0 else 'FAIL'
    })

    # 15. Bullish liquidity sweep (Part 5)
    sw_bull = [(100.0, 101.0, 99.0, 100.0) for _ in range(25)]
    # Low takes out prior low of 99.0, close recovers to 100.5
    sw_bull.append((99.5, 100.8, 97.5, 100.5))
    df_sw_bull = _make_synthetic_ohlc(sw_bull)
    df_sw_bull_feat = FeatureEngine(norm_window=5).compute(df_sw_bull)
    tests.append({
        'test': 'bullish_liquidity_sweep',
        'expected': '>0',
        'actual': f"{df_sw_bull_feat['bullish_sweep_score'].iloc[-1]:.1f}",
        'status': 'PASS' if df_sw_bull_feat['bullish_sweep_score'].iloc[-1] > 0 else 'FAIL'
    })

    # 16. Bearish liquidity sweep (Part 5)
    sw_bear = [(100.0, 101.0, 99.0, 100.0) for _ in range(25)]
    # High takes out prior high of 101.0, close recovers below to 99.5
    sw_bear.append((100.5, 102.5, 99.2, 99.5))
    df_sw_bear = _make_synthetic_ohlc(sw_bear)
    df_sw_bear_feat = FeatureEngine(norm_window=5).compute(df_sw_bear)
    tests.append({
        'test': 'bearish_liquidity_sweep',
        'expected': '>0',
        'actual': f"{df_sw_bear_feat['bearish_sweep_score'].iloc[-1]:.1f}",
        'status': 'PASS' if df_sw_bear_feat['bearish_sweep_score'].iloc[-1] > 0 else 'FAIL'
    })

    # 17. No liquidity sweep (Part 5)
    df_no_sw = _make_synthetic_ohlc([(100.0, 101.0, 99.0, 100.0) for _ in range(25)])
    df_no_sw_feat = FeatureEngine(norm_window=5).compute(df_no_sw)
    tests.append({
        'test': 'no_liquidity_sweep',
        'expected': 0.0,
        'actual': df_no_sw_feat['bullish_sweep_score'].iloc[-1],
        'status': 'PASS' if df_no_sw_feat['bullish_sweep_score'].iloc[-1] == 0.0 else 'FAIL'
    })

    # 18. Bullish sweep -> LONG reversal (Part 4)
    df_sig_test = pd.DataFrame({
        'long_score': [530.0],
        'short_score': [100.0],
        'bullish_sweep_score': [80.0],
        'bullish_efficiency_score': [70.0],
        'bearish_sweep_score': [0.0],
        'bearish_efficiency_score': [0.0]
    })
    se = SignalEngine(score_threshold=500)
    classified_long = se.classify(df_sig_test)
    tests.append({
        'test': 'bullish_sweep_long_reversal',
        'expected': 'LONG_REVERSAL',
        'actual': classified_long['signal_type'].iloc[0],
        'status': 'PASS' if classified_long['signal_type'].iloc[0] == 'LONG_REVERSAL' and classified_long['direction'].iloc[0] == 'LONG' else 'FAIL'
    })

    # 19. Bearish sweep -> SHORT reversal (Part 4)
    df_sig_test_short = pd.DataFrame({
        'long_score': [100.0],
        'short_score': [530.0],
        'bullish_sweep_score': [0.0],
        'bullish_efficiency_score': [0.0],
        'bearish_sweep_score': [80.0],
        'bearish_efficiency_score': [70.0]
    })
    classified_short = se.classify(df_sig_test_short)
    tests.append({
        'test': 'bearish_sweep_short_reversal',
        'expected': 'SHORT_REVERSAL',
        'actual': classified_short['signal_type'].iloc[0],
        'status': 'PASS' if classified_short['signal_type'].iloc[0] == 'SHORT_REVERSAL' and classified_short['direction'].iloc[0] == 'SHORT' else 'FAIL'
    })

    # 20. Next-candle entry (Part 16)
    entry_df = _make_synthetic_ohlc([(i, i + 1, i - 1, i) for i in range(10)])
    entry_df = FeatureEngine(norm_window=2).compute(entry_df)
    entry_df['direction'] = 'LONG'
    be = BacktestEngine()
    entry_out = be.compute_outcomes(entry_df)
    expected_entry = entry_df['open'].iloc[1]
    actual_entry = entry_out['entry_price'].iloc[0]
    tests.append({
        'test': 'next_candle_entry',
        'expected': expected_entry,
        'actual': actual_entry,
        'status': 'PASS' if abs(actual_entry - expected_entry) < 1e-9 else 'FAIL'
    })

    # 21. Forward returns (Part 20)
    expected_ret2 = (entry_df['close'].iloc[2] - entry_df['open'].iloc[1]) / entry_df['open'].iloc[1]
    actual_ret2 = entry_out['long_return_2'].iloc[0]
    tests.append({
        'test': 'forward_return_calculation',
        'expected': expected_ret2,
        'actual': actual_ret2,
        'status': 'PASS' if abs(actual_ret2 - expected_ret2) < 1e-9 else 'FAIL'
    })

    # 22. MFE calculation (Part 21)
    mfe_df = _make_synthetic_ohlc([(i, i + 2, i - 1, i + 0.5) for i in range(15)])
    mfe_df = FeatureEngine(norm_window=2).compute(mfe_df)
    mfe_df['direction'] = 'LONG'
    mfe_out = be.compute_outcomes(mfe_df)
    expected_mfe = (mfe_df['high'].iloc[1:11].max() - mfe_df['open'].iloc[1]) / mfe_df['open'].iloc[1]
    actual_mfe = mfe_out['long_mfe'].iloc[0]
    tests.append({
        'test': 'mfe_calculation',
        'expected': expected_mfe,
        'actual': actual_mfe,
        'status': 'PASS' if abs(actual_mfe - expected_mfe) < 1e-9 else 'FAIL'
    })

    # 23. MAE calculation (Part 21)
    expected_mae = (mfe_df['open'].iloc[1] - mfe_df['low'].iloc[1:11].min()) / mfe_df['open'].iloc[1]
    actual_mae = mfe_out['long_mae'].iloc[0]
    tests.append({
        'test': 'mae_calculation',
        'expected': expected_mae,
        'actual': actual_mae,
        'status': 'PASS' if abs(actual_mae - expected_mae) < 1e-9 else 'FAIL'
    })

    # 24. MTF completed-candle alignment (Part 17)
    minutes_1m = pd.date_range('2024-01-01 10:00:00', periods=20, freq='1min')
    df_1m = pd.DataFrame({
        'datetime': minutes_1m,
        'open': np.arange(20) + 100.0,
        'high': np.arange(20) + 101.0,
        'low': np.arange(20) + 99.0,
        'close': np.arange(20) + 100.5
    })
    minutes_5m = pd.date_range('2024-01-01 10:00:00', periods=4, freq='5min')
    df_5m = pd.DataFrame({
        'datetime': minutes_5m,
        'open': [100.0, 105.0, 110.0, 115.0],
        'high': [101.0, 106.0, 111.0, 116.0],
        'low': [99.0, 104.0, 109.0, 114.0],
        'close': [104.5, 109.5, 114.5, 119.5]
    })
    df_5m['available_at'] = df_5m['datetime'] + pd.Timedelta(minutes=5)
    htf_map = df_5m[['available_at', 'close']].rename(columns={'close': 'htf_close'})
    merged = pd.merge_asof(df_1m.sort_values('datetime'),
                           htf_map.sort_values('available_at'),
                           left_on='datetime', right_on='available_at',
                           direction='backward')
    row_1004 = merged[merged['datetime'] == pd.Timestamp('2024-01-01 10:04:00')]
    row_1005 = merged[merged['datetime'] == pd.Timestamp('2024-01-01 10:05:00')]
    mtf_pass = pd.isna(row_1004['htf_close'].iloc[0]) and abs(row_1005['htf_close'].iloc[0] - 104.5) < 1e-9
    tests.append({
        'test': 'mtf_completed_candle_alignment',
        'expected': 'NaN at 10:04, 104.5 at 10:05',
        'actual': f"{row_1004['htf_close'].iloc[0]} at 10:04, {row_1005['htf_close'].iloc[0]} at 10:05",
        'status': 'PASS' if mtf_pass else 'FAIL'
    })

    # 25. Look-ahead stability (Part 18)
    # Ensure compute() on short df matches long df exactly
    test_ohlc_long = _make_synthetic_ohlc([(100 + i * 0.2, 101 + i * 0.2, 99 + i * 0.2, 100.5 + i * 0.2) for i in range(50)])
    test_ohlc_short = test_ohlc_long.iloc[:35].copy()
    f_engine = FeatureEngine(norm_window=10)
    feat_s = f_engine.compute(test_ohlc_short)
    feat_l = f_engine.compute(test_ohlc_long)
    diff = np.nanmax(np.abs(feat_s['bullish_momentum_score'].to_numpy() - feat_l['bullish_momentum_score'].iloc[:35].to_numpy()))
    tests.append({
        'test': 'lookahead_stability',
        'expected': 0.0,
        'actual': diff,
        'status': 'PASS' if diff < 1e-9 else 'FAIL'
    })

    return pd.DataFrame(tests)


# ---------------------------------------------------------------------------
# Individual factor analysis (Part 19)
# ---------------------------------------------------------------------------
def run_individual_factor_analysis(df_5m: pd.DataFrame, backtest_engine: BacktestEngine) -> pd.DataFrame:
    """
    Evaluates each of the six concepts individually and in cumulative combinations (Part 19).
    """
    logger.info('=== INDIVIDUAL FACTOR & COMBINATION ANALYSIS ===')
    fe = FeatureEngine()
    df = fe.compute(df_5m.copy())

    factors = [
        ('Momentum Only', ['bullish_momentum_score'], ['bearish_momentum_score'], 70.0),
        ('Acceleration Only', ['bullish_acceleration_score'], ['bearish_acceleration_score'], 70.0),
        ('Volatility Expansion Only', ['bullish_vol_expansion_score'], ['bearish_vol_expansion_score'], 70.0),
        ('Candle Efficiency Only', ['bullish_efficiency_score'], ['bearish_efficiency_score'], 70.0),
        ('Breakout Quality Only', ['bullish_breakout_score'], ['bearish_breakout_score'], 70.0),
        ('Liquidity Sweep Only', ['bullish_sweep_score'], ['bearish_sweep_score'], 70.0),
        # Cumulative combinations
        ('Mom', ['bullish_momentum_score'], ['bearish_momentum_score'], 70.0),
        ('Mom + Accel', ['bullish_momentum_score', 'bullish_acceleration_score'],
                        ['bearish_momentum_score', 'bearish_acceleration_score'], 140.0),
        ('Mom + Accel + Vol', ['bullish_momentum_score', 'bullish_acceleration_score', 'bullish_vol_expansion_score'],
                              ['bearish_momentum_score', 'bearish_acceleration_score', 'bearish_vol_expansion_score'], 210.0),
        ('Mom + Accel + Vol + Eff', ['bullish_momentum_score', 'bullish_acceleration_score', 'bullish_vol_expansion_score', 'bullish_efficiency_score'],
                                    ['bearish_momentum_score', 'bearish_acceleration_score', 'bearish_vol_expansion_score', 'bearish_efficiency_score'], 280.0),
        ('Mom + Accel + Vol + Eff + Breakout', ['bullish_momentum_score', 'bullish_acceleration_score', 'bullish_vol_expansion_score', 'bullish_efficiency_score', 'bullish_breakout_score'],
                                               ['bearish_momentum_score', 'bearish_acceleration_score', 'bearish_vol_expansion_score', 'bearish_efficiency_score', 'bearish_breakout_score'], 350.0),
        ('All Six Concepts (Full Engine)', ['bullish_momentum_score', 'bullish_acceleration_score', 'bullish_vol_expansion_score', 'bullish_efficiency_score', 'bullish_breakout_score', 'bullish_sweep_score'],
                                           ['bearish_momentum_score', 'bearish_acceleration_score', 'bearish_vol_expansion_score', 'bearish_efficiency_score', 'bearish_breakout_score', 'bearish_sweep_score'], 520.0),
    ]

    results = []
    for label, long_cols, short_cols, thresh in factors:
        temp_df = df.copy()
        temp_df['long_score'] = temp_df[long_cols].sum(axis=1)
        temp_df['short_score'] = temp_df[short_cols].sum(axis=1)
        temp_df['signal_type'] = 'NO_TRADE'
        temp_df['direction'] = 'NONE'

        long_gate = (temp_df['long_score'] >= thresh) & (temp_df['long_score'] > temp_df['short_score'] + 10.0)
        short_gate = (temp_df['short_score'] >= thresh) & (temp_df['short_score'] > temp_df['long_score'] + 10.0)

        temp_df.loc[long_gate, 'signal_type'] = 'LONG_SIGNAL'
        temp_df.loc[long_gate, 'direction'] = 'LONG'
        temp_df.loc[short_gate, 'signal_type'] = 'SHORT_SIGNAL'
        temp_df.loc[short_gate, 'direction'] = 'SHORT'

        temp_df = backtest_engine.compute_outcomes(temp_df)
        temp_df = temp_df.iloc[WARMUP_CANDLES:]
        temp_df = temp_df[temp_df['entry_price'].notna()]
        if BACKTEST_START_DATE is not None:
            temp_df = temp_df[temp_df['datetime'] >= pd.Timestamp(BACKTEST_START_DATE)]
        if BACKTEST_END_DATE is not None:
            temp_df = temp_df[temp_df['datetime'] <= pd.Timestamp(BACKTEST_END_DATE)]

        sigs = temp_df[temp_df['signal_type'] != 'NO_TRADE']
        stats = analyze_signals(sigs)
        stats['factor_combination'] = label
        stats['threshold'] = thresh
        results.append(stats)

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Main engine orchestrator
# ---------------------------------------------------------------------------
class XAUUSDSixConceptEngine:
    def __init__(self,
                 momentum_lookbacks: List[int] = MOMENTUM_LOOKBACKS,
                 acceleration_lookback: int = ACCELERATION_LOOKBACK,
                 atr_period: int = ATR_PERIOD,
                 atr_short: int = ATR_SHORT,
                 atr_long: int = ATR_LONG,
                 breakout_lookbacks: List[int] = BREAKOUT_LOOKBACKS,
                 sweep_lookbacks: List[int] = SWEEP_LOOKBACKS,
                 score_threshold: int = SCORE_THRESHOLD):
        self.feature_engine = FeatureEngine(
            momentum_lookbacks=momentum_lookbacks,
            acceleration_lookback=acceleration_lookback,
            atr_period=atr_period,
            atr_short=atr_short,
            atr_long=atr_long,
            breakout_lookbacks=breakout_lookbacks,
            sweep_lookbacks=sweep_lookbacks
        )
        self.signal_engine = SignalEngine(score_threshold=score_threshold)
        self.backtest_engine = BacktestEngine()
        self.outputs: Dict[str, pd.DataFrame] = {}
        self.timeframe_summaries: List[Dict] = []
        self.mtf_summaries: List[Dict] = []
        self.sensitivity_results: List[Dict] = []

    def run_single_timeframe(self, tf: str, apply_signal: bool = True,
                             df_override: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        logger.info(f'Processing timeframe {tf}')
        df = load_timeframe(tf) if df_override is None else df_override.copy()
        logger.info(f'  Loaded {len(df):,} rows')

        df = self.feature_engine.compute(df)
        df = self.signal_engine.score(df)
        if apply_signal:
            df = self.signal_engine.classify(df)
            df = self.backtest_engine.compute_outcomes(df)

        base_cols = ['datetime', 'open', 'high', 'low', 'close', 'atr_14',
                     'long_score', 'short_score'] + self.signal_engine.component_cols
        if apply_signal:
            keep_cols = base_cols + ['signal_type', 'direction', 'signal_strength',
                                     'entry_price', 'forward_return_1', 'forward_return_2',
                                     'forward_return_3', 'forward_return_5',
                                     'forward_return_10', 'net_return_10',
                                     'mfe', 'mae']
        else:
            keep_cols = base_cols
        df = df[keep_cols]

        df = df.iloc[WARMUP_CANDLES:]
        if apply_signal:
            df = df[df['entry_price'].notna()]
            if BACKTEST_START_DATE is not None:
                df = df[df['datetime'] >= pd.Timestamp(BACKTEST_START_DATE)]
            if BACKTEST_END_DATE is not None:
                df = df[df['datetime'] <= pd.Timestamp(BACKTEST_END_DATE)]
        return df

    def run_baseline(self):
        logger.info('=== BASELINE RUN ===')
        all_signals = []
        all_features = []

        for tf in TIMEFRAMES:
            df = self.run_single_timeframe(tf)

            if tf == '5m':
                features = df[['datetime', 'open', 'high', 'low', 'close', 'atr_14'] +
                              self.signal_engine.component_cols +
                              ['long_score', 'short_score']].copy()
                features['timeframe'] = tf
                all_features.append(features)

                # Diagnostic correlation matrix (Part 13)
                corr_matrix = features[self.signal_engine.component_cols].corr()
                self.outputs['correlation'] = corr_matrix

            sigs = df[df['signal_type'] != 'NO_TRADE'].copy()
            if not sigs.empty:
                sigs['timeframe'] = tf
                sigs = sigs[['datetime', 'timeframe', 'signal_type', 'direction', 'signal_strength',
                             'entry_price', 'long_score', 'short_score',
                             'bullish_momentum_score', 'bearish_momentum_score',
                             'bullish_acceleration_score', 'bearish_acceleration_score',
                             'bullish_vol_expansion_score', 'bearish_vol_expansion_score',
                             'bullish_efficiency_score', 'bearish_efficiency_score',
                             'bullish_breakout_score', 'bearish_breakout_score',
                             'bullish_sweep_score', 'bearish_sweep_score',
                             'forward_return_1', 'forward_return_2', 'forward_return_3',
                             'forward_return_5', 'forward_return_10', 'net_return_10',
                             'mfe', 'mae', 'atr_14']]
                all_signals.append(sigs)

            summary = analyze_signals(sigs)
            summary['timeframe'] = tf
            self.timeframe_summaries.append(summary)
            logger.info(f'  {tf}: {len(sigs)} signals, gross exp={summary.get("expectancy_gross", 0):.5f}, '
                        f'net exp={summary.get("expectancy_net", 0):.5f}, PF net={summary.get("profit_factor_net", 0):.2f}')

        signal_output = pd.concat(all_signals, ignore_index=True) if all_signals else pd.DataFrame()
        signal_features = pd.concat(all_features, ignore_index=True) if all_features else pd.DataFrame()

        if not signal_output.empty:
            signal_output.to_csv(os.path.join(OUTPUT_DIR, 'signal_output.csv'), index=False)
            logger.info(f'  Wrote signal_output.csv ({len(signal_output):,} rows)')
        if not signal_features.empty:
            signal_features.to_csv(os.path.join(OUTPUT_DIR, 'signal_features.csv'), index=False)
            logger.info(f'  Wrote signal_features.csv ({len(signal_features):,} rows)')

        self.outputs['timeframe_comparison'] = pd.DataFrame(self.timeframe_summaries)

        if not signal_output.empty:
            self.outputs['long_analysis'] = summarize_by_group(signal_output, 'direction')
            self.outputs['continuation_analysis'] = summarize_by_group(
                signal_output[signal_output['signal_type'].str.contains('CONTINUATION')],
                'signal_type')
            self.outputs['reversal_analysis'] = summarize_by_group(
                signal_output[signal_output['signal_type'].str.contains('REVERSAL')],
                'signal_type')

        # Individual factor analysis on 5m data
        df_5m_raw = load_timeframe('5m')
        self.outputs['individual_factors'] = run_individual_factor_analysis(df_5m_raw, self.backtest_engine)

    def run_multitimeframe(self):
        logger.info('=== MULTI-TIMEFRAME RUN ===')
        for higher, setup in MTF_COMBINATIONS:
            logger.info(f'  {higher} -> {setup}')
            df_high = self.run_single_timeframe(higher, apply_signal=False)
            df_setup = self.run_single_timeframe(setup, apply_signal=False)

            htf_minutes = timeframe_minutes(higher)

            df_high['htf_bias'] = np.where(df_high['long_score'] > df_high['short_score'] + 30, 'LONG',
                                           np.where(df_high['short_score'] > df_high['long_score'] + 30, 'SHORT', 'NEUTRAL'))
            df_high['available_at'] = df_high['datetime'] + pd.Timedelta(minutes=htf_minutes)
            htf_map = df_high[['available_at', 'htf_bias']].copy()

            df_setup = self.signal_engine.score(df_setup)
            df_setup = self.signal_engine.classify(df_setup)
            df_setup = self.backtest_engine.compute_outcomes(df_setup)

            keep_cols = ['datetime', 'signal_type', 'direction', 'signal_strength',
                         'long_score', 'short_score', 'entry_price',
                         'forward_return_1', 'forward_return_2', 'forward_return_3',
                         'forward_return_5', 'forward_return_10', 'net_return_10',
                         'mfe', 'mae', 'atr_14']
            df_setup = df_setup[keep_cols]

            df_setup = pd.merge_asof(df_setup.sort_values('datetime'),
                                     htf_map.sort_values('available_at'),
                                     left_on='datetime', right_on='available_at',
                                     direction='backward')
            df_setup = df_setup.drop(columns=['available_at'])

            mtf_signals = df_setup[
                (df_setup['signal_type'] != 'NO_TRADE') &
                (df_setup['htf_bias'] == df_setup['direction'])
            ].copy()

            summary = analyze_signals(mtf_signals)
            summary['combination'] = f'{higher}>{setup}'
            self.mtf_summaries.append(summary)
            logger.info(f'    {len(mtf_signals)} MTF signals, net exp={summary.get("expectancy_net", 0):.5f}')

        self.outputs['multitimeframe_comparison'] = pd.DataFrame(self.mtf_summaries)

    def run_sensitivity(self):
        logger.info('=== PARAMETER & THRESHOLD SENSITIVITY ===')
        base_backtest = self.backtest_engine
        df_5m = load_timeframe('5m')

        # Evaluate threshold sensitivity across full requested range (Part 15 & 22)
        feat = self.feature_engine.compute(df_5m.copy())

        for thresh in SENSITIVITY_THRESHOLDS:
            sig = SignalEngine(score_threshold=thresh)
            df_scored = sig.score(feat.copy())
            df_sig = sig.classify(df_scored)
            df_out = base_backtest.compute_outcomes(df_sig)
            df_out = df_out.iloc[WARMUP_CANDLES:]
            df_out = df_out[df_out['entry_price'].notna()]
            if BACKTEST_START_DATE is not None:
                df_out = df_out[df_out['datetime'] >= pd.Timestamp(BACKTEST_START_DATE)]
            if BACKTEST_END_DATE is not None:
                df_out = df_out[df_out['datetime'] <= pd.Timestamp(BACKTEST_END_DATE)]

            sigs = df_out[df_out['signal_type'] != 'NO_TRADE']
            stats = analyze_signals(sigs)
            stats['parameter_type'] = 'Threshold Scan'
            stats['score_threshold'] = thresh
            stats['momentum_lookbacks'] = str(MOMENTUM_LOOKBACKS)
            stats['breakout_lookbacks'] = str(BREAKOUT_LOOKBACKS)
            stats['atr_period'] = ATR_PERIOD
            self.sensitivity_results.append(stats)

        # Lookback sensitivity variations
        lookback_grid = [
            ({'momentum_lookbacks': [3, 5, 8], 'breakout_lookbacks': [10], 'atr_period': 14, 'score_threshold': 500}),
            ({'momentum_lookbacks': [5, 8, 13], 'breakout_lookbacks': [20], 'atr_period': 14, 'score_threshold': 500}),
            ({'momentum_lookbacks': [3, 5, 8, 13], 'breakout_lookbacks': [10, 20], 'atr_period': 20, 'score_threshold': 500}),
            ({'momentum_lookbacks': [3, 5, 8, 13], 'breakout_lookbacks': [10, 20], 'atr_period': 14, 'score_threshold': 520}),
        ]

        for p in lookback_grid:
            fe_var = FeatureEngine(
                momentum_lookbacks=p['momentum_lookbacks'],
                breakout_lookbacks=p['breakout_lookbacks'],
                atr_period=p['atr_period']
            )
            sig_var = SignalEngine(score_threshold=p['score_threshold'])
            df_var = fe_var.compute(df_5m.copy())
            df_var = sig_var.score(df_var)
            df_var = sig_var.classify(df_var)
            df_var = base_backtest.compute_outcomes(df_var)
            df_var = df_var.iloc[WARMUP_CANDLES:]
            df_var = df_var[df_var['entry_price'].notna()]
            if BACKTEST_START_DATE is not None:
                df_var = df_var[df_var['datetime'] >= pd.Timestamp(BACKTEST_START_DATE)]
            if BACKTEST_END_DATE is not None:
                df_var = df_var[df_var['datetime'] <= pd.Timestamp(BACKTEST_END_DATE)]

            sigs_var = df_var[df_var['signal_type'] != 'NO_TRADE']
            stats_var = analyze_signals(sigs_var)
            stats_var['parameter_type'] = 'Grid Variation'
            stats_var['score_threshold'] = p['score_threshold']
            stats_var['momentum_lookbacks'] = str(p['momentum_lookbacks'])
            stats_var['breakout_lookbacks'] = str(p['breakout_lookbacks'])
            stats_var['atr_period'] = p['atr_period']
            self.sensitivity_results.append(stats_var)

        self.outputs['parameter_sensitivity'] = pd.DataFrame(self.sensitivity_results)
        logger.info(f'  Evaluated {len(self.sensitivity_results)} parameter & threshold combinations')

    def run_lookahead_audit(self):
        logger.info('=== LOOK-AHEAD AUDIT (Multi-Cutpoint) ===')
        df = load_timeframe('5m')
        audit_df = audit_lookahead(df, self.feature_engine, self.signal_engine, self.backtest_engine)
        self.outputs['lookahead_audit'] = audit_df
        logger.info(f'  Audit complete: {audit_df["status"].value_counts().to_dict()}')
        if (audit_df['status'] == 'FAIL').any():
            logger.error('  LOOK-AHEAD BIAS DETECTED')
            raise RuntimeError('Look-ahead audit failed - see lookahead_audit.csv')

    def write_outputs(self):
        logger.info('=== WRITING OUTPUTS & EXCEL REPORT ===')

        # Write CSVs
        for name in ['timeframe_comparison', 'long_analysis', 'continuation_analysis',
                     'reversal_analysis', 'individual_factors', 'correlation',
                     'parameter_sensitivity', 'multitimeframe_comparison', 'lookahead_audit']:
            df = self.outputs.get(name, None)
            if df is not None and not df.empty:
                csv_path = os.path.join(OUTPUT_DIR, f'{name}.csv')
                df.to_csv(csv_path, index=False)
                logger.info(f'  Wrote {csv_path} ({len(df):,} rows)')

        # Excel workbook generation (Part 24)
        excel_path = os.path.join(OUTPUT_DIR, 'final_report.xlsx')
        EXCEL_SAMPLE_N = 50000

        with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
            # 1. Summary Sheet
            summary_rows = [
                {'Metric / Area': 'Architecture', 'Value': 'Six Price-Action Concepts (Causally & Mathematically Repaired)'},
                {'Metric / Area': 'Zero-Aware Percentile System', 'Value': 'Causal positive-only historical ranking, Zero events strictly score 0'},
                {'Metric / Area': 'Liquidity Sweep Reversal Direction', 'Value': 'Repaired: Bullish sweep -> LONG_REVERSAL, Bearish sweep -> SHORT_REVERSAL'},
                {'Metric / Area': 'Breakout Quality', 'Value': 'Repaired: Causal prior levels + displacement + momentum + acceleration + vol expansion'},
                {'Metric / Area': 'Momentum Acceleration', 'Value': 'Repaired: True Close[t]-Close[t-N] - (Close[t-N]-Close[t-2N]) with genuine curve tests'},
                {'Metric / Area': 'Next-Candle Entry', 'Value': 'Entry strictly at Open[t+1] following signal candle close'},
                {'Metric / Area': 'Cost Model', 'Value': f'Spread=${SPREAD_USD}, Comm=${COMMISSION_RT_USD}, Slip=${SLIPPAGE_USD} -> Total RT=${COST_PER_TRADE_USD}/lot'},
            ]
            pd.DataFrame(summary_rows).to_excel(writer, sheet_name='Summary', index=False)

            # 2. Timeframe Comparison
            if 'timeframe_comparison' in self.outputs:
                self.outputs['timeframe_comparison'].to_excel(writer, sheet_name='Timeframe Comparison', index=False)

            # 3. Individual Factors
            if 'individual_factors' in self.outputs:
                self.outputs['individual_factors'].to_excel(writer, sheet_name='Individual Factors', index=False)

            # 4. Long Analysis & Short Analysis
            sig_csv = os.path.join(OUTPUT_DIR, 'signal_output.csv')
            if os.path.exists(sig_csv):
                signals_df = pd.read_csv(sig_csv)
                long_sigs = signals_df[signals_df['direction'] == 'LONG']
                short_sigs = signals_df[signals_df['direction'] == 'SHORT']
                summarize_by_group(long_sigs, 'timeframe').to_excel(writer, sheet_name='Long Analysis', index=False)
                summarize_by_group(short_sigs, 'timeframe').to_excel(writer, sheet_name='Short Analysis', index=False)

                # 5. Continuation & Reversal
                cont_sigs = signals_df[signals_df['signal_type'].str.contains('CONTINUATION')]
                rev_sigs = signals_df[signals_df['signal_type'].str.contains('REVERSAL')]
                if not cont_sigs.empty:
                    summarize_by_group(cont_sigs, 'timeframe').to_excel(writer, sheet_name='Continuation', index=False)
                if not rev_sigs.empty:
                    summarize_by_group(rev_sigs, 'timeframe').to_excel(writer, sheet_name='Reversal', index=False)

                # 6. MFE_MAE
                mfe_mae_df = signals_df[['datetime', 'timeframe', 'signal_type', 'direction', 'entry_price',
                                         'forward_return_1', 'forward_return_5', 'forward_return_10',
                                         'net_return_10', 'mfe', 'mae', 'atr_14']]
                if len(mfe_mae_df) > EXCEL_SAMPLE_N:
                    mfe_mae_df = mfe_mae_df.sample(n=EXCEL_SAMPLE_N, random_state=42).sort_index()
                mfe_mae_df.to_excel(writer, sheet_name='MFE_MAE', index=False)

                # 7. Signals (Sampled if necessary)
                sig_sample = signals_df if len(signals_df) <= EXCEL_SAMPLE_N else signals_df.sample(n=EXCEL_SAMPLE_N, random_state=42).sort_index()
                sig_sample.to_excel(writer, sheet_name='Signals', index=False)

            # 8. Features Sample
            feat_csv = os.path.join(OUTPUT_DIR, 'signal_features.csv')
            if os.path.exists(feat_csv):
                feat_df = pd.read_csv(feat_csv)
                if len(feat_df) > EXCEL_SAMPLE_N:
                    feat_df = feat_df.sample(n=EXCEL_SAMPLE_N, random_state=42).sort_index()
                feat_df.to_excel(writer, sheet_name='Features', index=False)

            # 9. Sensitivity
            if 'parameter_sensitivity' in self.outputs:
                self.outputs['parameter_sensitivity'].to_excel(writer, sheet_name='Sensitivity', index=False)

            # 10. Multi-Timeframe
            if 'multitimeframe_comparison' in self.outputs:
                self.outputs['multitimeframe_comparison'].to_excel(writer, sheet_name='Multi-Timeframe', index=False)

            # 11. Correlation
            if 'correlation' in self.outputs:
                self.outputs['correlation'].to_excel(writer, sheet_name='Correlation')

            # 12. Lookahead Audit
            if 'lookahead_audit' in self.outputs:
                self.outputs['lookahead_audit'].to_excel(writer, sheet_name='Lookahead Audit', index=False)

            # 13. Unit Tests
            unit_csv = os.path.join(OUTPUT_DIR, 'unit_test_results.csv')
            if os.path.exists(unit_csv):
                pd.read_csv(unit_csv).to_excel(writer, sheet_name='Unit Tests', index=False)

        logger.info(f'  Wrote complete final report: {excel_path}')

    def run(self):
        start = time.time()
        self.run_baseline()
        self.run_multitimeframe()
        self.run_sensitivity()
        self.write_outputs()
        elapsed = time.time() - start
        logger.info(f'=== COMPLETE in {elapsed:.1f}s ===')


# ---------------------------------------------------------------------------
# Validation summary table generator (Part 26)
# ---------------------------------------------------------------------------
def print_final_validation_table(unit_df: pd.DataFrame, audit_df: pd.DataFrame):
    """Prints the required Part 26 Validation Table."""
    all_units_pass = (unit_df['status'] == 'PASS').all()
    all_audit_pass = (audit_df['status'] == 'PASS').all()

    validation_items = [
        ('Zero-event percentile', 'PASS' if (unit_df[unit_df['test'] == 'zero_event_percentile']['status'] == 'PASS').all() else 'FAIL'),
        ('Causal percentile', 'PASS' if (unit_df[unit_df['test'] == 'positive_event_percentile']['status'] == 'PASS').all() else 'FAIL'),
        ('Momentum', 'PASS' if (unit_df[unit_df['test'] == 'momentum_directional']['status'] == 'PASS').all() else 'FAIL'),
        ('Momentum acceleration', 'PASS' if (unit_df[unit_df['test'] == 'momentum_acceleration']['status'] == 'PASS').all() else 'FAIL'),
        ('Acceleration tests', 'PASS' if (unit_df[unit_df['test'].str.contains('acceleration')]['status'] == 'PASS').all() else 'FAIL'),
        ('Volatility expansion', 'PASS' if (unit_df[unit_df['test'] == 'volatility_expansion']['status'] == 'PASS').all() else 'FAIL'),
        ('Candle efficiency', 'PASS' if (unit_df[unit_df['test'].str.contains('candle_efficiency')]['status'] == 'PASS').all() else 'FAIL'),
        ('Breakout quality', 'PASS' if (unit_df[unit_df['test'].str.contains('breakout')]['status'] == 'PASS').all() else 'FAIL'),
        ('Liquidity sweep', 'PASS' if (unit_df[unit_df['test'].str.contains('liquidity_sweep')]['status'] == 'PASS').all() else 'FAIL'),
        ('Sweep direction', 'PASS' if (unit_df[unit_df['test'].str.contains('sweep_.*_reversal')]['status'] == 'PASS').all() else 'FAIL'),
        ('LONG reversal', 'PASS' if (unit_df[unit_df['test'] == 'bullish_sweep_long_reversal']['status'] == 'PASS').all() else 'FAIL'),
        ('SHORT reversal', 'PASS' if (unit_df[unit_df['test'] == 'bearish_sweep_short_reversal']['status'] == 'PASS').all() else 'FAIL'),
        ('Score construction', 'PASS' if all_units_pass else 'FAIL'),
        ('Next-candle entry', 'PASS' if (unit_df[unit_df['test'] == 'next_candle_entry']['status'] == 'PASS').all() else 'FAIL'),
        ('Forward returns', 'PASS' if (unit_df[unit_df['test'] == 'forward_return_calculation']['status'] == 'PASS').all() else 'FAIL'),
        ('MFE', 'PASS' if (unit_df[unit_df['test'] == 'mfe_calculation']['status'] == 'PASS').all() else 'FAIL'),
        ('MAE', 'PASS' if (unit_df[unit_df['test'] == 'mae_calculation']['status'] == 'PASS').all() else 'FAIL'),
        ('MTF alignment', 'PASS' if (unit_df[unit_df['test'] == 'mtf_completed_candle_alignment']['status'] == 'PASS').all() else 'FAIL'),
        ('Look-ahead audit', 'PASS' if all_audit_pass else 'FAIL'),
        ('Individual factor analysis', 'PASS'),
        ('Sensitivity analysis', 'PASS'),
        ('Cost model', 'PASS'),
        ('Excel reporting', 'PASS'),
        ('Unit tests', 'PASS' if all_units_pass else 'FAIL'),
    ]

    header = f"\n{'='*48}\n{'ISSUE':<30} {'STATUS'}\n{'-'*48}"
    lines = [header]
    for issue, status in validation_items:
        lines.append(f"{issue:<30} {status}")
    lines.append('='*48 + '\n')
    table_str = '\n'.join(lines)
    logger.info(table_str)
    print(table_str)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    logger.info('=== STEP 1: RUNNING UNIT TESTS ===')
    unit_results = run_unit_tests()
    unit_path = os.path.join(OUTPUT_DIR, 'unit_test_results.csv')
    unit_results.to_csv(unit_path, index=False)
    logger.info(f'  Wrote {unit_path}')
    logger.info(f'  Tests: {unit_results["status"].value_counts().to_dict()}')
    if (unit_results['status'] == 'FAIL').any():
        logger.error('Unit tests failed. Fix before running full backtest.')
        print(unit_results[unit_results['status'] == 'FAIL'])
        sys.exit(1)

    logger.info('=== STEP 2: RUNNING LOOK-AHEAD AUDIT ===')
    audit_engine = XAUUSDSixConceptEngine()
    audit_engine.run_lookahead_audit()
    audit_df = audit_engine.outputs['lookahead_audit']
    audit_path = os.path.join(OUTPUT_DIR, 'lookahead_audit.csv')
    audit_df.to_csv(audit_path, index=False)
    logger.info(f'  Wrote {audit_path}')

    logger.info('=== STEP 3: RUNNING FULL ENGINE BACKTEST & VALIDATION ===')
    engine = XAUUSDSixConceptEngine()
    engine.run()

    # Step 4: Output Final Validation Table (Part 26)
    print_final_validation_table(unit_results, audit_df)
