#!/usr/bin/env python3
"""
XAUUSD Hawkes Intensity Model - Two-Phase Optimization Pipeline
===============================================================

PHASE 1: MODEL OPTIMIZATION + TIMEFRAME SELECTION
  - Load and validate 1m-15m XAUUSD historical data
  - Optimize Hawkes parameters independently for each timeframe
  - Apply a transparent, configurable optimization score
  - Select the best timeframe and configuration

PHASE 2: FINAL SIGNAL GENERATION + TRADE BACKTEST
  - Use ONLY the Phase 1 selected timeframe and parameters
  - Generate final BUY/SELL signals
  - Execute causal forward trades
  - Produce trade logs and performance report

The Hawkes model implementation is based on the existing reference
xauusd_hawkes_backtest.py and is preserved as closely as possible.
"""

import os
import sys
import json
import time
import logging
import itertools
import traceback
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from openpyxl.styles import Font, PatternFill, Alignment

# ------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------
BASE_DIR = r'E:\strategy testing'
DATA_ROOT = os.path.join(BASE_DIR, 'XAU_Yearly_Data', 'XAUUSD_HISTDATA')
OUTPUT_ROOT = os.path.join(BASE_DIR, 'XAUUSD_Hawkes_Two_Phase_Optimization')
PHASE1_DIR = os.path.join(OUTPUT_ROOT, 'PHASE_1_OPTIMIZATION')
PHASE2_DIR = os.path.join(OUTPUT_ROOT, 'PHASE_2_FINAL')

TIMEFRAMES = [f'{i}m' for i in range(15, 0, -1)]


def parse_timeframe(tf_str):
    """Convert '5m' -> 5 minutes."""
    return int(tf_str.replace('m', ''))


# Existing event weights from the reference model
WEIGHTS = {
    'large_return': 1.0,
    'volatility_spike': 1.0,
    'breakout': 2.0,
    'breakdown': 2.0,
    'momentum_burst': 1.0,
}

# Timeframe-aware warmup: constant 24 hours (1440 minutes) of real-time warmup,
# converted to candles per timeframe. Minimum 100 candles.
WARMUP_MINUTES = 1440
TF_WARMUP_CANDLES = {
    tf: max(100, WARMUP_MINUTES // parse_timeframe(tf))
    for tf in TIMEFRAMES
}


def get_warmup(tf_name):
    """Return the warmup candle count for a given timeframe."""
    return TF_WARMUP_CANDLES.get(tf_name, 1000)


# Minimum trades required for a configuration to be considered valid
MIN_TRADES = 50

# Stage 1A: number of top configurations to carry into Stage 1B
TOP_N = 20

# Stage 1B: signal thresholds and holding periods to test.
# Holding periods are constrained to >= 8 bars as requested.
THRESHOLDS = [1.50, 1.75, 2.00, 2.25, 2.50, 2.75]
HOLDING_PERIODS = [8, 10, 15, 20]

# Primary signal threshold and holding period used in Stage 1A
PRIMARY_THRESHOLD = 2.50
PRIMARY_HOLDING_BARS = 8

# CPU workers
MAX_WORKERS = os.cpu_count()

# ------------------------------------------------------------------
# PARAMETER SEARCH SPACE (per timeframe, in candles)
# ------------------------------------------------------------------
# Windows are expressed in candles. The program reports their real-time
# equivalents (minutes / hours) during optimization. Ranges are chosen
# to let the optimizer discover horizon differences across timeframes.
PARAM_RANGES = {
    'K': [1.0, 1.5, 2.0, 2.5],
    'VOL_MULTIPLIER': [1.0, 1.5, 2.0, 2.5],
    'DECAY': [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98],
}

# Timeframe-specific rolling / normalization windows (candles)
TF_ROLLING_WINDOWS = {
    '1m':  [10, 20, 30, 50, 100],
    '2m':  [10, 20, 30, 50, 75],
    '3m':  [10, 20, 30, 40, 60],
    '4m':  [10, 20, 30, 40, 50],
    '5m':  [5, 10, 20, 30, 40],
    '6m':  [5, 10, 15, 20, 30],
    '7m':  [5, 10, 15, 20, 30],
    '8m':  [5, 10, 15, 20, 30],
    '9m':  [5, 10, 15, 20, 25],
    '10m': [5, 10, 15, 20, 25],
    '11m': [5, 10, 15, 20, 25],
    '12m': [5, 10, 15, 20, 25],
    '13m': [5, 10, 15, 20, 25],
    '14m': [5, 10, 15, 20, 25],
    '15m': [5, 10, 15, 20, 25],
}

TF_NORM_WINDOWS = {
    '1m':  [100, 200, 500, 1000],
    '2m':  [50, 100, 200, 500],
    '3m':  [50, 100, 200, 400],
    '4m':  [50, 100, 200, 300],
    '5m':  [20, 50, 100, 200],
    '6m':  [20, 50, 100, 200],
    '7m':  [20, 50, 100, 200],
    '8m':  [20, 50, 100, 200],
    '9m':  [20, 50, 100, 200],
    '10m': [20, 50, 100, 200],
    '11m': [20, 50, 100, 200],
    '12m': [20, 50, 100, 200],
    '13m': [20, 50, 100, 200],
    '14m': [20, 50, 100, 200],
    '15m': [20, 50, 100, 200],
}

TF_VOL_MEAN_WINDOWS = {
    '1m':  [100, 200, 500, 1000],
    '2m':  [50, 100, 200, 500],
    '3m':  [50, 100, 200, 400],
    '4m':  [50, 100, 200, 300],
    '5m':  [20, 50, 100, 200],
    '6m':  [20, 50, 100, 200],
    '7m':  [20, 50, 100, 200],
    '8m':  [20, 50, 100, 200],
    '9m':  [20, 50, 100, 200],
    '10m': [20, 50, 100, 200],
    '11m': [20, 50, 100, 200],
    '12m': [20, 50, 100, 200],
    '13m': [20, 50, 100, 200],
    '14m': [20, 50, 100, 200],
    '15m': [20, 50, 100, 200],
}

# ------------------------------------------------------------------
# OPTIMIZATION SCORE CONFIGURATION
# ------------------------------------------------------------------
# Transparent scoring formula. Weights are configurable.
# score = w_wr * win_rate
#       + w_pf * min(profit_factor, PF_CAP)
#       + w_exp * expectancy
#       + w_avgret * average_return
#       + w_sharpe * max(sharpe, 0)
#       + w_totret * (total_return / max(1, trade_count))
#       - w_dd * abs(max_drawdown)
#       - w_trade_penalty * max(0, MIN_TRADES - trade_count)
#
# If trade_count < MIN_TRADES the configuration is marked INSUFFICIENT_TRADES.
SCORE_WEIGHTS = {
    'win_rate': 100.0,
    'profit_factor': 10.0,
    'expectancy': 100.0,
    'avg_return': 100.0,
    'sharpe': 10.0,
    'total_return': 1.0,
    'max_drawdown': 5.0,
    'trade_penalty': 1000.0,
}
PF_CAP = 5.0

# ------------------------------------------------------------------
# LOGGING
# ------------------------------------------------------------------
os.makedirs(OUTPUT_ROOT, exist_ok=True)
log_path = os.path.join(OUTPUT_ROOT, 'two_phase_optimization.log')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(log_path),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('HawkesTwoPhase')


# ==================================================================
# DATA LOADING & QUALITY CHECK
# ==================================================================
def load_timeframe_data(tf_name):
    """
    Load all CSV files for a given timeframe, combine, clean, validate.
    Returns (df, quality_report_dict) or (None, report_dict) on failure.
    """
    tf_minutes = parse_timeframe(tf_name)
    tf_path = os.path.join(DATA_ROOT, tf_name)
    report = {
        'timeframe': tf_name,
        'tf_minutes': tf_minutes,
        'path': tf_path,
        'status': 'PENDING',
        'rows': 0,
        'first_timestamp': None,
        'last_timestamp': None,
        'detected_timeframe_min': None,
        'median_gap_min': None,
        'max_gap_min': None,
        'duplicate_timestamps': 0,
        'missing_ohlc': 0,
        'invalid_prices': 0,
        'large_gaps': 0,
        'error': None,
    }

    if not os.path.isdir(tf_path):
        report['status'] = 'FAILED'
        report['error'] = f'Directory not found: {tf_path}'
        return None, report

    csv_files = sorted([
        os.path.join(tf_path, f)
        for f in os.listdir(tf_path)
        if f.lower().endswith('.csv')
    ])
    if not csv_files:
        report['status'] = 'FAILED'
        report['error'] = 'No CSV files found'
        return None, report

    frames = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            df.columns = df.columns.str.strip().str.lower()
            frames.append(df)
        except Exception as e:
            report['status'] = 'FAILED'
            report['error'] = f'Error reading {os.path.basename(f)}: {e}'
            return None, report

    df = pd.concat(frames, ignore_index=True)
    report['rows'] = len(df)

    # Parse datetime
    if 'datetime' in df.columns:
        try:
            df['datetime'] = pd.to_datetime(df['datetime'], format='mixed', dayfirst=True)
        except Exception as e:
            report['status'] = 'FAILED'
            report['error'] = f'Error parsing datetime column: {e}'
            return None, report
    elif 'date' in df.columns and 'time' in df.columns:
        try:
            df['datetime'] = pd.to_datetime(
                df['date'].astype(str) + ' ' + df['time'].astype(str),
                dayfirst=True
            )
            df = df.drop(columns=['date', 'time'], errors='ignore')
        except Exception as e:
            report['status'] = 'FAILED'
            report['error'] = f'Error parsing date+time columns: {e}'
            return None, report
    else:
        report['status'] = 'FAILED'
        report['error'] = "No 'datetime' or 'date'+'time' columns found"
        return None, report

    required = ['open', 'high', 'low', 'close']
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        report['status'] = 'FAILED'
        report['error'] = f'Missing OHLC columns: {missing_cols}'
        return None, report

    # Quality metrics (before cleaning)
    report['first_timestamp'] = str(df['datetime'].min())
    report['last_timestamp'] = str(df['datetime'].max())
    report['missing_ohlc'] = int(df[required].isna().any(axis=1).sum())
    report['duplicate_timestamps'] = int(df['datetime'].duplicated().sum())

    # Invalid prices: OHLC must be positive, high >= low, high >= max(open,close), low <= min(open,close)
    invalid = (
        (df[required] <= 0).any(axis=1) |
        (df['high'] < df['low']) |
        (df['high'] < df[['open', 'close']].max(axis=1)) |
        (df['low'] > df[['open', 'close']].min(axis=1))
    )
    report['invalid_prices'] = int(invalid.sum())

    # Clean
    df = df.sort_values('datetime')
    df = df.drop_duplicates(subset='datetime', keep='first')
    df = df.dropna(subset=required)
    df = df.loc[~invalid]
    df = df.set_index('datetime')

    if 'volume' not in df.columns:
        df['volume'] = 0

    df = df[['open', 'high', 'low', 'close', 'volume']]

    # Timeframe validation
    diffs = df.index.to_series().diff().dropna().dt.total_seconds() / 60.0
    if diffs.empty:
        report['status'] = 'FAILED'
        report['error'] = 'Empty after cleaning'
        return None, report

    detected_min = diffs.mode().iloc[0] if not diffs.mode().empty else diffs.median()
    report['detected_timeframe_min'] = float(detected_min)
    report['median_gap_min'] = float(diffs.median())
    report['max_gap_min'] = float(diffs.max())

    # Large gaps (> 3x expected interval), excluding expected market closures
    gap_threshold = tf_minutes * 3
    large_gaps = int((diffs > gap_threshold).sum())
    report['large_gaps'] = large_gaps

    # Validate exact match
    if abs(detected_min - tf_minutes) > 1e-6:
        report['status'] = 'FAILED'
        report['error'] = (
            f'Detected timeframe {detected_min:g}m does not match expected {tf_minutes}m'
        )
        return None, report

    warmup = get_warmup(tf_name)
    if len(df) <= warmup + max(TF_NORM_WINDOWS[tf_name]) + 10:
        report['status'] = 'FAILED'
        report['error'] = 'Not enough candles after cleaning for warmup + windows'
        return None, report

    report['status'] = 'PASS'
    return df, report


# ==================================================================
# PRECOMPUTED TIMEFRAME ARRAYS (optimization cache)
# ==================================================================
def precompute_timeframe_arrays(open_p, high_p, low_p, close_p, tf_name):
    """
    Pre-compute invariant arrays for a timeframe so that each parameter
    configuration only performs the parameter-dependent steps.
    """
    n = len(close_p)
    log_return = np.empty(n, dtype=np.float64)
    log_return[0] = 0.0
    np.log(close_p[1:] / close_p[:-1], out=log_return[1:])

    unique_rolling = sorted(set(TF_ROLLING_WINDOWS[tf_name]))
    unique_vol_mean = sorted(set(TF_VOL_MEAN_WINDOWS[tf_name]))
    unique_norm = sorted(set(TF_NORM_WINDOWS[tf_name]))

    s_log_ret = pd.Series(log_return)
    s_close = pd.Series(close_p)

    rolling_vol = {}
    prev_roll_max = {}
    prev_roll_min = {}
    vol_mean = {}

    for rw in unique_rolling:
        rv = s_log_ret.rolling(window=rw, min_periods=rw).std().to_numpy()
        rolling_vol[rw] = rv
        prev_roll_max[rw] = s_close.rolling(window=rw).max().shift(1).to_numpy()
        prev_roll_min[rw] = s_close.rolling(window=rw).min().shift(1).to_numpy()
        for vm in unique_vol_mean:
            vol_mean[(rw, vm)] = pd.Series(rv).rolling(window=vm, min_periods=vm).mean().to_numpy()

    # Momentum burst is invariant
    pos_ret = log_return > 0
    neg_ret = log_return < 0
    pos_burst = pos_ret & np.roll(pos_ret, 1) & np.roll(pos_ret, 2)
    neg_burst = neg_ret & np.roll(neg_ret, 1) & np.roll(neg_ret, 2)
    pos_burst[:2] = False
    neg_burst[:2] = False

    return {
        'log_return': log_return,
        'rolling_vol': rolling_vol,
        'vol_mean': vol_mean,
        'prev_roll_max': prev_roll_max,
        'prev_roll_min': prev_roll_min,
        'pos_burst': pos_burst,
        'neg_burst': neg_burst,
        'unique_norm': unique_norm,
    }


# ==================================================================
# HAWKES MODEL (causal, vectorized)
# ==================================================================
def compute_hawkes_model(open_p, high_p, low_p, close_p, params, precomputed=None):
    """
    Compute the full Hawkes model for one parameter configuration.
    Inputs are 1-D numpy arrays. Returns a dict of numpy arrays.
    All calculations are causal.
    """
    K = params['K']
    vol_mult = params['VOL_MULTIPLIER']
    rolling_window = int(params['ROLLING_WINDOW'])
    vol_mean_window = int(params['VOL_MEAN_WINDOW'])
    decay = params['DECAY']
    norm_window = int(params['NORM_WINDOW'])

    n = len(close_p)

    if precomputed is not None:
        log_return = precomputed['log_return']
        rolling_vol = precomputed['rolling_vol'][rolling_window]
        vol_mean = precomputed['vol_mean'][(rolling_window, vol_mean_window)]
        prev_roll_max = precomputed['prev_roll_max'][rolling_window]
        prev_roll_min = precomputed['prev_roll_min'][rolling_window]
        pos_burst = precomputed['pos_burst']
        neg_burst = precomputed['neg_burst']
    else:
        log_return = np.empty(n, dtype=np.float64)
        log_return[0] = 0.0
        np.log(close_p[1:] / close_p[:-1], out=log_return[1:])

        s_log_ret = pd.Series(log_return)
        rolling_vol = s_log_ret.rolling(window=rolling_window, min_periods=rolling_window).std().to_numpy()
        vol_mean = pd.Series(rolling_vol).rolling(window=vol_mean_window, min_periods=vol_mean_window).mean().to_numpy()

        s_close = pd.Series(close_p)
        prev_roll_max = s_close.rolling(window=rolling_window).max().shift(1).to_numpy()
        prev_roll_min = s_close.rolling(window=rolling_window).min().shift(1).to_numpy()

        pos_ret = log_return > 0
        neg_ret = log_return < 0
        pos_burst = pos_ret & np.roll(pos_ret, 1) & np.roll(pos_ret, 2)
        neg_burst = neg_ret & np.roll(neg_ret, 1) & np.roll(neg_ret, 2)
        pos_burst[:2] = False
        neg_burst[:2] = False

    # Event detection
    large_return = np.zeros(n, dtype=np.int8)
    valid_rv = ~np.isnan(rolling_vol)
    large_return[valid_rv] = (np.abs(log_return[valid_rv]) > K * rolling_vol[valid_rv]).astype(np.int8)

    volatility_spike = np.zeros(n, dtype=np.int8)
    valid_vm = ~np.isnan(vol_mean)
    volatility_spike[valid_vm] = (rolling_vol[valid_vm] > vol_mean[valid_vm] * vol_mult).astype(np.int8)

    breakout = np.zeros(n, dtype=np.int8)
    breakdown = np.zeros(n, dtype=np.int8)
    valid_br = ~np.isnan(prev_roll_max)
    breakout[valid_br] = (close_p[valid_br] > prev_roll_max[valid_br]).astype(np.int8)
    breakdown[valid_br] = (close_p[valid_br] < prev_roll_min[valid_br]).astype(np.int8)

    momentum_burst = (pos_burst | neg_burst).astype(np.int8)

    # Intensity score
    intensity_score = (
        WEIGHTS['large_return'] * large_return +
        WEIGHTS['volatility_spike'] * volatility_spike +
        WEIGHTS['breakout'] * breakout +
        WEIGHTS['breakdown'] * breakdown +
        WEIGHTS['momentum_burst'] * momentum_burst
    ).astype(np.float64)

    # Recursive Hawkes: H_t = DECAY * H_{t-1} + intensity_score_t
    hawkes_intensity = lfilter([1.0], [1.0, -decay], intensity_score)

    # Trailing causal normalization - compute for all candidate norm windows
    s_hawkes = pd.Series(hawkes_intensity)
    norm_arrays = {}
    for nw in (precomputed['unique_norm'] if precomputed is not None else [norm_window]):
        rmin = s_hawkes.rolling(window=nw, min_periods=1).min().to_numpy()
        rmax = s_hawkes.rolling(window=nw, min_periods=1).max().to_numpy()
        denom = rmax - rmin
        with np.errstate(invalid='ignore', divide='ignore'):
            norm_arrays[nw] = np.where(denom > 0, (hawkes_intensity - rmin) / denom, 0.0)
    normalized_intensity = norm_arrays[norm_window]

    # Directional components
    positive_large_return = ((large_return == 1) & (log_return > 0)).astype(np.int8)
    negative_large_return = ((large_return == 1) & (log_return < 0)).astype(np.int8)
    positive_momentum_burst = pos_burst.astype(np.int8)
    negative_momentum_burst = neg_burst.astype(np.int8)

    bullish_event_score = (
        positive_large_return * WEIGHTS['large_return'] +
        breakout * WEIGHTS['breakout'] +
        positive_momentum_burst * WEIGHTS['momentum_burst']
    )
    bearish_event_score = (
        negative_large_return * WEIGHTS['large_return'] +
        breakdown * WEIGHTS['breakdown'] +
        negative_momentum_burst * WEIGHTS['momentum_burst']
    )
    directional_score = bullish_event_score - bearish_event_score

    signal_strength_0_3 = normalized_intensity * 3.0

    return {
        'log_return': log_return,
        'rolling_vol': rolling_vol,
        'vol_mean': vol_mean,
        'large_return': large_return,
        'positive_large_return': positive_large_return,
        'negative_large_return': negative_large_return,
        'volatility_spike': volatility_spike,
        'breakout': breakout,
        'breakdown': breakdown,
        'positive_momentum_burst': positive_momentum_burst,
        'negative_momentum_burst': negative_momentum_burst,
        'momentum_burst': momentum_burst,
        'bullish_event_score': bullish_event_score,
        'bearish_event_score': bearish_event_score,
        'directional_score': directional_score,
        'intensity_score': intensity_score,
        'hawkes_intensity': hawkes_intensity,
        'normalized_intensity': normalized_intensity,
        'signal_strength_0_3': signal_strength_0_3,
    }


# ==================================================================
# SIGNAL GENERATION & TRADE EVALUATION
# ==================================================================
def generate_signals(signal_strength, bullish_score, bearish_score, threshold):
    """
    Generate directional signals.
    Returns array: 1 = BUY, -1 = SELL, 0 = NONE.
    """
    above = signal_strength > threshold
    buy = above & (bullish_score > bearish_score)
    sell = above & (bearish_score > bullish_score)
    signals = np.zeros(len(signal_strength), dtype=np.int8)
    signals[buy] = 1
    signals[sell] = -1
    return signals


def evaluate_trades(open_p, close_p, signals, holding_bars):
    """
    Causal forward trade evaluation.
    Signal at candle T close -> entry at T+1 open -> hold N bars ->
    exit decision at (T+N) close -> exit at (T+N+1) open.
    Returns DataFrame of trades.
    """
    n = len(open_p)
    sig_idx = np.where(signals != 0)[0]

    if len(sig_idx) == 0:
        return pd.DataFrame()

    entry_idx = sig_idx + 1
    valid = entry_idx < n
    sig_idx = sig_idx[valid]
    entry_idx = entry_idx[valid]
    direction = signals[sig_idx]

    if len(entry_idx) == 0:
        return pd.DataFrame()

    # Exit at entry_idx + holding_bars open
    exit_idx = entry_idx + holding_bars
    data_end = exit_idx >= n
    exit_price = np.where(data_end, close_p[-1], open_p[exit_idx])
    exit_reason = np.where(data_end, 'DATA_END', 'HOLD_COMPLETE')

    entry_price = open_p[entry_idx]

    return_pct = np.where(
        direction == 1,
        (exit_price - entry_price) / entry_price * 100.0,
        (entry_price - exit_price) / entry_price * 100.0
    )

    # Holding bars actually held (entry to exit decision)
    holding_actual = np.where(data_end, n - 1 - entry_idx, holding_bars)

    trades = pd.DataFrame({
        'signal_idx': sig_idx,
        'entry_idx': entry_idx,
        'exit_idx': np.minimum(exit_idx, n - 1),
        'direction': np.where(direction == 1, 'BUY', 'SELL'),
        'entry_price': entry_price,
        'exit_price': exit_price,
        'return_percent': return_pct,
        'holding_bars': holding_actual.astype(int),
        'exit_reason': exit_reason,
    })
    return trades


def compute_metrics(trades, tf_minutes, total_bars):
    """Compute performance metrics from a trades DataFrame."""
    if trades.empty:
        return None

    returns = trades['return_percent'].to_numpy(dtype=float)
    directions = trades['direction'].to_numpy()

    wins = returns > 0
    losses = returns < 0
    win_count = int(wins.sum())
    loss_count = int(losses.sum())
    trade_count = len(returns)

    win_rate = win_count / trade_count if trade_count > 0 else 0.0
    avg_return = float(np.mean(returns))
    median_return = float(np.median(returns))
    total_return = float(np.sum(returns))

    gross_profit = float(np.sum(returns[wins]))
    gross_loss = float(np.sum(returns[losses]))
    profit_factor = gross_profit / abs(gross_loss) if gross_loss != 0 else (np.inf if gross_profit > 0 else 0.0)
    if np.isinf(profit_factor):
        profit_factor = PF_CAP

    expectancy = avg_return

    # Equity curve and max drawdown
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    drawdown = equity - peak
    max_drawdown = float(drawdown.min())

    # Sharpe / Sortino (annualized)
    ret_std = float(np.std(returns, ddof=1))
    downside = returns[returns < 0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) > 0 else 0.0

    # Bars per year (FX ~ 24*365 for annualization)
    bars_per_year = 365.0 * 24.0 * 60.0 / tf_minutes
    trade_frequency = trade_count / max(1, total_bars) * bars_per_year

    sharpe = (avg_return / ret_std * np.sqrt(trade_frequency)) if ret_std > 1e-12 else 0.0
    sortino = (avg_return / downside_std * np.sqrt(trade_frequency)) if downside_std > 1e-12 else 0.0

    buy_mask = directions == 'BUY'
    sell_mask = directions == 'SELL'
    buy_returns = returns[buy_mask]
    sell_returns = returns[sell_mask]

    def side_metrics(side_returns):
        if len(side_returns) == 0:
            return {
                'trade_count': 0,
                'win_rate': 0.0,
                'avg_return': 0.0,
                'median_return': 0.0,
                'profit_factor': 0.0,
                'expectancy': 0.0,
                'max_drawdown': 0.0,
                'sharpe': 0.0,
            }
        side_wins = side_returns > 0
        side_losses = side_returns < 0
        side_gross_profit = float(np.sum(side_returns[side_wins]))
        side_gross_loss = float(np.sum(side_returns[side_losses]))
        side_pf = side_gross_profit / abs(side_gross_loss) if side_gross_loss != 0 else (np.inf if side_gross_profit > 0 else 0.0)
        if np.isinf(side_pf):
            side_pf = PF_CAP
        side_equity = np.cumsum(side_returns)
        side_peak = np.maximum.accumulate(side_equity)
        side_dd = float((side_equity - side_peak).min())
        side_std = float(np.std(side_returns, ddof=1))
        side_freq = len(side_returns) / max(1, total_bars) * bars_per_year
        side_sharpe = (np.mean(side_returns) / side_std * np.sqrt(side_freq)) if side_std > 1e-12 else 0.0
        return {
            'trade_count': len(side_returns),
            'win_rate': float(np.mean(side_wins)),
            'avg_return': float(np.mean(side_returns)),
            'median_return': float(np.median(side_returns)),
            'profit_factor': side_pf,
            'expectancy': float(np.mean(side_returns)),
            'max_drawdown': side_dd,
            'sharpe': side_sharpe,
        }

    avg_holding_bars = float(trades['holding_bars'].mean())
    avg_holding_minutes = avg_holding_bars * tf_minutes

    metrics = {
        'trade_count': trade_count,
        'signal_count': trade_count,
        'win_count': win_count,
        'loss_count': loss_count,
        'win_rate': win_rate,
        'avg_return': avg_return,
        'median_return': median_return,
        'total_return': total_return,
        'profit_factor': profit_factor,
        'expectancy': expectancy,
        'max_drawdown': max_drawdown,
        'sharpe': sharpe,
        'sortino': sortino,
        'buy_metrics': side_metrics(buy_returns),
        'sell_metrics': side_metrics(sell_returns),
        'avg_holding_bars': avg_holding_bars,
        'avg_holding_minutes': avg_holding_minutes,
    }
    return metrics


def compute_optimization_score(metrics, min_trades=MIN_TRADES):
    """
    Apply the transparent scoring formula.
    Returns (score, status). status is 'INSUFFICIENT_TRADES' or 'OK'.
    """
    if metrics is None or metrics['trade_count'] < min_trades:
        return -np.inf, 'INSUFFICIENT_TRADES'

    w = SCORE_WEIGHTS
    score = 0.0
    score += w['win_rate'] * metrics['win_rate']
    score += w['profit_factor'] * min(metrics['profit_factor'], PF_CAP)
    score += w['expectancy'] * metrics['expectancy']
    score += w['avg_return'] * metrics['avg_return']
    score += w['sharpe'] * max(metrics['sharpe'], 0.0)
    score += w['total_return'] * (metrics['total_return'] / max(1, metrics['trade_count']))
    score -= w['max_drawdown'] * abs(metrics['max_drawdown'])
    score -= w['trade_penalty'] * max(0, min_trades - metrics['trade_count'])

    return score, 'OK'


# ==================================================================
# CONFIG EVALUATION WRAPPER
# ==================================================================
def evaluate_configuration(args):
    """
    Worker function for evaluating one (params, threshold, holding_bars) combination.
    args = (open_p, high_p, low_p, close_p, params, threshold, holding_bars, tf_name, total_bars, precomputed)
    Returns (params, threshold, holding_bars, metrics, score, status).
    """
    open_p, high_p, low_p, close_p, params, threshold, holding_bars, tf_name, total_bars, precomputed = args
    try:
        model = compute_hawkes_model(open_p, high_p, low_p, close_p, params, precomputed=precomputed)
        signals = generate_signals(
            model['signal_strength_0_3'],
            model['bullish_event_score'],
            model['bearish_event_score'],
            threshold
        )
        # No signals during warmup period (model not yet stable)
        warmup = get_warmup(tf_name)
        signals[:warmup] = 0
        trades = evaluate_trades(open_p, close_p, signals, holding_bars)
        tf_minutes = parse_timeframe(tf_name)
        metrics = compute_metrics(trades, tf_minutes, total_bars)
        score, status = compute_optimization_score(metrics, MIN_TRADES)
        return params.copy(), threshold, holding_bars, metrics, score, status, None
    except Exception as e:
        return params.copy(), threshold, holding_bars, None, -np.inf, 'ERROR', str(e)


# ==================================================================
# PHASE 1: OPTIMIZATION
# ==================================================================
def optimize_timeframe(tf_name, df, report, progress_queue=None):
    """
    Run Stage 1A + Stage 1B optimization for one timeframe.
    Returns dict with best config and results DataFrames.
    """
    tf_minutes = parse_timeframe(tf_name)
    total_bars = len(df)
    open_p = df['open'].to_numpy(dtype=np.float64)
    high_p = df['high'].to_numpy(dtype=np.float64)
    low_p = df['low'].to_numpy(dtype=np.float64)
    close_p = df['close'].to_numpy(dtype=np.float64)

    logger.info(f"[{tf_name}] Starting optimization ({total_bars:,} bars)")
    t0 = time.time()

    # Pre-compute invariant timeframe arrays once
    logger.info(f"[{tf_name}] Pre-computing invariant arrays...")
    precomputed = precompute_timeframe_arrays(open_p, high_p, low_p, close_p, tf_name)
    logger.info(f"[{tf_name}] Pre-computation done in {time.time() - t0:.1f}s")

    # Build Stage 1A parameter grid
    stage1a_grid = []
    for K in PARAM_RANGES['K']:
        for vol_mult in PARAM_RANGES['VOL_MULTIPLIER']:
            for decay in PARAM_RANGES['DECAY']:
                for rolling in TF_ROLLING_WINDOWS[tf_name]:
                    for norm in TF_NORM_WINDOWS[tf_name]:
                        for vol_mean in TF_VOL_MEAN_WINDOWS[tf_name]:
                            stage1a_grid.append({
                                'K': K,
                                'VOL_MULTIPLIER': vol_mult,
                                'ROLLING_WINDOW': rolling,
                                'DECAY': decay,
                                'NORM_WINDOW': norm,
                                'VOL_MEAN_WINDOW': vol_mean,
                            })

    total_stage1a = len(stage1a_grid)
    logger.info(f"[{tf_name}] Stage 1A: {total_stage1a:,} parameter combinations")

    # Prepare worker args
    stage1a_args = [
        (open_p, high_p, low_p, close_p, p, PRIMARY_THRESHOLD, PRIMARY_HOLDING_BARS, tf_name, total_bars, precomputed)
        for p in stage1a_grid
    ]

    stage1a_results = []
    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(evaluate_configuration, a): a for a in stage1a_args}
        for future in as_completed(futures):
            res = future.result()
            stage1a_results.append(res)
            completed += 1
            if completed % max(1, total_stage1a // 20) == 0 or completed == total_stage1a:
                pct = completed / total_stage1a * 100
                elapsed = time.time() - t0
                logger.info(
                    f"[{tf_name}] Stage 1A {completed}/{total_stage1a} ({pct:.1f}%) "
                    f"elapsed {elapsed:.1f}s"
                )

    stage1a_records = []
    for params, threshold, holding, metrics, score, status, err in stage1a_results:
        rec = params.copy()
        rec['threshold'] = threshold
        rec['holding_bars'] = holding
        rec['status'] = status
        rec['error'] = err
        rec['score'] = score
        if metrics:
            rec.update(flatten_metrics(metrics))
        else:
            rec.update({k: np.nan for k in flatten_metrics(empty_metrics()).keys()})
        stage1a_records.append(rec)

    stage1a_df = pd.DataFrame(stage1a_records)

    # Select top N valid configs for Stage 1B
    valid_stage1a = [r for r in stage1a_results if r[5] == 'OK']
    valid_stage1a.sort(key=lambda x: x[4], reverse=True)
    top_configs = valid_stage1a[:TOP_N]

    logger.info(f"[{tf_name}] Stage 1A valid configs: {len(valid_stage1a)} / {total_stage1a}")

    stage1b_results = []
    if top_configs:
        stage1b_args = []
        for params, _, _, _, _, _, _ in top_configs:
            for threshold in THRESHOLDS:
                for holding in HOLDING_PERIODS:
                    stage1b_args.append(
                        (open_p, high_p, low_p, close_p, params, threshold, holding, tf_name, total_bars, precomputed)
                    )

        total_stage1b = len(stage1b_args)
        logger.info(f"[{tf_name}] Stage 1B: {total_stage1b:,} (threshold x holding) refinements")
        completed_b = 0
        t1 = time.time()
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(evaluate_configuration, a): a for a in stage1b_args}
            for future in as_completed(futures):
                stage1b_results.append(future.result())
                completed_b += 1
                if completed_b % max(1, total_stage1b // 5) == 0 or completed_b == total_stage1b:
                    pct = completed_b / total_stage1b * 100
                    elapsed = time.time() - t1
                    logger.info(
                        f"[{tf_name}] Stage 1B {completed_b}/{total_stage1b} ({pct:.1f}%) "
                        f"elapsed {elapsed:.1f}s"
                    )
    else:
        logger.warning(f"[{tf_name}] No valid Stage 1A configs; skipping Stage 1B")

    stage1b_records = []
    for params, threshold, holding, metrics, score, status, err in stage1b_results:
        rec = params.copy()
        rec['threshold'] = threshold
        rec['holding_bars'] = holding
        rec['status'] = status
        rec['error'] = err
        rec['score'] = score
        if metrics:
            rec.update(flatten_metrics(metrics))
        else:
            rec.update({k: np.nan for k in flatten_metrics(empty_metrics()).keys()})
        stage1b_records.append(rec)

    stage1b_df = pd.DataFrame(stage1b_records)

    # Best config after Stage 1B
    best_config = None
    best_metrics = None
    best_score = -np.inf
    for params, threshold, holding, metrics, score, status, _ in stage1b_results:
        if status == 'OK' and score > best_score:
            best_score = score
            best_config = params.copy()
            best_config['threshold'] = threshold
            best_config['holding_bars'] = holding
            best_metrics = metrics

    elapsed_total = time.time() - t0
    logger.info(f"[{tf_name}] Optimization complete in {elapsed_total:.1f}s")

    return {
        'timeframe': tf_name,
        'tf_minutes': tf_minutes,
        'total_bars': total_bars,
        'quality_report': report,
        'stage1a_df': stage1a_df,
        'stage1b_df': stage1b_df,
        'best_config': best_config,
        'best_metrics': best_metrics,
        'best_score': best_score,
        'elapsed_seconds': elapsed_total,
    }


def empty_metrics():
    side = {
        'trade_count': 0,
        'win_rate': 0.0,
        'avg_return': 0.0,
        'median_return': 0.0,
        'profit_factor': 0.0,
        'expectancy': 0.0,
        'max_drawdown': 0.0,
        'sharpe': 0.0,
    }
    return {
        'trade_count': 0,
        'signal_count': 0,
        'win_count': 0,
        'loss_count': 0,
        'win_rate': 0.0,
        'avg_return': 0.0,
        'median_return': 0.0,
        'total_return': 0.0,
        'profit_factor': 0.0,
        'expectancy': 0.0,
        'max_drawdown': 0.0,
        'sharpe': 0.0,
        'sortino': 0.0,
        'buy_metrics': side.copy(),
        'sell_metrics': side.copy(),
        'avg_holding_bars': 0.0,
        'avg_holding_minutes': 0.0,
    }


def flatten_metrics(metrics):
    """Flatten metrics dict including nested buy/sell metrics."""
    flat = {
        'trade_count': metrics['trade_count'],
        'signal_count': metrics['signal_count'],
        'win_count': metrics['win_count'],
        'loss_count': metrics['loss_count'],
        'win_rate': metrics['win_rate'],
        'avg_return': metrics['avg_return'],
        'median_return': metrics['median_return'],
        'total_return': metrics['total_return'],
        'profit_factor': metrics['profit_factor'],
        'expectancy': metrics['expectancy'],
        'max_drawdown': metrics['max_drawdown'],
        'sharpe': metrics['sharpe'],
        'sortino': metrics['sortino'],
        'avg_holding_bars': metrics['avg_holding_bars'],
        'avg_holding_minutes': metrics['avg_holding_minutes'],
    }
    bm = metrics['buy_metrics']
    sm = metrics['sell_metrics']
    for k, v in bm.items():
        flat[f'buy_{k}'] = v
    for k, v in sm.items():
        flat[f'sell_{k}'] = v
    return flat


def save_timeframe_results(tf_result):
    """Save Stage 1A/1B results and best config for one timeframe."""
    tf_name = tf_result['timeframe']
    out_dir = os.path.join(PHASE1_DIR, 'timeframe_results', tf_name)
    os.makedirs(out_dir, exist_ok=True)

    tf_result['stage1a_df'].to_csv(os.path.join(out_dir, 'stage1a_results.csv'), index=False)
    tf_result['stage1b_df'].to_csv(os.path.join(out_dir, 'stage1b_results.csv'), index=False)

    # Best config summary
    best = tf_result['best_config']
    summary = {
        'timeframe': tf_name,
        'tf_minutes': tf_result['tf_minutes'],
        'total_bars': tf_result['total_bars'],
        'best_config': best,
        'best_score': tf_result['best_score'],
        'best_metrics': tf_result['best_metrics'],
        'elapsed_seconds': tf_result['elapsed_seconds'],
    }
    with open(os.path.join(out_dir, 'best_config.json'), 'w') as f:
        json.dump(summary, f, indent=4, default=str)

    return out_dir


def run_phase1():
    """Run Phase 1 optimization across all timeframes."""
    logger.info("=" * 60)
    logger.info("PHASE 1: HAWKES MODEL OPTIMIZATION")
    logger.info("=" * 60)

    os.makedirs(PHASE1_DIR, exist_ok=True)
    os.makedirs(os.path.join(PHASE1_DIR, 'timeframe_results'), exist_ok=True)

    logger.info(f"Detected CPU cores: {os.cpu_count()}")
    logger.info(f"Workers used: {MAX_WORKERS}")

    tf_results = {}
    quality_reports = []
    failed_timeframes = []
    valid_timeframes = []

    for tf_name in TIMEFRAMES:
        df, report = load_timeframe_data(tf_name)
        quality_reports.append(report)
        if df is None:
            logger.error(f"[{tf_name}] FAILED: {report['error']}")
            failed_timeframes.append(tf_name)
            continue

        logger.info(
            f"[{tf_name}] Loaded {len(df):,} rows | {report['first_timestamp']} -> "
            f"{report['last_timestamp']} | detected {report['detected_timeframe_min']}m"
        )
        valid_timeframes.append(tf_name)

        try:
            result = optimize_timeframe(tf_name, df, report)
            tf_results[tf_name] = result
            save_timeframe_results(result)
        except Exception as e:
            logger.error(f"[{tf_name}] Optimization error: {e}")
            logger.error(traceback.format_exc())
            failed_timeframes.append(tf_name)

    # Save quality reports
    quality_df = pd.DataFrame(quality_reports)
    quality_df.to_csv(os.path.join(PHASE1_DIR, 'DATA_QUALITY_REPORT.csv'), index=False)

    # Master comparison across timeframes (only best per timeframe)
    comparison_records = []
    for tf_name, result in tf_results.items():
        best = result['best_config']
        metrics = result['best_metrics']
        if best is None or metrics is None:
            continue
        rec = best.copy()
        rec['timeframe'] = tf_name
        rec['tf_minutes'] = result['tf_minutes']
        rec['total_bars'] = result['total_bars']
        rec['optimization_score'] = result['best_score']
        rec.update(flatten_metrics(metrics))
        comparison_records.append(rec)

    if not comparison_records:
        logger.error("No valid timeframe configurations. Cannot proceed to Phase 2.")
        return None

    comparison_df = pd.DataFrame(comparison_records)
    comparison_df = comparison_df.sort_values('optimization_score', ascending=False)
    comparison_df.to_csv(os.path.join(PHASE1_DIR, 'MASTER_TIMEFRAME_COMPARISON.csv'), index=False)
    comparison_df.to_excel(os.path.join(PHASE1_DIR, 'MASTER_TIMEFRAME_COMPARISON.xlsx'), index=False)

    # All optimization results combined
    all_records = []
    for tf_name, result in tf_results.items():
        df_b = result['stage1b_df'].copy()
        df_b['timeframe'] = tf_name
        df_b['tf_minutes'] = result['tf_minutes']
        all_records.append(df_b)
    if all_records:
        all_df = pd.concat(all_records, ignore_index=True)
        all_df.to_csv(os.path.join(PHASE1_DIR, 'ALL_OPTIMIZATION_RESULTS.csv'), index=False)

    # Select best timeframe
    best_row = comparison_df.iloc[0]
    best_tf = best_row['timeframe']
    best_result = tf_results[best_tf]

    final_model_config = {
        'timeframe': best_tf,
        'tf_minutes': int(best_result['tf_minutes']),
        'K': float(best_row['K']),
        'VOL_MULTIPLIER': float(best_row['VOL_MULTIPLIER']),
        'ROLLING_WINDOW': int(best_row['ROLLING_WINDOW']),
        'DECAY': float(best_row['DECAY']),
        'NORM_WINDOW': int(best_row['NORM_WINDOW']),
        'VOL_MEAN_WINDOW': int(best_row['VOL_MEAN_WINDOW']),
        'signal_threshold': float(best_row['threshold']),
        'holding_period': int(best_row['holding_bars']),
        'optimization_score': float(best_row['optimization_score']),
        'metrics': best_result['best_metrics'],
        'data_period': {
            'first_timestamp': best_result['quality_report']['first_timestamp'],
            'last_timestamp': best_result['quality_report']['last_timestamp'],
            'total_bars': best_result['total_bars'],
        },
        'score_weights': SCORE_WEIGHTS,
        'min_trades': MIN_TRADES,
        'score_formula': (
            "score = w_wr*win_rate + w_pf*min(profit_factor,PF_CAP) + w_exp*expectancy "
            "+ w_avgret*avg_return + w_sharpe*max(sharpe,0) "
            "+ w_totret*(total_return/max(1,trade_count)) - w_dd*|max_drawdown| "
            "- w_trade_penalty*max(0,MIN_TRADES-trade_count)"
        ),
    }

    best_json_path = os.path.join(PHASE1_DIR, 'BEST_TIMEFRAME.json')
    with open(best_json_path, 'w') as f:
        json.dump(final_model_config, f, indent=4, default=str)

    # Phase 1 report
    write_phase1_report(tf_results, comparison_df, final_model_config, valid_timeframes, failed_timeframes)

    logger.info("=" * 60)
    logger.info(f"PHASE 1 COMPLETE | Selected timeframe: {best_tf}")
    logger.info(f"Selected configuration saved to: {best_json_path}")
    logger.info("=" * 60)

    return final_model_config


def write_phase1_report(tf_results, comparison_df, final_model_config, valid_tfs, failed_tfs):
    """Write PHASE_1_REPORT.txt."""
    lines = []
    lines.append("=" * 60)
    lines.append("PHASE 1 - HAWKES MODEL OPTIMIZATION")
    lines.append("=" * 60)
    lines.append(f"Timeframes tested: {', '.join(TIMEFRAMES)}")
    lines.append(f"CPU cores: {os.cpu_count()}")
    lines.append(f"Workers: {MAX_WORKERS}")
    lines.append("")
    lines.append(f"Valid timeframes: {', '.join(valid_tfs) if valid_tfs else 'NONE'}")
    lines.append(f"Failed timeframes: {', '.join(failed_tfs) if failed_tfs else 'NONE'}")
    lines.append("")
    lines.append("-" * 40)
    lines.append("SCORING FORMULA")
    lines.append("-" * 40)
    lines.append(final_model_config['score_formula'])
    lines.append("")
    lines.append("Score weights:")
    for k, v in SCORE_WEIGHTS.items():
        lines.append(f"  {k}: {v}")
    lines.append(f"Profit factor cap: {PF_CAP}")
    lines.append(f"Minimum trades: {MIN_TRADES}")
    lines.append("")
    lines.append("-" * 40)
    lines.append("BEST MODEL PER TIMEFRAME")
    lines.append("-" * 40)

    for tf_name in TIMEFRAMES:
        if tf_name not in tf_results or tf_results[tf_name]['best_config'] is None:
            lines.append(f"\n{tf_name}: NO VALID CONFIGURATION")
            continue
        r = tf_results[tf_name]
        c = r['best_config']
        m = r['best_metrics']
        lines.append(f"\n{tf_name}:")
        lines.append(f"  K={c['K']}, VOL_MULT={c['VOL_MULTIPLIER']}, ROLLING={c['ROLLING_WINDOW']}, "
                     f"DECAY={c['DECAY']}, NORM={c['NORM_WINDOW']}, VOL_MEAN={c['VOL_MEAN_WINDOW']}")
        lines.append(f"  Signal threshold={c['threshold']:.2f}, Holding bars={c['holding_bars']}")
        lines.append(f"  Optimization score={r['best_score']:.4f}")
        lines.append(f"  Total trades={m['trade_count']}, BUY={m['buy_metrics']['trade_count']}, "
                     f"SELL={m['sell_metrics']['trade_count']}")
        lines.append(f"  Win rate={m['win_rate']:.2%}, BUY WR={m['buy_metrics']['win_rate']:.2%}, "
                     f"SELL WR={m['sell_metrics']['win_rate']:.2%}")
        lines.append(f"  Profit factor={m['profit_factor']:.3f}, Expectancy={m['expectancy']:.4f}, "
                     f"Avg return={m['avg_return']:.4f}%")
        lines.append(f"  Max drawdown={m['max_drawdown']:.4f}%, Sharpe={m['sharpe']:.3f}, "
                     f"Sortino={m['sortino']:.3f}")

    lines.append("")
    lines.append("-" * 40)
    lines.append("FINAL SELECTED TIMEFRAME")
    lines.append("-" * 40)
    lines.append(f"Timeframe: {final_model_config['timeframe']}")
    lines.append(f"Optimization Score: {final_model_config['optimization_score']:.4f}")
    lines.append(f"K: {final_model_config['K']}")
    lines.append(f"VOL_MULTIPLIER: {final_model_config['VOL_MULTIPLIER']}")
    lines.append(f"ROLLING_WINDOW: {final_model_config['ROLLING_WINDOW']}")
    lines.append(f"DECAY: {final_model_config['DECAY']}")
    lines.append(f"NORM_WINDOW: {final_model_config['NORM_WINDOW']}")
    lines.append(f"VOL_MEAN_WINDOW: {final_model_config['VOL_MEAN_WINDOW']}")
    lines.append(f"Signal Threshold: {final_model_config['signal_threshold']}")
    lines.append(f"Holding Period: {final_model_config['holding_period']}")
    m = final_model_config['metrics']
    lines.append(f"Total Trades: {m['trade_count']}")
    lines.append(f"BUY: {m['buy_metrics']['trade_count']}")
    lines.append(f"SELL: {m['sell_metrics']['trade_count']}")
    lines.append(f"Win Rate: {m['win_rate']:.2%}")
    lines.append(f"BUY Win Rate: {m['buy_metrics']['win_rate']:.2%}")
    lines.append(f"SELL Win Rate: {m['sell_metrics']['win_rate']:.2%}")
    lines.append(f"Average Return: {m['avg_return']:.4f}%")
    lines.append(f"Profit Factor: {m['profit_factor']:.3f}")
    lines.append(f"Expectancy: {m['expectancy']:.4f}%")
    lines.append(f"Maximum Drawdown: {m['max_drawdown']:.4f}%")
    lines.append(f"Sharpe: {m['sharpe']:.3f}")
    lines.append(f"Sortino: {m['sortino']:.3f}")
    lines.append("")
    lines.append("=" * 60)
    lines.append("PHASE 1 COMPLETE")
    lines.append("=" * 60)

    report_path = os.path.join(PHASE1_DIR, 'PHASE_1_REPORT.txt')
    with open(report_path, 'w') as f:
        f.write('\n'.join(lines))
    logger.info(f"Phase 1 report saved: {report_path}")


# ==================================================================
# PHASE 2: FINAL SIGNAL GENERATION
# ==================================================================
def run_phase2_for_timeframe(tf_name, final_config, output_dir, print_summary=True):
    """Run Phase 2 final signal generation for a single timeframe."""
    os.makedirs(output_dir, exist_ok=True)

    tf_minutes = final_config['tf_minutes']

    # Validate selection exists
    df, report = load_timeframe_data(tf_name)
    if df is None:
        raise RuntimeError(f"Selected timeframe {tf_name} failed to load: {report['error']}")

    params = {
        'K': final_config['K'],
        'VOL_MULTIPLIER': final_config['VOL_MULTIPLIER'],
        'ROLLING_WINDOW': final_config['ROLLING_WINDOW'],
        'DECAY': final_config['DECAY'],
        'NORM_WINDOW': final_config['NORM_WINDOW'],
        'VOL_MEAN_WINDOW': final_config['VOL_MEAN_WINDOW'],
    }
    threshold = final_config['signal_threshold']
    holding_bars = final_config['holding_period']

    open_p = df['open'].to_numpy(dtype=np.float64)
    high_p = df['high'].to_numpy(dtype=np.float64)
    low_p = df['low'].to_numpy(dtype=np.float64)
    close_p = df['close'].to_numpy(dtype=np.float64)

    logger.info(f"[{tf_name}] Running final model with {params}")

    precomputed = precompute_timeframe_arrays(open_p, high_p, low_p, close_p, tf_name)
    model = compute_hawkes_model(open_p, high_p, low_p, close_p, params, precomputed=precomputed)
    signals = generate_signals(
        model['signal_strength_0_3'],
        model['bullish_event_score'],
        model['bearish_event_score'],
        threshold
    )
    # No signals during warmup period (model not yet stable)
    warmup = get_warmup(tf_name)
    signals[:warmup] = 0
    trades = evaluate_trades(open_p, close_p, signals, holding_bars)
    metrics = compute_metrics(trades, tf_minutes, len(df))

    # Build full output DataFrame
    timestamps = df.index
    full_df = pd.DataFrame({
        'datetime': timestamps,
        'open': open_p,
        'high': high_p,
        'low': low_p,
        'close': close_p,
        'volume': df['volume'].to_numpy(),
        'log_return': model['log_return'],
        'rolling_vol': model['rolling_vol'],
        'vol_mean': model['vol_mean'],
        'large_return': model['large_return'],
        'positive_large_return': model['positive_large_return'],
        'negative_large_return': model['negative_large_return'],
        'volatility_spike': model['volatility_spike'],
        'breakout': model['breakout'],
        'breakdown': model['breakdown'],
        'positive_momentum_burst': model['positive_momentum_burst'],
        'negative_momentum_burst': model['negative_momentum_burst'],
        'momentum_burst': model['momentum_burst'],
        'bullish_event_score': model['bullish_event_score'],
        'bearish_event_score': model['bearish_event_score'],
        'directional_score': model['directional_score'],
        'intensity_score': model['intensity_score'],
        'hawkes_intensity': model['hawkes_intensity'],
        'normalized_intensity': model['normalized_intensity'],
        'signal_strength_0_3': model['signal_strength_0_3'],
        'signal': signals,
    })
    # Exclude warmup
    full_df = full_df.iloc[warmup:].copy()

    # Signals file
    signals_df = full_df[full_df['signal'] != 0].copy()
    signals_df['direction'] = np.where(signals_df['signal'] == 1, 'BUY', 'SELL')
    signals_df = signals_df[[
        'datetime', 'direction', 'signal_strength_0_3', 'normalized_intensity',
        'hawkes_intensity', 'bullish_event_score', 'bearish_event_score',
        'directional_score', 'close', 'volume',
        'large_return', 'volatility_spike', 'breakout', 'breakdown', 'momentum_burst'
    ]]
    signals_df.to_csv(os.path.join(output_dir, 'FINAL_SIGNALS.csv'), index=False)

    # Trades file with full columns
    if not trades.empty:
        trades = trades.rename(columns={'signal_idx': 'signal_candle_index'})
        trades['signal_datetime'] = timestamps[trades['signal_candle_index']]
        trades['entry_datetime'] = timestamps[trades['entry_idx']]
        trades['exit_datetime'] = timestamps[trades['exit_idx']]
        trades['timeframe'] = tf_name
        trades['signal_strength'] = model['signal_strength_0_3'][trades['signal_candle_index']]
        trades['normalized_intensity'] = model['normalized_intensity'][trades['signal_candle_index']]
        trades['hawkes_intensity'] = model['hawkes_intensity'][trades['signal_candle_index']]
        trades['bullish_event_score'] = model['bullish_event_score'][trades['signal_candle_index']]
        trades['bearish_event_score'] = model['bearish_event_score'][trades['signal_candle_index']]
        trades['directional_score'] = model['directional_score'][trades['signal_candle_index']]
        trades['holding_minutes'] = trades['holding_bars'] * tf_minutes
        # Convert percent return to price points using entry price
        trades['return_points'] = trades['return_percent'] * trades['entry_price'] / 100.0
        trades['trade_result'] = np.where(trades['return_percent'] > 0, 'WIN',
                                          np.where(trades['return_percent'] < 0, 'LOSS', 'BREAKEVEN'))
        for col in ['K', 'VOL_MULTIPLIER', 'ROLLING_WINDOW', 'DECAY', 'NORM_WINDOW', 'VOL_MEAN_WINDOW']:
            trades[col] = params[col]

        trades['trade_id'] = range(1, len(trades) + 1)
        trades = trades[[
            'trade_id', 'timeframe', 'signal_datetime', 'signal_candle_index', 'direction',
            'signal_strength', 'normalized_intensity', 'hawkes_intensity',
            'bullish_event_score', 'bearish_event_score', 'directional_score',
            'entry_datetime', 'entry_price', 'exit_datetime', 'exit_price',
            'holding_bars', 'holding_minutes', 'return_percent', 'return_points',
            'trade_result', 'exit_reason',
            'K', 'VOL_MULTIPLIER', 'ROLLING_WINDOW', 'DECAY', 'NORM_WINDOW', 'VOL_MEAN_WINDOW'
        ]]
        trades.to_csv(os.path.join(output_dir, 'FINAL_TRADES.csv'), index=False)
    else:
        trades = pd.DataFrame(columns=[
            'trade_id', 'timeframe', 'signal_datetime', 'signal_candle_index', 'direction',
            'signal_strength', 'normalized_intensity', 'hawkes_intensity',
            'bullish_event_score', 'bearish_event_score', 'directional_score',
            'entry_datetime', 'entry_price', 'exit_datetime', 'exit_price',
            'holding_bars', 'holding_minutes', 'return_percent', 'return_points',
            'trade_result', 'exit_reason',
            'K', 'VOL_MULTIPLIER', 'ROLLING_WINDOW', 'DECAY', 'NORM_WINDOW', 'VOL_MEAN_WINDOW'
        ])
        trades.to_csv(os.path.join(output_dir, 'FINAL_TRADES.csv'), index=False)

    # Look-ahead audit
    audit_passed, audit_details = run_look_ahead_audit(open_p, high_p, low_p, close_p, params, model, full_df, warmup)

    # Excel report
    write_final_excel_report(full_df, trades, metrics, final_config, audit_passed, output_dir=output_dir)

    # Console summary
    if print_summary:
        print_phase2_summary(final_config, metrics, len(signals_df), trades, audit_passed)

    return metrics, trades, signals_df, audit_passed


def run_phase2(final_config):
    """Run Phase 2 using only the selected Phase 1 configuration."""
    logger.info("=" * 60)
    logger.info("PHASE 2: FINAL SIGNAL GENERATION")
    logger.info("=" * 60)

    os.makedirs(PHASE2_DIR, exist_ok=True)

    tf_name = final_config['timeframe']
    metrics, trades, _, _ = run_phase2_for_timeframe(tf_name, final_config, PHASE2_DIR, print_summary=True)
    return metrics, trades


def run_look_ahead_audit(open_p, high_p, low_p, close_p, params, model, full_df, warmup):
    """
    Recompute model values sequentially on sampled candles using only past data.
    Compare to vectorized output.
    """
    rng = np.random.default_rng(42)
    n = len(open_p)
    rolling_window = int(params['ROLLING_WINDOW'])
    vol_mean_window = int(params['VOL_MEAN_WINDOW'])
    norm_window = int(params['NORM_WINDOW'])
    K = params['K']
    vol_mult = params['VOL_MULTIPLIER']
    decay = params['DECAY']

    lo = warmup + max(rolling_window, vol_mean_window, norm_window) + 5
    if lo >= n:
        return False, [{'error': 'Not enough data for audit'}]

    n_samples = min(50, n - lo - 1)
    sample_idx = rng.integers(lo, n - 1, size=n_samples)

    cols = ['log_return', 'rolling_vol', 'vol_mean', 'large_return',
            'volatility_spike', 'breakout', 'breakdown', 'momentum_burst',
            'intensity_score', 'hawkes_intensity', 'normalized_intensity']

    audit_details = []
    for i in sample_idx:
        hist_close = close_p[:i + 1]
        log_ret = np.log(hist_close[1:] / hist_close[:-1])

        rv_ser = pd.Series(log_ret).rolling(rolling_window).std()
        vm_ser = rv_ser.rolling(vol_mean_window).mean()
        rolling_vol = rv_ser.iloc[-1]
        vol_mean = vm_ser.iloc[-1]

        events = {
            'large_return': int(abs(log_ret[-1]) > K * rolling_vol),
            'volatility_spike': int(rolling_vol > vol_mean * vol_mult),
            'breakout': int(hist_close[-1] > hist_close[-(rolling_window + 1):-1].max()),
            'breakdown': int(hist_close[-1] < hist_close[-(rolling_window + 1):-1].min()),
            'momentum_burst': int(
                (log_ret[-1] > 0 and log_ret[-2] > 0 and log_ret[-3] > 0) or
                (log_ret[-1] < 0 and log_ret[-2] < 0 and log_ret[-3] < 0)
            ),
        }
        score = sum(WEIGHTS[k] * v for k, v in events.items())

        scores_full = model['intensity_score'][:i + 1]
        h = lfilter([1.0], [1.0, -decay], scores_full)
        hawkes_i = h[-1]

        win = h[-norm_window:]
        mn, mx = win.min(), win.max()
        norm_i = (hawkes_i - mn) / (mx - mn) if mx > mn else 0.0

        expected = {
            'log_return': log_ret[-1],
            'rolling_vol': rolling_vol,
            'vol_mean': vol_mean,
            'hawkes_intensity': hawkes_i,
            'normalized_intensity': norm_i,
            **events,
            'intensity_score': score,
        }

        for c, exp_val in expected.items():
            got = model[c][i]
            if abs(float(got) - float(exp_val)) > 1e-9:
                full_df_idx = i - warmup
                ts = str(full_df['datetime'].iloc[full_df_idx]) if 0 <= full_df_idx < len(full_df) else str(i)
                detail = {
                    'timestamp': ts,
                    'index': int(i),
                    'column': c,
                    'expected': float(exp_val),
                    'actual': float(got),
                }
                audit_details.append(detail)
                logger.error(f"AUDIT FAIL: {detail}")
                return False, audit_details

    logger.info(f"Look-ahead audit passed on {n_samples} sampled candles.")
    return True, audit_details


def write_final_excel_report(full_df, trades, metrics, final_config, audit_passed, output_dir=PHASE2_DIR):
    """Write FINAL_BACKTEST_REPORT.xlsx with all required sheets."""
    report_path = os.path.join(output_dir, 'FINAL_BACKTEST_REPORT.xlsx')
    temp_path = report_path + '.tmp.xlsx'

    try:
        with pd.ExcelWriter(temp_path, engine='openpyxl') as writer:
            # 1. Final Summary
            m = metrics
            summary = {
                'Metric': [
                    'Timeframe', 'K', 'VOL_MULTIPLIER', 'ROLLING_WINDOW', 'DECAY',
                    'NORM_WINDOW', 'VOL_MEAN_WINDOW', 'Signal Threshold', 'Holding Period (bars)',
                    'Total Signals', 'Total Trades', 'BUY Trades', 'SELL Trades',
                    'Win Rate', 'BUY Win Rate', 'SELL Win Rate', 'Average Return (%)',
                    'Median Return (%)', 'Total Return (%)', 'Profit Factor', 'Expectancy (%)',
                    'Maximum Drawdown (%)', 'Sharpe', 'Sortino', 'Average Holding Bars',
                    'Average Holding Minutes', 'Look-Ahead Audit'
                ],
                'Value': [
                    final_config['timeframe'],
                    final_config['K'],
                    final_config['VOL_MULTIPLIER'],
                    final_config['ROLLING_WINDOW'],
                    final_config['DECAY'],
                    final_config['NORM_WINDOW'],
                    final_config['VOL_MEAN_WINDOW'],
                    final_config['signal_threshold'],
                    final_config['holding_period'],
                    m['signal_count'],
                    m['trade_count'],
                    m['buy_metrics']['trade_count'],
                    m['sell_metrics']['trade_count'],
                    f"{m['win_rate']:.2%}",
                    f"{m['buy_metrics']['win_rate']:.2%}",
                    f"{m['sell_metrics']['win_rate']:.2%}",
                    f"{m['avg_return']:.4f}",
                    f"{m['median_return']:.4f}",
                    f"{m['total_return']:.4f}",
                    f"{m['profit_factor']:.3f}",
                    f"{m['expectancy']:.4f}",
                    f"{m['max_drawdown']:.4f}",
                    f"{m['sharpe']:.3f}",
                    f"{m['sortino']:.3f}",
                    f"{m['avg_holding_bars']:.2f}",
                    f"{m['avg_holding_minutes']:.2f}",
                    'PASS' if audit_passed else 'FAIL'
                ]
            }
            pd.DataFrame(summary).to_excel(writer, sheet_name='Final Summary', index=False)

            # 2. Final Trades
            if not trades.empty:
                trades.to_excel(writer, sheet_name='Final Trades', index=False)
            else:
                pd.DataFrame({'Message': ['No trades generated']}).to_excel(writer, sheet_name='Final Trades', index=False)

            # 3. BUY Analysis
            buy_trades = trades[trades['direction'] == 'BUY']
            buy_analysis = build_side_analysis(buy_trades, 'BUY')
            buy_analysis.to_excel(writer, sheet_name='BUY Analysis', index=False)

            # 4. SELL Analysis
            sell_trades = trades[trades['direction'] == 'SELL']
            sell_analysis = build_side_analysis(sell_trades, 'SELL')
            sell_analysis.to_excel(writer, sheet_name='SELL Analysis', index=False)

            # 5. Signal Strength Analysis
            sig_analysis = build_signal_strength_analysis(trades)
            sig_analysis.to_excel(writer, sheet_name='Signal Analysis', index=False)

            # 6. Event Analysis
            warmup = get_warmup(final_config['timeframe'])
            event_analysis = build_event_analysis(full_df, trades, warmup)
            event_analysis.to_excel(writer, sheet_name='Event Analysis', index=False)

            # 7. Equity Curve
            equity_df = build_equity_curve(trades)
            equity_df.to_excel(writer, sheet_name='Equity Curve', index=False)

            # 8. Drawdown
            dd_df = build_drawdown_curve(trades)
            dd_df.to_excel(writer, sheet_name='Drawdown', index=False)

            # 9. Model Parameters
            param_df = pd.DataFrame([{
                'Parameter': k,
                'Value': v
            } for k, v in final_config.items() if k not in ('metrics', 'data_period', 'score_weights', 'score_formula')])
            param_df.to_excel(writer, sheet_name='Model Parameters', index=False)

            # 10. Phase 1 Selection
            selection_df = pd.DataFrame([{
                'Item': 'Timeframe',
                'Value': final_config['timeframe']
            }, {
                'Item': 'Optimization Score',
                'Value': final_config['optimization_score']
            }, {
                'Item': 'Score Formula',
                'Value': final_config.get('score_formula', '')
            }] + [
                {'Item': f'Score Weight: {k}', 'Value': v}
                for k, v in final_config.get('score_weights', {}).items()
            ])
            selection_df.to_excel(writer, sheet_name='Phase 1 Selection', index=False)

            # Simple formatting
            for sheet_name in writer.sheets:
                ws = writer.sheets[sheet_name]
                for cell in ws[1]:
                    cell.fill = PatternFill('solid', fgColor='1F3864')
                    cell.font = Font(bold=True, color='FFFFFF')
                    cell.alignment = Alignment(horizontal='center')
                ws.freeze_panes = 'A2'

        if os.path.exists(report_path):
            os.remove(report_path)
        os.rename(temp_path, report_path)
        logger.info(f"Final backtest report saved: {report_path}")
    except Exception as e:
        logger.error(f"Error writing final Excel report: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def build_side_analysis(side_trades, label):
    """Build side-specific analysis DataFrame."""
    if side_trades.empty:
        return pd.DataFrame({'Metric': [f'{label} signals', f'{label} trades'], 'Value': [0, 0]})

    returns = side_trades['return_percent'].to_numpy(float)
    wins = returns > 0
    losses = returns < 0
    win_count = int(wins.sum())
    loss_count = int(losses.sum())
    win_rate = win_count / len(returns)
    avg_ret = float(np.mean(returns))
    med_ret = float(np.median(returns))
    gross_profit = float(np.sum(returns[wins]))
    gross_loss = float(np.sum(returns[losses]))
    pf = gross_profit / abs(gross_loss) if gross_loss != 0 else (np.inf if gross_profit > 0 else 0.0)
    if np.isinf(pf):
        pf = PF_CAP
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    dd = float((equity - peak).min())
    std = float(np.std(returns, ddof=1))
    sharpe = (avg_ret / std * np.sqrt(len(returns))) if std > 1e-12 else 0.0

    return pd.DataFrame({
        'Metric': [
            f'{label} signals', f'{label} trades', f'{label} wins', f'{label} losses',
            f'{label} win rate', f'{label} average return', f'{label} median return',
            f'{label} profit factor', f'{label} expectancy', f'{label} max drawdown', f'{label} Sharpe'
        ],
        'Value': [
            len(side_trades), len(side_trades), win_count, loss_count,
            f'{win_rate:.2%}', f'{avg_ret:.4f}', f'{med_ret:.4f}',
            f'{pf:.3f}', f'{avg_ret:.4f}', f'{dd:.4f}', f'{sharpe:.3f}'
        ]
    })


def build_signal_strength_analysis(trades):
    """Bucket final trades by signal strength."""
    if trades.empty or 'signal_strength' not in trades.columns:
        return pd.DataFrame({
            'Bucket': [], 'Signal Count': [], 'BUY Count': [], 'SELL Count': [],
            'Win Rate': [], 'Average Return': [], 'Profit Factor': []
        })

    buckets = [
        (1.50, 2.00), (2.00, 2.25), (2.25, 2.50),
        (2.50, 2.75), (2.75, 3.00)
    ]
    rows = []
    for lo, hi in buckets:
        mask = (trades['signal_strength'] > lo) & (trades['signal_strength'] <= hi)
        sub = trades[mask]
        if sub.empty:
            rows.append({
                'Bucket': f'{lo:.2f} - {hi:.2f}',
                'Signal Count': 0, 'BUY Count': 0, 'SELL Count': 0,
                'Win Rate': '0.00%', 'Average Return': 0.0, 'Profit Factor': 0.0
            })
            continue
        returns = sub['return_percent'].to_numpy(float)
        wins = returns > 0
        losses = returns < 0
        gp = float(np.sum(returns[wins]))
        gl = float(np.sum(returns[losses]))
        pf = gp / abs(gl) if gl != 0 else (np.inf if gp > 0 else 0.0)
        if np.isinf(pf):
            pf = PF_CAP
        rows.append({
            'Bucket': f'{lo:.2f} - {hi:.2f}',
            'Signal Count': len(sub),
            'BUY Count': int((sub['direction'] == 'BUY').sum()),
            'SELL Count': int((sub['direction'] == 'SELL').sum()),
            'Win Rate': f"{np.mean(wins):.2%}",
            'Average Return': float(np.mean(returns)),
            'Profit Factor': pf
        })
    return pd.DataFrame(rows)


def build_event_analysis(full_df, trades, warmup_offset):
    """Analyze final signals based on event combinations."""
    if trades.empty:
        return pd.DataFrame({
            'Category': [], 'Signal Count': [], 'Win Rate': [],
            'Average Return': [], 'Profit Factor': []
        })

    # Build signal-time -> trade mapping by signal index
    sig_idx = trades['signal_candle_index'].to_numpy(int) - warmup_offset
    returns = trades['return_percent'].to_numpy(float)

    categories = {
        'BREAKOUT only': (
            (full_df['breakout'].iloc[sig_idx].to_numpy() == 1) &
            (full_df['positive_large_return'].iloc[sig_idx].to_numpy() == 0) &
            (full_df['positive_momentum_burst'].iloc[sig_idx].to_numpy() == 0)
        ),
        'BREAKDOWN only': (
            (full_df['breakdown'].iloc[sig_idx].to_numpy() == 1) &
            (full_df['negative_large_return'].iloc[sig_idx].to_numpy() == 0) &
            (full_df['negative_momentum_burst'].iloc[sig_idx].to_numpy() == 0)
        ),
        'BREAKOUT + positive momentum': (
            (full_df['breakout'].iloc[sig_idx].to_numpy() == 1) &
            (full_df['positive_momentum_burst'].iloc[sig_idx].to_numpy() == 1)
        ),
        'BREAKDOWN + negative momentum': (
            (full_df['breakdown'].iloc[sig_idx].to_numpy() == 1) &
            (full_df['negative_momentum_burst'].iloc[sig_idx].to_numpy() == 1)
        ),
        'positive large return + breakout': (
            (full_df['positive_large_return'].iloc[sig_idx].to_numpy() == 1) &
            (full_df['breakout'].iloc[sig_idx].to_numpy() == 1)
        ),
        'negative large return + breakdown': (
            (full_df['negative_large_return'].iloc[sig_idx].to_numpy() == 1) &
            (full_df['breakdown'].iloc[sig_idx].to_numpy() == 1)
        ),
        'volatility spike + bullish event': (
            (full_df['volatility_spike'].iloc[sig_idx].to_numpy() == 1) &
            (full_df['bullish_event_score'].iloc[sig_idx].to_numpy() > 0)
        ),
        'volatility spike + bearish event': (
            (full_df['volatility_spike'].iloc[sig_idx].to_numpy() == 1) &
            (full_df['bearish_event_score'].iloc[sig_idx].to_numpy() > 0)
        ),
    }

    rows = []
    for cat, mask in categories.items():
        sub_returns = returns[mask]
        if len(sub_returns) == 0:
            rows.append({
                'Category': cat, 'Signal Count': 0, 'Win Rate': '0.00%',
                'Average Return': 0.0, 'Profit Factor': 0.0
            })
            continue
        wins = sub_returns > 0
        losses = sub_returns < 0
        gp = float(np.sum(sub_returns[wins]))
        gl = float(np.sum(sub_returns[losses]))
        pf = gp / abs(gl) if gl != 0 else (np.inf if gp > 0 else 0.0)
        if np.isinf(pf):
            pf = PF_CAP
        rows.append({
            'Category': cat,
            'Signal Count': len(sub_returns),
            'Win Rate': f"{np.mean(wins):.2%}",
            'Average Return': float(np.mean(sub_returns)),
            'Profit Factor': pf
        })
    return pd.DataFrame(rows)


def build_equity_curve(trades):
    """Build cumulative equity curve from trades."""
    if trades.empty:
        return pd.DataFrame({'trade_id': [], 'datetime': [], 'equity': []})
    returns = trades['return_percent'].to_numpy(float)
    equity = np.cumsum(returns)
    return pd.DataFrame({
        'trade_id': trades['trade_id'].to_numpy(),
        'datetime': trades['exit_datetime'].to_numpy(),
        'equity': equity
    })


def build_drawdown_curve(trades):
    """Build drawdown curve from trades."""
    if trades.empty:
        return pd.DataFrame({'trade_id': [], 'datetime': [], 'drawdown': []})
    returns = trades['return_percent'].to_numpy(float)
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    return pd.DataFrame({
        'trade_id': trades['trade_id'].to_numpy(),
        'datetime': trades['exit_datetime'].to_numpy(),
        'drawdown': dd
    })


def print_phase2_summary(final_config, metrics, total_signals, trades, audit_passed):
    """Print Phase 2 and look-ahead audit summary to console."""
    m = metrics
    buy_count = int((trades['direction'] == 'BUY').sum()) if not trades.empty else 0
    sell_count = int((trades['direction'] == 'SELL').sum()) if not trades.empty else 0

    print("\n" + "=" * 60)
    print("PHASE 2 - FINAL SIGNAL GENERATION")
    print("=" * 60)
    print(f"Timeframe: {final_config['timeframe']}")
    print(f"Model parameters: K={final_config['K']}, VOL_MULT={final_config['VOL_MULTIPLIER']}, "
          f"ROLLING={final_config['ROLLING_WINDOW']}, DECAY={final_config['DECAY']}, "
          f"NORM={final_config['NORM_WINDOW']}, VOL_MEAN={final_config['VOL_MEAN_WINDOW']}")
    print(f"Signal threshold: {final_config['signal_threshold']}")
    print(f"Holding period: {final_config['holding_period']}")
    print(f"Total Signals: {total_signals}")
    print(f"BUY Signals: {int((trades['direction'] == 'BUY').sum()) if not trades.empty else 0}")
    print(f"SELL Signals: {int((trades['direction'] == 'SELL').sum()) if not trades.empty else 0}")
    print(f"Total Trades: {m['trade_count']}")
    print(f"BUY Trades: {buy_count}")
    print(f"SELL Trades: {sell_count}")
    print(f"Total Win Rate: {m['win_rate']:.2%}")
    print(f"BUY Win Rate: {m['buy_metrics']['win_rate']:.2%}")
    print(f"SELL Win Rate: {m['sell_metrics']['win_rate']:.2%}")
    print(f"Average Return: {m['avg_return']:.4f}%")
    print(f"Profit Factor: {m['profit_factor']:.3f}")
    print(f"Expectancy: {m['expectancy']:.4f}%")
    print(f"Maximum Drawdown: {m['max_drawdown']:.4f}%")
    print(f"Sharpe: {m['sharpe']:.3f}")
    print(f"Sortino: {m['sortino']:.3f}")
    print("\n" + "=" * 60)
    print("LOOK-AHEAD AUDIT")
    print("=" * 60)
    print("PASS" if audit_passed else "FAIL")
    print("\n" + "=" * 60)
    print("IMPORTANT")
    print("=" * 60)
    print("Phase 1 is FULL-HISTORY IN-SAMPLE optimization.")
    print("Phase 2 uses ONLY the selected Phase 1 timeframe and parameters.")
    print("Do not claim these results are out-of-sample or guaranteed to work in live trading.")
    print("=" * 60)


# ==================================================================
# ALL-TIMEFRAME FINAL SIGNAL GENERATION
# ==================================================================
def generate_all_timeframe_final_results():
    """
    After Phase 1 is complete, generate final signals and backtest reports
    for EVERY timeframe using that timeframe's own best configuration.
    Produces a master summary comparing all timeframes.
    """
    logger.info("=" * 60)
    logger.info("GENERATING FINAL SIGNALS FOR ALL TIMEFRAMES")
    logger.info("=" * 60)

    all_tf_dir = os.path.join(OUTPUT_ROOT, 'ALL_TIMEFRAMES_FINAL')
    os.makedirs(all_tf_dir, exist_ok=True)

    summary_records = []
    timeframe_dirs = sorted([
        d for d in os.listdir(os.path.join(PHASE1_DIR, 'timeframe_results'))
        if os.path.isdir(os.path.join(PHASE1_DIR, 'timeframe_results', d))
    ])

    for tf_name in timeframe_dirs:
        best_json = os.path.join(PHASE1_DIR, 'timeframe_results', tf_name, 'best_config.json')
        if not os.path.exists(best_json):
            logger.warning(f"[{tf_name}] No best_config.json found; skipping")
            continue

        with open(best_json, 'r') as f:
            tf_result = json.load(f)

        best = tf_result.get('best_config')
        if best is None:
            logger.warning(f"[{tf_name}] No valid best config; skipping")
            continue

        # Build a final_config-like dict for this timeframe
        config = {
            'timeframe': tf_name,
            'tf_minutes': tf_result.get('tf_minutes', parse_timeframe(tf_name)),
            'K': best['K'],
            'VOL_MULTIPLIER': best['VOL_MULTIPLIER'],
            'ROLLING_WINDOW': best['ROLLING_WINDOW'],
            'DECAY': best['DECAY'],
            'NORM_WINDOW': best['NORM_WINDOW'],
            'VOL_MEAN_WINDOW': best['VOL_MEAN_WINDOW'],
            'signal_threshold': best['threshold'],
            'holding_period': best['holding_bars'],
            'optimization_score': tf_result.get('best_score', 0.0),
        }

        out_dir = os.path.join(all_tf_dir, tf_name)
        try:
            metrics, trades, signals_df, audit_passed = run_phase2_for_timeframe(
                tf_name, config, out_dir, print_summary=False
            )
        except Exception as e:
            logger.error(f"[{tf_name}] Error generating final signals: {e}")
            logger.error(traceback.format_exc())
            continue

        if metrics is None:
            logger.warning(f"[{tf_name}] No metrics produced; skipping summary")
            continue

        rec = {
            'timeframe': tf_name,
            'tf_minutes': config['tf_minutes'],
            'K': config['K'],
            'VOL_MULTIPLIER': config['VOL_MULTIPLIER'],
            'ROLLING_WINDOW': config['ROLLING_WINDOW'],
            'DECAY': config['DECAY'],
            'NORM_WINDOW': config['NORM_WINDOW'],
            'VOL_MEAN_WINDOW': config['VOL_MEAN_WINDOW'],
            'signal_threshold': config['signal_threshold'],
            'holding_period': config['holding_period'],
            'optimization_score': config['optimization_score'],
            'total_signals': len(signals_df),
            'buy_signals': int((signals_df['direction'] == 'BUY').sum()) if not signals_df.empty else 0,
            'sell_signals': int((signals_df['direction'] == 'SELL').sum()) if not signals_df.empty else 0,
            'total_trades': metrics['trade_count'],
            'buy_trades': metrics['buy_metrics']['trade_count'],
            'sell_trades': metrics['sell_metrics']['trade_count'],
            'win_rate': metrics['win_rate'],
            'buy_win_rate': metrics['buy_metrics']['win_rate'],
            'sell_win_rate': metrics['sell_metrics']['win_rate'],
            'avg_return': metrics['avg_return'],
            'median_return': metrics['median_return'],
            'total_return': metrics['total_return'],
            'profit_factor': metrics['profit_factor'],
            'expectancy': metrics['expectancy'],
            'max_drawdown': metrics['max_drawdown'],
            'sharpe': metrics['sharpe'],
            'sortino': metrics['sortino'],
            'avg_holding_bars': metrics['avg_holding_bars'],
            'avg_holding_minutes': metrics['avg_holding_minutes'],
            'look_ahead_audit': 'PASS' if audit_passed else 'FAIL',
        }
        summary_records.append(rec)
        logger.info(
            f"[{tf_name}] Final signals: {rec['total_signals']} | "
            f"Trades: {rec['total_trades']} | WR: {rec['win_rate']:.2%} | "
            f"PF: {rec['profit_factor']:.3f} | Sharpe: {rec['sharpe']:.3f}"
        )

    if not summary_records:
        logger.error("No timeframe final results generated")
        return

    summary_df = pd.DataFrame(summary_records)
    summary_df = summary_df.sort_values('optimization_score', ascending=False)
    summary_df.to_csv(os.path.join(all_tf_dir, 'ALL_TIMEFRAMES_FINAL_SUMMARY.csv'), index=False)
    summary_df.to_excel(os.path.join(all_tf_dir, 'ALL_TIMEFRAMES_FINAL_SUMMARY.xlsx'), index=False)

    logger.info(f"All-timeframe final summary saved: {all_tf_dir}")
    return summary_df


# ==================================================================
# MAIN
# ==================================================================
def main():
    t_start = time.time()
    logger.info("Starting XAUUSD Hawkes Two-Phase Optimization Pipeline")
    logger.info(f"Output directory: {OUTPUT_ROOT}")

    final_config = run_phase1()
    if final_config is None:
        logger.error("Phase 1 produced no valid configuration. Stopping.")
        print("\nPHASE 1 FAILED: No valid timeframe/configuration found.")
        return

    # Print Phase 1 summary exactly as requested
    print("\n" + "=" * 60)
    print("PHASE 1 - HAWKES MODEL OPTIMIZATION")
    print("=" * 60)
    print(f"Timeframes tested: {'1m-15m'}")
    print(f"CPU cores: {os.cpu_count()}")
    print(f"Workers: {MAX_WORKERS}")

    # Reload valid/failed from saved reports if needed; here we approximate
    print(f"Valid timeframes: see {os.path.join(PHASE1_DIR, 'DATA_QUALITY_REPORT.csv')}")
    print(f"Failed timeframes: see {os.path.join(PHASE1_DIR, 'DATA_QUALITY_REPORT.csv')}")

    print("\n" + "-" * 40)
    print("FINAL SELECTED TIMEFRAME")
    print("-" * 40)
    print(f"Timeframe: {final_config['timeframe']}")
    print(f"Optimization Score: {final_config['optimization_score']:.4f}")
    print(f"K: {final_config['K']}")
    print(f"VOL_MULTIPLIER: {final_config['VOL_MULTIPLIER']}")
    print(f"ROLLING_WINDOW: {final_config['ROLLING_WINDOW']}")
    print(f"DECAY: {final_config['DECAY']}")
    print(f"NORM_WINDOW: {final_config['NORM_WINDOW']}")
    print(f"VOL_MEAN_WINDOW: {final_config['VOL_MEAN_WINDOW']}")
    print(f"Signal Threshold: {final_config['signal_threshold']}")
    print(f"Holding Period: {final_config['holding_period']}")
    m = final_config['metrics']
    print(f"Total Trades: {m['trade_count']}")
    print(f"BUY: {m['buy_metrics']['trade_count']}")
    print(f"SELL: {m['sell_metrics']['trade_count']}")
    print(f"Win Rate: {m['win_rate']:.2%}")
    print(f"BUY Win Rate: {m['buy_metrics']['win_rate']:.2%}")
    print(f"SELL Win Rate: {m['sell_metrics']['win_rate']:.2%}")
    print(f"Average Return: {m['avg_return']:.4f}%")
    print(f"Profit Factor: {m['profit_factor']:.3f}")
    print(f"Expectancy: {m['expectancy']:.4f}%")
    print(f"Maximum Drawdown: {m['max_drawdown']:.4f}%")
    print(f"Sharpe: {m['sharpe']:.3f}")
    print(f"Sortino: {m['sortino']:.3f}")
    print("\n" + "=" * 60)
    print("PHASE 1 COMPLETE")
    print("=" * 60)
    print(f"Selected configuration saved to: {os.path.join(PHASE1_DIR, 'BEST_TIMEFRAME.json')}")

    run_phase2(final_config)

    logger.info(f"Pipeline complete in {time.time() - t_start:.1f}s")


if __name__ == '__main__':
    main()
