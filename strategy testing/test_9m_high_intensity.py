#!/usr/bin/env python3
"""Test 9m Hawkes band with intensity_score minimum thresholds >=3, >=4, >=5."""

import os
import sys
import logging
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

BASE_DIR = r'E:\strategy testing'
DATA_ROOT = Path(BASE_DIR) / 'XAU_Yearly_Data' / 'XAUUSD_HISTDATA'
RESULT_DIR = Path(BASE_DIR) / 'XAUUSD_Hawkes_Two_Phase_Optimization' / '9M_HIGH_INTENSITY'

WEIGHTS = {
    'large_return': 1.0,
    'volatility_spike': 1.0,
    'breakout': 2.0,
    'breakdown': 2.0,
    'momentum_burst': 1.0,
}

PARAMS = {
    'K': 2.5,
    'VOL_MULTIPLIER': 2.5,
    'ROLLING_WINDOW': 10,
    'DECAY': 0.9,
    'NORM_WINDOW': 200,
    'VOL_MEAN_WINDOW': 50,
}

WARMUP = 160
MIN_TRADES = 50

BANDS = [
    (1.0, 4.0),
    (2.5, 9.0),
    (1.0, 9.0),
    (2.0, 6.0),
    (2.5, 6.0),
]
MIN_INTENSITY = [0, 1, 2, 3, 4, 5]
HOLDING_PERIODS = [8, 10, 15, 20]

os.makedirs(RESULT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(RESULT_DIR / 'high_intensity.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('9mHighIntensity')


def load_data():
    tf_path = DATA_ROOT / '9m'
    csv_files = sorted(tf_path.glob('*.csv'))
    frames = [pd.read_csv(f) for f in csv_files]
    df = pd.concat(frames, ignore_index=True)
    df.columns = df.columns.str.strip().str.lower()
    df['datetime'] = pd.to_datetime(df['datetime'], format='mixed', dayfirst=True)
    df = df.sort_values('datetime').drop_duplicates(subset='datetime', keep='first')
    df = df.dropna(subset=['open','high','low','close'])
    df = df.set_index('datetime')
    df['volume'] = 0
    return df[['open','high','low','close','volume']]


def compute_model(df, params):
    close_p = df['close'].to_numpy(dtype=np.float64)
    open_p = df['open'].to_numpy(dtype=np.float64)
    n = len(close_p)

    K = params['K']
    vol_mult = params['VOL_MULTIPLIER']
    rolling_window = int(params['ROLLING_WINDOW'])
    vol_mean_window = int(params['VOL_MEAN_WINDOW'])
    decay = params['DECAY']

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

    intensity_score = (
        WEIGHTS['large_return'] * large_return +
        WEIGHTS['volatility_spike'] * volatility_spike +
        WEIGHTS['breakout'] * breakout +
        WEIGHTS['breakdown'] * breakdown +
        WEIGHTS['momentum_burst'] * momentum_burst
    ).astype(np.float64)

    hawkes_intensity = lfilter([1.0], [1.0, -decay], intensity_score)

    positive_large_return = ((large_return == 1) & (log_return > 0)).astype(np.int8)
    negative_large_return = ((large_return == 1) & (log_return < 0)).astype(np.int8)

    bullish_event_score = (
        positive_large_return * WEIGHTS['large_return'] +
        breakout * WEIGHTS['breakout'] +
        pos_burst.astype(np.int8) * WEIGHTS['momentum_burst']
    )
    bearish_event_score = (
        negative_large_return * WEIGHTS['large_return'] +
        breakdown * WEIGHTS['breakdown'] +
        neg_burst.astype(np.int8) * WEIGHTS['momentum_burst']
    )

    return {
        'open': open_p,
        'close': close_p,
        'hawkes_intensity': hawkes_intensity,
        'intensity_score': intensity_score,
        'bullish_event_score': bullish_event_score,
        'bearish_event_score': bearish_event_score,
    }


def evaluate_trades(open_p, close_p, signals, holding_bars):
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
    exit_idx = entry_idx + holding_bars
    data_end = exit_idx >= n
    exit_idx_clipped = np.minimum(exit_idx, n - 1)
    exit_price = np.where(data_end, close_p[-1], open_p[exit_idx_clipped])
    entry_price = open_p[entry_idx]
    return_pct = np.where(
        direction == 1,
        (exit_price - entry_price) / entry_price * 100.0,
        (entry_price - exit_price) / entry_price * 100.0
    )
    return pd.DataFrame({
        'direction': np.where(direction == 1, 'BUY', 'SELL'),
        'return_percent': return_pct,
    })


def compute_metrics(trades, tf_minutes, total_bars):
    if trades.empty:
        return None
    returns = trades['return_percent'].to_numpy(dtype=float)
    directions = trades['direction'].to_numpy()
    trade_count = len(returns)
    wins = returns > 0
    losses = returns < 0
    win_rate = wins.sum() / trade_count
    avg_return = float(np.mean(returns))
    total_return = float(np.sum(returns))
    gross_profit = float(np.sum(returns[wins]))
    gross_loss = float(np.sum(returns[losses]))
    profit_factor = gross_profit / abs(gross_loss) if gross_loss != 0 else 0.0
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    max_drawdown = float((equity - peak).min())
    ret_std = float(np.std(returns, ddof=1))
    bars_per_year = 365.0 * 24.0 * 60.0 / tf_minutes
    trade_frequency = trade_count / max(1, total_bars) * bars_per_year
    sharpe = (avg_return / ret_std * np.sqrt(trade_frequency)) if ret_std > 1e-12 else 0.0
    downside = returns[returns < 0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) > 0 else 0.0
    sortino = (avg_return / downside_std * np.sqrt(trade_frequency)) if downside_std > 1e-12 else 0.0
    return {
        'trade_count': trade_count,
        'win_count': int(wins.sum()),
        'loss_count': int(losses.sum()),
        'win_rate': win_rate,
        'avg_return': avg_return,
        'total_return': total_return,
        'profit_factor': profit_factor,
        'max_drawdown': max_drawdown,
        'sharpe': sharpe,
        'sortino': sortino,
        'buy_win_rate': float(np.mean(returns[directions == 'BUY'] > 0)) if (directions == 'BUY').any() else 0,
        'sell_win_rate': float(np.mean(returns[directions == 'SELL'] > 0)) if (directions == 'SELL').any() else 0,
    }


def compute_score(metrics):
    if metrics is None or metrics['trade_count'] < MIN_TRADES:
        return -np.inf
    w = {
        'win_rate': 100.0,
        'profit_factor': 10.0,
        'expectancy': 100.0,
        'avg_return': 100.0,
        'sharpe': 10.0,
        'total_return': 1.0,
        'max_drawdown': 5.0,
        'trade_penalty': 1000.0,
    }
    pf_cap = 5.0
    score = 0.0
    score += w['win_rate'] * metrics['win_rate']
    score += w['profit_factor'] * min(metrics['profit_factor'], pf_cap)
    score += w['expectancy'] * metrics['avg_return']
    score += w['avg_return'] * metrics['avg_return']
    score += w['sharpe'] * max(metrics['sharpe'], 0.0)
    score += w['total_return'] * (metrics['total_return'] / max(1, metrics['trade_count']))
    score -= w['max_drawdown'] * abs(metrics['max_drawdown'])
    score -= w['trade_penalty'] * max(0, MIN_TRADES - metrics['trade_count'])
    return score


def test_config(model, h_low, h_high, min_is, holding_bars, total_bars):
    h = model['hawkes_intensity']
    intensity_score = model['intensity_score']
    bullish = model['bullish_event_score']
    bearish = model['bearish_event_score']

    in_band = (h > h_low) & (h < h_high)
    if min_is > 0:
        in_band = in_band & (intensity_score >= min_is)

    buy = in_band & (bullish > bearish)
    sell = in_band & (bearish > bullish)
    signals = np.zeros(len(h), dtype=np.int8)
    signals[buy] = 1
    signals[sell] = -1
    signals[:WARMUP] = 0

    trades = evaluate_trades(model['open'], model['close'], signals, holding_bars)
    metrics = compute_metrics(trades, 9, total_bars)
    score = compute_score(metrics)
    return metrics, score


def main():
    logger.info("Loading 9m data...")
    df = load_data()
    total_bars = len(df)
    logger.info(f"Loaded {total_bars:,} bars")

    logger.info("Computing model...")
    model = compute_model(df, PARAMS)

    results = []
    for h_low, h_high in BANDS:
        for min_is in MIN_INTENSITY:
            for holding in HOLDING_PERIODS:
                metrics, score = test_config(model, h_low, h_high, min_is, holding, total_bars)
                rec = {
                    'h_low': h_low,
                    'h_high': h_high,
                    'min_intensity_score': f">={min_is}" if min_is > 0 else "no filter",
                    'holding_bars': holding,
                    'score': score,
                }
                if metrics:
                    rec.update({
                        'trade_count': metrics['trade_count'],
                        'win_rate': metrics['win_rate'],
                        'avg_return': metrics['avg_return'],
                        'total_return': metrics['total_return'],
                        'profit_factor': metrics['profit_factor'],
                        'max_drawdown': metrics['max_drawdown'],
                        'sharpe': metrics['sharpe'],
                        'sortino': metrics['sortino'],
                        'buy_win_rate': metrics['buy_win_rate'],
                        'sell_win_rate': metrics['sell_win_rate'],
                    })
                else:
                    rec.update({k: np.nan for k in [
                        'trade_count','win_rate','avg_return','total_return','profit_factor',
                        'max_drawdown','sharpe','sortino','buy_win_rate','sell_win_rate'
                    ]})
                results.append(rec)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('score', ascending=False)
    results_df.to_csv(RESULT_DIR / '9m_high_intensity_results.csv', index=False)

    logger.info("\n" + "=" * 90)
    logger.info("TOP 25 CONFIGURATIONS (intensity_score >= threshold)")
    logger.info("=" * 90)
    logger.info("\n" + results_df.head(25).to_string(index=False))

    logger.info("\n" + "=" * 90)
    logger.info("FOCUS: intensity_score >= 3 / >= 4 / >= 5")
    logger.info("=" * 90)
    focus = results_df[results_df['min_intensity_score'].isin(['>=3', '>=4', '>=5'])].sort_values('score', ascending=False)
    logger.info("\n" + focus.to_string(index=False))


if __name__ == '__main__':
    main()
