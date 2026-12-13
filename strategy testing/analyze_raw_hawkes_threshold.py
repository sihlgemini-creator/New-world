#!/usr/bin/env python3
"""
Test raw Hawkes intensity (H_t) threshold signal rule across all timeframes.

Instead of using normalized_intensity * 3, this tests:
  BUY if H_t > threshold AND bullish_event_score > bearish_event_score
  SELL if H_t > threshold AND bearish_event_score > bullish_event_score

For each timeframe we use the already-optimized Hawkes parameters and only
search H_t thresholds and holding periods.
"""

import os
import sys
import json
import time
import logging
import itertools
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.signal import lfilter

BASE_DIR = r'E:\strategy testing'
DATA_ROOT = Path(BASE_DIR) / 'XAU_Yearly_Data' / 'XAUUSD_HISTDATA'
OUTPUT_ROOT = Path(BASE_DIR) / 'XAUUSD_Hawkes_Two_Phase_Optimization'
SUMMARY_CSV = OUTPUT_ROOT / 'ALL_TIMEFRAMES_FINAL' / 'ALL_TIMEFRAMES_FINAL_SUMMARY.csv'
RESULT_DIR = OUTPUT_ROOT / 'RAW_HAWKES_THRESHOLD_ANALYSIS'

TIMEFRAMES = [f'{i}m' for i in range(15, 0, -1)]
WEIGHTS = {
    'large_return': 1.0,
    'volatility_spike': 1.0,
    'breakout': 2.0,
    'breakdown': 2.0,
    'momentum_burst': 1.0,
}
WARMUP_MINUTES = 1440
MIN_TRADES = 50
MAX_WORKERS = os.cpu_count()

# Search space
H_THRESHOLDS = [2.0, 3.0, 3.5, 3.8, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0]
HOLDING_PERIODS = [8, 10, 15, 20]
INTENSITY_SCORE_FILTERS = [0, 1, 2, 3]  # 0 means no filter

os.makedirs(RESULT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(RESULT_DIR / 'raw_hawkes_threshold.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('RawHawkesThreshold')


def parse_timeframe(tf_str):
    return int(tf_str.replace('m', ''))


def get_warmup(tf_name):
    return max(100, WARMUP_MINUTES // parse_timeframe(tf_name))


def load_timeframe_data(tf_name):
    tf_minutes = parse_timeframe(tf_name)
    tf_path = DATA_ROOT / tf_name
    if not tf_path.is_dir():
        return None

    csv_files = sorted(tf_path.glob('*.csv'))
    if not csv_files:
        return None

    frames = []
    for f in csv_files:
        df = pd.read_csv(f)
        df.columns = df.columns.str.strip().str.lower()
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)

    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], format='mixed', dayfirst=True)
    elif 'date' in df.columns and 'time' in df.columns:
        df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['time'].astype(str), dayfirst=True)
    else:
        return None

    required = ['open', 'high', 'low', 'close']
    if not all(c in df.columns for c in required):
        return None

    df = df.sort_values('datetime').drop_duplicates(subset='datetime', keep='first')
    df = df.dropna(subset=required)
    df = df.set_index('datetime')
    if 'volume' not in df.columns:
        df['volume'] = 0
    df = df[['open', 'high', 'low', 'close', 'volume']]

    diffs = df.index.to_series().diff().dropna().dt.total_seconds() / 60.0
    detected = diffs.mode().iloc[0] if not diffs.mode().empty else diffs.median()
    if abs(detected - tf_minutes) > 1e-6:
        return None

    return df


def compute_model(open_p, high_p, low_p, close_p, params):
    K = params['K']
    vol_mult = params['VOL_MULTIPLIER']
    rolling_window = int(params['ROLLING_WINDOW'])
    vol_mean_window = int(params['VOL_MEAN_WINDOW'])
    decay = params['DECAY']

    n = len(close_p)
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

    holding_actual = np.where(data_end, n - 1 - entry_idx, holding_bars)

    return pd.DataFrame({
        'direction': np.where(direction == 1, 'BUY', 'SELL'),
        'return_percent': return_pct,
        'holding_bars': holding_actual.astype(int),
    })


def compute_metrics(trades, tf_minutes, total_bars):
    if trades.empty:
        return None
    returns = trades['return_percent'].to_numpy(dtype=float)
    directions = trades['direction'].to_numpy()
    trade_count = len(returns)
    wins = returns > 0
    losses = returns < 0
    win_count = int(wins.sum())
    loss_count = int(losses.sum())
    win_rate = win_count / trade_count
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

    buy_mask = directions == 'BUY'
    sell_mask = directions == 'SELL'
    buy_returns = returns[buy_mask]
    sell_returns = returns[sell_mask]

    def side_metrics(side_returns):
        if len(side_returns) == 0:
            return {'trade_count': 0, 'win_rate': 0.0, 'avg_return': 0.0, 'profit_factor': 0.0}
        sw = side_returns > 0
        sl = side_returns < 0
        sp = float(np.sum(side_returns[sw]))
        sll = float(np.sum(side_returns[sl]))
        pf = sp / abs(sll) if sll != 0 else 0.0
        return {
            'trade_count': len(side_returns),
            'win_rate': float(np.mean(sw)),
            'avg_return': float(np.mean(side_returns)),
            'profit_factor': pf,
        }

    return {
        'trade_count': trade_count,
        'win_count': win_count,
        'loss_count': loss_count,
        'win_rate': win_rate,
        'avg_return': avg_return,
        'total_return': total_return,
        'profit_factor': profit_factor,
        'max_drawdown': max_drawdown,
        'sharpe': sharpe,
        'buy_metrics': side_metrics(buy_returns),
        'sell_metrics': side_metrics(sell_returns),
        'avg_holding_bars': float(trades['holding_bars'].mean()),
    }


def compute_score(metrics):
    if metrics is None or metrics['trade_count'] < MIN_TRADES:
        return -np.inf
    # Same weights as original for comparability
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


def test_one_combination(open_p, close_p, model, h_threshold, holding_bars, min_intensity_score, tf_name, total_bars):
    hawkes_intensity = model['hawkes_intensity']
    intensity_score = model['intensity_score']
    bullish = model['bullish_event_score']
    bearish = model['bearish_event_score']

    above = hawkes_intensity > h_threshold
    if min_intensity_score > 0:
        above = above & (intensity_score >= min_intensity_score)

    buy = above & (bullish > bearish)
    sell = above & (bearish > bullish)
    signals = np.zeros(len(hawkes_intensity), dtype=np.int8)
    signals[buy] = 1
    signals[sell] = -1

    warmup = get_warmup(tf_name)
    signals[:warmup] = 0

    trades = evaluate_trades(open_p, close_p, signals, holding_bars)
    tf_minutes = parse_timeframe(tf_name)
    metrics = compute_metrics(trades, tf_minutes, total_bars)
    score = compute_score(metrics)
    return h_threshold, holding_bars, min_intensity_score, metrics, score


def analyze_timeframe(tf_name, config):
    logger.info(f"[{tf_name}] Loading data...")
    df = load_timeframe_data(tf_name)
    if df is None:
        logger.error(f"[{tf_name}] Failed to load data")
        return None

    total_bars = len(df)
    open_p = df['open'].to_numpy(dtype=np.float64)
    close_p = df['close'].to_numpy(dtype=np.float64)

    logger.info(f"[{tf_name}] Computing Hawkes model...")
    model = compute_model(open_p, df['high'].to_numpy(), df['low'].to_numpy(), close_p, config)

    logger.info(f"[{tf_name}] Testing {len(H_THRESHOLDS)} thresholds x {len(HOLDING_PERIODS)} holdings x {len(INTENSITY_SCORE_FILTERS)} intensity filters...")
    results = []
    for h_threshold, holding_bars, min_is in itertools.product(H_THRESHOLDS, HOLDING_PERIODS, INTENSITY_SCORE_FILTERS):
        h_threshold, holding_bars, min_is, metrics, score = test_one_combination(
            open_p, close_p, model, h_threshold, holding_bars, min_is, tf_name, total_bars
        )
        rec = {
            'timeframe': tf_name,
            'tf_minutes': parse_timeframe(tf_name),
            'h_threshold': h_threshold,
            'holding_bars': holding_bars,
            'min_intensity_score': min_is,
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
                'buy_trade_count': metrics['buy_metrics']['trade_count'],
                'buy_win_rate': metrics['buy_metrics']['win_rate'],
                'sell_trade_count': metrics['sell_metrics']['trade_count'],
                'sell_win_rate': metrics['sell_metrics']['win_rate'],
                'avg_holding_bars': metrics['avg_holding_bars'],
            })
        else:
            rec.update({k: np.nan for k in [
                'trade_count','win_rate','avg_return','total_return','profit_factor',
                'max_drawdown','sharpe','buy_trade_count','buy_win_rate',
                'sell_trade_count','sell_win_rate','avg_holding_bars'
            ]})
        results.append(rec)

    df_results = pd.DataFrame(results)
    out_file = RESULT_DIR / f'{tf_name}_raw_hawkes_grid.csv'
    df_results.to_csv(out_file, index=False)
    logger.info(f"[{tf_name}] Saved grid to {out_file}")

    valid = df_results.dropna(subset=['score'])
    if valid.empty:
        logger.warning(f"[{tf_name}] No valid configurations")
        return None

    best = valid.loc[valid['score'].idxmax()]
    logger.info(f"[{tf_name}] BEST: H_threshold={best['h_threshold']}, holding={best['holding_bars']}, min_IS={best['min_intensity_score']}, score={best['score']:.4f}, WR={best['win_rate']:.4f}, trades={best['trade_count']}")
    return best.to_dict()


def main():
    logger.info("=" * 60)
    logger.info("RAW HAWKES INTENSITY THRESHOLD ANALYSIS")
    logger.info("=" * 60)

    summary = pd.read_csv(SUMMARY_CSV)
    configs = {}
    for _, row in summary.iterrows():
        tf = row['timeframe']
        configs[tf] = {
            'K': row['K'],
            'VOL_MULTIPLIER': row['VOL_MULTIPLIER'],
            'ROLLING_WINDOW': row['ROLLING_WINDOW'],
            'DECAY': row['DECAY'],
            'NORM_WINDOW': row['NORM_WINDOW'],
            'VOL_MEAN_WINDOW': row['VOL_MEAN_WINDOW'],
        }

    logger.info(f"CPU cores: {os.cpu_count()}, workers: {MAX_WORKERS}")
    t0 = time.time()

    best_results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(analyze_timeframe, tf, configs[tf]): tf for tf in TIMEFRAMES if tf in configs}
        for future in as_completed(futures):
            tf = futures[future]
            try:
                result = future.result()
                if result:
                    best_results.append(result)
            except Exception as e:
                logger.error(f"[{tf}] Error: {e}")
                traceback_str = traceback.format_exc()
                logger.error(traceback_str)

    best_df = pd.DataFrame(best_results)
    if not best_df.empty:
        best_df = best_df.sort_values('score', ascending=False)
        best_df.to_csv(RESULT_DIR / 'BEST_RAW_HAWKES_CONFIGS.csv', index=False)
        logger.info("\n" + "=" * 60)
        logger.info("BEST RAW HAWKES CONFIG PER TIMEFRAME")
        logger.info("=" * 60)
        logger.info("\n" + best_df.to_string(index=False))

    elapsed = time.time() - t0
    logger.info(f"\nAnalysis complete in {elapsed:.1f}s ({elapsed/60:.1f} minutes)")


if __name__ == '__main__':
    main()
