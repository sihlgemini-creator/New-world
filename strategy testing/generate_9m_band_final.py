#!/usr/bin/env python3
"""Generate final signals/trades for 9m Hawkes band strategy."""

import os
import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

BASE_DIR = r'E:\strategy testing'
DATA_ROOT = Path(BASE_DIR) / 'XAU_Yearly_Data' / 'XAUUSD_HISTDATA'
OUTPUT_ROOT = Path(BASE_DIR) / 'XAUUSD_Hawkes_Two_Phase_Optimization'
RESULT_DIR = OUTPUT_ROOT / '9M_BAND_FINAL'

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

H_LOW = 1.0
H_HIGH = 4.0
HOLDING_BARS = 20
WARMUP = 160  # 24h / 9m ≈ 160 candles

os.makedirs(RESULT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(RESULT_DIR / '9m_band_final.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('9mBandFinal')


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
    open_p = df['open'].to_numpy(dtype=np.float64)
    high_p = df['high'].to_numpy(dtype=np.float64)
    low_p = df['low'].to_numpy(dtype=np.float64)
    close_p = df['close'].to_numpy(dtype=np.float64)

    K = params['K']
    vol_mult = params['VOL_MULTIPLIER']
    rolling_window = int(params['ROLLING_WINDOW'])
    vol_mean_window = int(params['VOL_MEAN_WINDOW'])
    decay = params['DECAY']
    norm_window = int(params['NORM_WINDOW'])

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

    # Normalized intensity (for reference)
    s_hawkes = pd.Series(hawkes_intensity)
    rmin = s_hawkes.rolling(window=norm_window, min_periods=1).min().to_numpy()
    rmax = s_hawkes.rolling(window=norm_window, min_periods=1).max().to_numpy()
    denom = rmax - rmin
    with np.errstate(invalid='ignore', divide='ignore'):
        normalized_intensity = np.where(denom > 0, (hawkes_intensity - rmin) / denom, 0.0)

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
    directional_score = bullish_event_score - bearish_event_score

    return {
        'open': open_p, 'high': high_p, 'low': low_p, 'close': close_p,
        'log_return': log_return,
        'rolling_vol': rolling_vol,
        'vol_mean': vol_mean,
        'large_return': large_return,
        'positive_large_return': positive_large_return,
        'negative_large_return': negative_large_return,
        'volatility_spike': volatility_spike,
        'breakout': breakout,
        'breakdown': breakdown,
        'positive_momentum_burst': pos_burst.astype(np.int8),
        'negative_momentum_burst': neg_burst.astype(np.int8),
        'momentum_burst': momentum_burst,
        'bullish_event_score': bullish_event_score,
        'bearish_event_score': bearish_event_score,
        'directional_score': directional_score,
        'intensity_score': intensity_score,
        'hawkes_intensity': hawkes_intensity,
        'normalized_intensity': normalized_intensity,
        'signal_strength_0_3': normalized_intensity * 3.0,
    }


def generate_signals(model):
    h = model['hawkes_intensity']
    bullish = model['bullish_event_score']
    bearish = model['bearish_event_score']
    in_band = (h > H_LOW) & (h < H_HIGH)
    buy = in_band & (bullish > bearish)
    sell = in_band & (bearish > bullish)
    signals = np.zeros(len(h), dtype=np.int8)
    signals[buy] = 1
    signals[sell] = -1
    signals[:WARMUP] = 0
    return signals


def evaluate_trades(df, model, signals, holding_bars):
    open_p = df['open'].to_numpy()
    close_p = df['close'].to_numpy()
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
    return_points = np.where(
        direction == 1,
        exit_price - entry_price,
        entry_price - exit_price
    )
    holding_actual = np.where(data_end, n - 1 - entry_idx, holding_bars)
    timestamps = df.index.to_numpy()
    return pd.DataFrame({
        'trade_id': range(1, len(sig_idx) + 1),
        'timeframe': '9m',
        'signal_datetime': pd.to_datetime(timestamps[sig_idx]),
        'signal_candle_index': sig_idx,
        'direction': np.where(direction == 1, 'BUY', 'SELL'),
        'signal_strength': model['signal_strength_0_3'][sig_idx],
        'normalized_intensity': model['normalized_intensity'][sig_idx],
        'hawkes_intensity': model['hawkes_intensity'][sig_idx],
        'bullish_event_score': model['bullish_event_score'][sig_idx],
        'bearish_event_score': model['bearish_event_score'][sig_idx],
        'directional_score': model['directional_score'][sig_idx],
        'entry_datetime': pd.to_datetime(timestamps[entry_idx]),
        'entry_price': entry_price,
        'exit_datetime': pd.to_datetime(timestamps[exit_idx_clipped]),
        'exit_price': exit_price,
        'holding_bars': holding_actual.astype(int),
        'holding_minutes': holding_actual.astype(int) * 9,
        'return_percent': return_pct,
        'return_points': return_points,
        'trade_result': np.where(return_pct > 0, 'WIN', np.where(return_pct < 0, 'LOSS', 'BREAKEVEN')),
        'exit_reason': np.where(data_end, 'DATA_END', 'HOLD_COMPLETE'),
        'K': PARAMS['K'],
        'VOL_MULTIPLIER': PARAMS['VOL_MULTIPLIER'],
        'ROLLING_WINDOW': PARAMS['ROLLING_WINDOW'],
        'DECAY': PARAMS['DECAY'],
        'NORM_WINDOW': PARAMS['NORM_WINDOW'],
        'VOL_MEAN_WINDOW': PARAMS['VOL_MEAN_WINDOW'],
    })


def compute_metrics(trades, tf_minutes, total_bars):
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

    def side_metrics(side_returns):
        if len(side_returns) == 0:
            return {}
        sw = side_returns > 0
        sl = side_returns < 0
        sp = float(np.sum(side_returns[sw]))
        sll = float(np.sum(side_returns[sl]))
        pf = sp / abs(sll) if sll != 0 else 0.0
        seq = np.cumsum(side_returns)
        pk = np.maximum.accumulate(seq)
        return {
            'trade_count': len(side_returns),
            'win_rate': float(np.mean(sw)),
            'avg_return': float(np.mean(side_returns)),
            'median_return': float(np.median(side_returns)),
            'profit_factor': pf,
            'max_drawdown': float((seq - pk).min()),
        }

    return {
        'trade_count': trade_count,
        'win_count': int(wins.sum()),
        'loss_count': int(losses.sum()),
        'win_rate': win_rate,
        'avg_return': avg_return,
        'median_return': float(np.median(returns)),
        'total_return': total_return,
        'profit_factor': profit_factor,
        'expectancy': avg_return,
        'max_drawdown': max_drawdown,
        'sharpe': sharpe,
        'sortino': sortino,
        'buy_metrics': side_metrics(returns[directions == 'BUY']),
        'sell_metrics': side_metrics(returns[directions == 'SELL']),
        'avg_holding_bars': float(trades['holding_bars'].mean()),
    }


def main():
    logger.info("Loading 9m data...")
    df = load_data()
    logger.info(f"Loaded {len(df):,} bars from {df.index.min()} to {df.index.max()}")

    logger.info("Computing Hawkes model...")
    model = compute_model(df, PARAMS)

    logger.info("Generating band signals...")
    signals = generate_signals(model)
    logger.info(f"Signals: BUY={int((signals==1).sum())}, SELL={int((signals==-1).sum())}")

    logger.info("Evaluating trades...")
    trades = evaluate_trades(df, model, signals, HOLDING_BARS)
    trades.to_csv(RESULT_DIR / 'FINAL_TRADES.csv', index=False)
    logger.info(f"Saved {len(trades)} trades to {RESULT_DIR / 'FINAL_TRADES.csv'}")

    metrics = compute_metrics(trades, 9, len(df))

    # Summary report
    report = []
    report.append("=" * 60)
    report.append("9M HAWKES BAND STRATEGY - FINAL REPORT")
    report.append("=" * 60)
    report.append(f"Hawkes parameters: {PARAMS}")
    report.append(f"Signal band: {H_LOW} < H_t < {H_HIGH}")
    report.append(f"Holding period: {HOLDING_BARS} bars")
    report.append(f"Data period: {df.index.min()} to {df.index.max()}")
    report.append(f"Total bars: {len(df):,}")
    report.append("")
    report.append(f"Total signals: {metrics['trade_count']}")
    report.append(f"Total trades: {metrics['trade_count']}")
    report.append(f"BUY trades: {metrics['buy_metrics'].get('trade_count', 0)}")
    report.append(f"SELL trades: {metrics['sell_metrics'].get('trade_count', 0)}")
    report.append(f"Win rate: {metrics['win_rate']*100:.2f}%")
    report.append(f"BUY win rate: {metrics['buy_metrics'].get('win_rate', 0)*100:.2f}%")
    report.append(f"SELL win rate: {metrics['sell_metrics'].get('win_rate', 0)*100:.2f}%")
    report.append(f"Average return: {metrics['avg_return']:.4f}%")
    report.append(f"Median return: {metrics['median_return']:.4f}%")
    report.append(f"Total return: {metrics['total_return']:.2f}%")
    report.append(f"Profit factor: {metrics['profit_factor']:.3f}")
    report.append(f"Expectancy: {metrics['expectancy']:.4f}%")
    report.append(f"Max drawdown: {metrics['max_drawdown']:.2f}%")
    report.append(f"Sharpe: {metrics['sharpe']:.3f}")
    report.append(f"Sortino: {metrics['sortino']:.3f}")
    report.append(f"Avg holding bars: {metrics['avg_holding_bars']:.1f}")
    report.append(f"Avg holding minutes: {metrics['avg_holding_bars'] * 9:.1f}")
    report.append("=" * 60)

    report_text = "\n".join(report)
    print("\n" + report_text)
    with open(RESULT_DIR / 'FINAL_REPORT.txt', 'w') as f:
        f.write(report_text)


if __name__ == '__main__':
    main()
