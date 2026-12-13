"""Option-level strike optimization across the TOP signal configs.
Reuses: RSI engine (optimizer_engine), numba sweep + option helpers (strike_optimizer).
Trades: entry = signal (next 5M open label), exit = next opposite signal (positional,
monthly-expiry 09:30 rollover). SL/TP 10..100 step 5, strikes ITM6..OTM6.
Persistent parquet cache of parsed daily option files reused across configs.
Resumable: skips configs already in the summary CSV.
"""
import sys, os, time, gc
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, 'optimizer_engine'))
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from strike_optimizer import (build_options_index, get_options_filepath,
                              get_available_expiries_for_date,
                              get_actual_historical_monthly_expiry,
                              run_grid_sweep_jit, get_detailed_rows,
                              OTM_OFFSETS, TICKER_REGEX, DATE_REGEX,
                              EXPIRY_ROLLOVER_TIME)
import datetime
from datetime import timedelta

from optimizer_engine.data_loader import load_all
from optimizer_engine.indicator_engine import IndicatorCache
from optimizer_engine.evaluator import Evaluator

OPT_CACHE = os.path.join(BASE, 'opt_cache')
os.makedirs(OPT_CACHE, exist_ok=True)
SUMMARY_CSV = os.path.join(BASE, 'optimizer_output', 'option_top_configs_summary.csv')
GRIDS_XLSX = os.path.join(BASE, 'optimizer_output', 'option_top_configs.xlsx')

SL_VALUES = list(range(10, 101, 5))
TP_VALUES = list(range(10, 101, 5))

# ---------------------------------------------------------------- cache I/O
def load_day_cached(date_obj):
    key = date_obj.strftime('%d%m%Y')
    pq = os.path.join(OPT_CACHE, key + '.parquet')
    if os.path.exists(pq):
        try:
            return pd.read_parquet(pq)
        except Exception:
            return None
    csv = get_options_filepath(date_obj)
    if not csv or not os.path.exists(csv):
        return None
    try:
        df = pd.read_csv(csv, engine='c', on_bad_lines='skip')
        if len(df.columns) < 7:
            return None
        df = df.iloc[:, :7]
        df.columns = ['Ticker', 'Date', 'Time', 'Open', 'High', 'Low', 'Close']
        df['Ticker'] = df['Ticker'].astype(str).str.strip()
        for c in ['Open', 'High', 'Low', 'Close']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df['ts'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str),
                                  dayfirst=True, errors='coerce')
        df = df.dropna(subset=['ts'])
        df = df[df['Ticker'].str.startswith('NIFTY')]
        df[['Open', 'High', 'Low', 'Close']] = df[['Open', 'High', 'Low', 'Close']].astype('float32')
        try:
            df.to_parquet(pq, index=False)
        except Exception:
            pass
        return df
    except Exception:
        return None

# ---------------------------------------------------------------- config selection
def select_configs():
    files = [
        (os.path.join(BASE, 'optimizer_engine', 'results', 'optimization_results.xlsx'), 8),
        (os.path.join(BASE, 'optimizer_engine', 'results', 'search_entry_3_5_8.csv'), 4),
        (os.path.join(BASE, 'optimizer_engine', 'results', 'search_htf_le30.csv'), 3),
    ]
    sig_cols = ['htf_tf', 'entry_tf', 'htf_rsi_length', 'htf_rsi_ma_length',
                'htf_rsi_ma_method', 'entry_rsi_length', 'entry_rsi_ma_length',
                'entry_rsi_ma_method']
    picked, seen = [], set()
    for path, n in files:
        if not os.path.exists(path):
            continue
        df = pd.read_excel(path) if path.endswith('.xlsx') else pd.read_csv(path)
        df = df[df['n_trades'] >= 100].sort_values('profit_factor', ascending=False)
        cnt = 0
        for _, r in df.iterrows():
            c = {k: (int(r[k]) if k in ('htf_tf', 'entry_tf', 'htf_rsi_length',
                     'htf_rsi_ma_length', 'entry_rsi_length', 'entry_rsi_ma_length')
                     else str(r[k])) for k in sig_cols}
            k = tuple(c.values())
            if k in seen:
                continue
            seen.add(k)
            c['spot_pf'] = float(r['profit_factor'])
            c['spot_trades'] = int(r['n_trades'])
            c['spot_winrate'] = float(r.get('win_rate_pct', np.nan))
            picked.append(c)
            cnt += 1
            if cnt >= n:
                break
    return picked

# ---------------------------------------------------------------- signal -> trades
def signals_to_trades(sig, frames_entry):
    """entry price = Open of candle with open-label == signal_ts (next candle open)."""
    e = frames_entry[['Datetime', 'Open']].rename(columns={'Datetime': 'entry_label', 'Open': 'entry_open'})
    m = sig.merge(e, left_on='signal_ts', right_on='entry_label', how='left')
    trades, cur = [], None
    for _, r in m.iterrows():
        ts, side, sp = r['signal_ts'], r['side'], r['entry_open']
        if pd.isna(sp):
            sp = r['price']
        if cur is None:
            cur = {'entry_ts': ts, 'sig': side, 'spot': float(sp)}
        elif side != cur['sig']:
            cur['exit_ts'] = ts
            trades.append(cur)
            cur = {'entry_ts': ts, 'sig': side, 'spot': float(sp)}
    if cur is not None:
        cur['exit_ts'] = None
        trades.append(cur)
    return trades

# ---------------------------------------------------------------- option extraction (batched)
def extract_option_candles(trades, offsets=OTM_OFFSETS):
    """Returns {offset: [ {legs:[...], meta...} ]} using per-date batch loading."""
    # collect all (date, ticker) needs
    leg_specs = []  # (trade_idx, offset, ticker, start_ts, end_ts_or_None, start_date)
    plan = {}  # trade_idx -> list of leg placeholders
    exp_cache = {}
    for ti, tr in enumerate(trades):
        plan[ti] = []
        atm = int(np.floor((tr['spot'] + 25.0) / 50.0)) * 50
        ttype = 'CE' if tr['sig'] == 'BUY' else 'PE'
        for off in offsets:
            strike = atm + off * 50 if ttype == 'CE' else atm - off * 50
            start = tr['entry_ts']
            guard = 0
            while guard < 40:
                guard += 1
                d = start.date()
                csv = get_options_filepath(d)
                if not csv:
                    break
                if d not in exp_cache:
                    exp_cache[d] = get_available_expiries_for_date(csv)
                exp, expstr = get_actual_historical_monthly_expiry(start, exp_cache[d])
                if not expstr:
                    break
                ticker = f"NIFTY{expstr}{strike}{ttype}.NFO"
                rollo = datetime.datetime.combine(exp, EXPIRY_ROLLOVER_TIME)
                if tr['exit_ts'] is not None and tr['exit_ts'] <= rollo:
                    end, is_roll = tr['exit_ts'], False
                else:
                    end, is_roll = rollo, True
                leg_specs.append((ti, off, ticker, start, end, d))
                if not is_roll:
                    break
                start = rollo
    # batch load dates
    dates_needed = sorted({ls[5] for ls in leg_specs})
    day_data = {}
    for i, d in enumerate(dates_needed):
        df = load_day_cached(d)
        if df is not None and not df.empty:
            day_data[d] = df
        if (i + 1) % 100 == 0:
            print(f'    [CACHE] loaded {i+1}/{len(dates_needed)} dates', flush=True)
    # group ticker needs per date
    from collections import defaultdict
    need = defaultdict(set)
    for ti, off, ticker, start, end, d in leg_specs:
        dd = d
        while dd <= (end.date() if end else d):
            need[dd].add(ticker)
            dd += timedelta(days=1)
    # per-date ticker candle dicts
    ticker_candles = {}  # (date, ticker) -> sorted numpy ts array + ohlc
    for d, tickers in need.items():
        df = day_data.get(d)
        if df is None:
            continue
        sub = df[df['Ticker'].isin(tickers)]
        if sub.empty:
            continue
        g = sub.sort_values('ts').groupby('Ticker')
        for t, grp in g:
            arr = grp[['ts', 'Open', 'High', 'Low', 'Close']].values
            ts_ns = arr[:, 0].astype('datetime64[ns]').astype('int64') / 1e9
            ticker_candles[(d, t)] = np.column_stack([ts_ns, arr[:, 1:5].astype('float64')])
    # build legs
    result = {off: [] for off in offsets}
    legs_by_trade = defaultdict(list)
    for ti, off, ticker, start, end, d in leg_specs:
        candles = []
        entry_price, entry_time = None, None
        dd = d
        last_d = end.date() if end else d
        while dd <= last_d:
            arr = ticker_candles.get((dd, ticker))
            if arr is not None:
                if dd == d:
                    mask = arr[:, 0] >= start.timestamp()
                    seg = arr[mask]
                else:
                    seg = arr
                if len(seg):
                    if entry_price is None:
                        entry_price = float(seg[0, 1])
                        entry_time = pd.to_datetime(seg[0, 0], unit='s')
                    candles.extend(seg.tolist())
            dd += timedelta(days=1)
        if candles and entry_price is not None:
            legs_by_trade[(ti, off)].append({
                'ticker': ticker, 'candles': candles, 'entry_price': entry_price,
                'actual_entry_time': entry_time,
                'target_exit_ts': end, 'is_rollover': end is not None and tr_exit_is_roll(end, trades[ti])})
    for (ti, off), legs in legs_by_trade.items():
        tr = trades[ti]
        atm = int(np.floor((tr['spot'] + 25.0) / 50.0)) * 50
        ttype = 'CE' if tr['sig'] == 'BUY' else 'PE'
        result[off].append({
            'trade_number': ti + 1, 'legs': legs,
            'target_strike': atm + off * 50 if ttype == 'CE' else atm - off * 50,
            'nifty_spot': tr['spot'],
            'direction': 'LONG' if ttype == 'CE' else 'SHORT',
            'target_type': ttype,
            'trade_date_time': tr['entry_ts'],
            'signal_exit_ts': tr['exit_ts'],
        })
    return result

def tr_exit_is_roll(end, trade):
    return trade['exit_ts'] is None or end < trade['exit_ts']

# ---------------------------------------------------------------- sweep
def sweep(trade_data_list):
    if not trade_data_list:
        return None
    flat, start_idx, lens, eps, maxts, roll = [], [], [], [], [], []
    t_off, t_n = [], []
    ci = li = 0
    for td in trade_data_list:
        t_off.append(li); t_n.append(len(td['legs']))
        for leg in td['legs']:
            c = np.array(leg['candles'], dtype=np.float64)
            flat.append(c); start_idx.append(ci); lens.append(len(c)); ci += len(c)
            eps.append(float(leg['entry_price']))
            e = leg['target_exit_ts']
            maxts.append(e.timestamp() if e is not None else 0.0)
            roll.append(1 if leg['is_rollover'] else 0)
            li += 1
    fc = np.vstack(flat)
    pnls, wins, losses = run_grid_sweep_jit(
        fc, np.array(start_idx), np.array(lens), np.array(eps),
        np.array(maxts), np.array(roll, dtype=np.int32),
        np.array(t_off), np.array(t_n),
        np.array(SL_VALUES, dtype=np.float64), np.array(TP_VALUES, dtype=np.float64))
    sgrid, tgrid = np.meshgrid(SL_VALUES, TP_VALUES, indexing='ij')
    df = pd.DataFrame({'SL': sgrid.flatten().astype(int), 'TP': tgrid.flatten().astype(int),
                       'Total_Trades': len(trade_data_list), 'Wins': wins.flatten(),
                       'Losses': losses.flatten(),
                       'Win_Rate_%': wins.flatten() / len(trade_data_list) * 100,
                       'Total_Points_PnL': pnls.flatten(),
                       'Avg_Pts': pnls.flatten() / len(trade_data_list)})
    return df.sort_values('Total_Points_PnL', ascending=False)

# ---------------------------------------------------------------- main
def main():
    build_options_index(r'E:\option data')
    print('[OK] option index built')
    configs = select_configs()
    print(f'[OK] selected {len(configs)} configs')

    cfg = yaml.safe_load(open(os.path.join(BASE, 'optimizer_engine', 'config.yaml')))
    tfs = sorted({c['htf_tf'] for c in configs} | {c['entry_tf'] for c in configs}
                 | {cfg['data']['finest_tf']})
    print('loading timeframes:', tfs)
    frames = load_all(cfg['data'], tfs)
    ind = IndicatorCache(frames, Path(os.path.join(BASE, 'optimizer_engine', 'cache')))
    ev = Evaluator(frames, ind, frames[cfg['data']['finest_tf']],
                   entry_rule=cfg['optimizer'].get('entry_rule', 'direction'),
                   allow_equal=cfg['baseline'].get('allow_equal_htf_close', False))

    done = set()
    summary_rows = []
    if os.path.exists(SUMMARY_CSV):
        prev = pd.read_csv(SUMMARY_CSV)
        done = set(prev['config_key'])
        summary_rows = prev.to_dict('records')
    grids = {}
    for ci, c in enumerate(configs):
        key = '|'.join(str(c[k]) for k in ['htf_tf', 'entry_tf', 'htf_rsi_length',
                      'htf_rsi_ma_length', 'htf_rsi_ma_method', 'entry_rsi_length',
                      'entry_rsi_ma_length', 'entry_rsi_ma_method'])
        if key in done:
            print(f'[{ci+1}] skip done: {key}')
            continue
        t0 = time.time()
        print(f'[{ci+1}/{len(configs)}] {key}', flush=True)
        sig = ev.signals_for(c)
        trades = signals_to_trades(sig, frames[c['entry_tf']])
        print(f'    signals={len(sig)} trades={len(trades)}', flush=True)
        otm = extract_option_candles(trades)
        best_rows = []
        for off in OTM_OFFSETS:
            name = 'ATM' if off == 0 else (f'ITM{abs(off)}' if off < 0 else f'OTM{off}')
            df = sweep(otm[off])
            if df is None:
                continue
            df.insert(0, 'Option_Type', name)
            grids[(key, name)] = df
            b = df.iloc[0]
            best_rows.append({'Option_Type': name, 'SL': int(b['SL']), 'TP': int(b['TP']),
                              'Total_Trades': int(b['Total_Trades']),
                              'Win_Rate_%': round(float(b['Win_Rate_%']), 2),
                              'Total_Points_PnL': round(float(b['Total_Points_PnL']), 2),
                              'Avg_Pts': round(float(b['Avg_Pts']), 3)})
            print(f'    {name}: SL={int(b.SL)} TP={int(b.TP)} PnL={b.Total_Points_PnL:.1f}', flush=True)
        br = pd.DataFrame(best_rows)
        if len(br):
            top = br.sort_values('Total_Points_PnL', ascending=False).iloc[0]
            summary_rows.append({
                'config_key': key, **{k: c[k] for k in c if k not in ('spot_pf',)},
                'spot_pf': c['spot_pf'], 'spot_trades': c['spot_trades'],
                'spot_winrate': c['spot_winrate'],
                'n_signals': len(sig), 'n_option_trades': int(top['Total_Trades']),
                'best_strike': top['Option_Type'], 'best_sl': top['SL'], 'best_tp': top['TP'],
                'option_pnl_pts': top['Total_Points_PnL'], 'avg_pts_per_trade': top['Avg_Pts'],
                'option_winrate': top['Win_Rate_%']})
            os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)
            pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
        gc.collect()
        print(f'    done in {time.time()-t0:.0f}s', flush=True)

    s = pd.DataFrame(summary_rows)
    if len(s):
        s = s.sort_values('option_pnl_pts', ascending=False)
    s.to_csv(SUMMARY_CSV, index=False)
    with pd.ExcelWriter(GRIDS_XLSX, engine='xlsxwriter') as w:
        s.to_excel(w, sheet_name='Master', index=False)
        for (k, name), df in grids.items():
            df.to_excel(w, sheet_name=f"{k.split('|')[0]}M_{name}"[:31], index=False)
    print('Saved:', SUMMARY_CSV)
    print('Saved:', GRIDS_XLSX)
    print(s.to_string(index=False))

if __name__ == '__main__':
    main()
