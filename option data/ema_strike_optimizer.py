"""
Strike Moneyness Optimizer — ITM-3 .. OTM+6 (EMA 9/26 crossover, short side)
=============================================================================
Extends ema_tf_tpsl_optimizer with a moneyness dimension:

    offset -3..+6 (strike steps of STRIKE_INTERVAL=50 points)
      CE strike = ATM + offset * 50   (offset>0 = OTM for CE)
      PE strike = ATM - offset * 50   (offset>0 = OTM for PE)
    offset = 0 is the ATM baseline already optimized.

Grid (FROZEN BEFORE SEEING RESULTS — experiment v2.0):
  offsets:   -3, -2, -1, 0, +1, +2, +3, +4, +5, +6
  timeframes: 11, 13, 14, 15, 17, 18, 19  (robust region +/- neighbors)
  TP:        35, 40, 45, 50
  SL:        15, 20, 25, 30
  => 10 * 7 * 16 = 1,120 combinations (CE / PE / COMBINED reported separately)

All execution rules are inherited unchanged from ema_tf_tpsl_optimizer
(chronological 1m TP/SL monitoring, gap rule, ambiguity policy, square-off
priority, strict complete candles, next-candle-open fills, slippage/costs).

Data: each daily source file is parsed ONCE, extracting 1-minute rows for all
20 candidate tickers (10 offsets x CE/PE); per-offset frames are cached.
"""

import os
import sys
import json
import time as _time
import hashlib
import datetime
from datetime import time, timedelta

import numpy as np
import pandas as pd

_BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _BASE)

import atm_ema_crossover_backtest as eng
from atm_ema_crossover_backtest import CONFIG as BASE_CONFIG
import ema_tf_tpsl_optimizer as opt


def _strike_cfg(**over):
    cfg = dict(opt.OPT_CONFIG)
    cfg.update({
        'EXPERIMENT_VERSION': 'v2.0-strike',
        'MONEYNESS_OFFSETS': list(range(-3, 7)),
        'TIMEFRAMES': [11, 13, 14, 15, 17, 18, 19],
        'TP_PCT_VALUES': [35, 40, 45, 50],
        'SL_PCT_VALUES': [15, 20, 25, 30],
        'STRIKE_CACHE_DIR': os.path.join(_BASE, 'opt_cache_strikes'),
        'STRIKE_OUTPUT_DIR': os.path.join(_BASE,
                                          'ema_strike_optimization_output'),
    })
    cfg.update(over)
    return cfg


N_STRIKE_COMBINATIONS = 10 * 7 * 16  # offsets * timeframes * tp/sl = 1120


def _strike_cfg_hash(cfg):
    h = hashlib.sha256()
    for k in ('MONEYNESS_OFFSETS', 'TIMEFRAMES', 'TP_PCT_VALUES',
              'SL_PCT_VALUES', 'STRIKE_INTERVAL', 'ATM_ANCHOR_TIME',
              'START_DATE', 'END_DATE', 'SLIPPAGE_POINTS', 'LOT_SIZE'):
        h.update(repr(cfg[k]).encode())
    h.update(opt._opt_config_hash().encode())
    return h.hexdigest()[:16]


# ================= DAILY MULTI-STRIKE 1M LOADER (ONE PASS) =================
def _load_manifest(cache_dir):
    p = os.path.join(cache_dir, 'manifest.json')
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_manifest(cache_dir, manifest):
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)


def _expiry_candidates(date_obj, csv_path):
    exp_dates, tickers = eng._scan_expiries_and_tickers(csv_path)
    eligible = sorted((d, s) for (d, s) in exp_dates if d >= date_obj)
    return eligible, tickers


def get_daily_strike_1m(date_obj, spot_price, csv_path, cache_dir, cfg):
    """One pass over the raw file: for every offset, pick the nearest expiry
    whose CE(=ATM+off*50) AND PE(=ATM-off*50) tickers both exist, then extract
    validated 1-minute rows for ALL offsets at once. Returns
    {offset: DataFrame} (missing offsets absent). Cached per
    (date, spot, mtime, config)."""
    os.makedirs(cache_dir, exist_ok=True)
    manifest = _load_manifest(cache_dir)
    key = date_obj.strftime('%Y%m%d')
    cache_file = os.path.join(cache_dir, f"strikes_1m_{key}.parquet")
    src_mtime = os.path.getmtime(csv_path)
    meta = manifest.get(key)
    if (meta and os.path.exists(cache_file)
            and meta.get('src_mtime') == src_mtime
            and abs(meta.get('spot_price', -1) - spot_price) < 0.01
            and meta.get('cfg_hash') == _strike_cfg_hash(cfg)):
        try:
            df = pd.read_parquet(cache_file)
            return {int(o): g for o, g in df.groupby('Offset')}
        except Exception:
            pass

    if not np.isfinite(spot_price) or spot_price <= 0:
        return {}
    atm = int(round(spot_price / cfg['STRIKE_INTERVAL']) * cfg['STRIKE_INTERVAL'])
    eligible, nifty_tickers = _expiry_candidates(date_obj, csv_path)

    # offset -> (ce_ticker, pe_ticker, expiry) using nearest valid expiry
    plan = {}
    tickerset = set()
    for off in cfg['MONEYNESS_OFFSETS']:
        ce_s = atm + off * cfg['STRIKE_INTERVAL']
        pe_s = atm - off * cfg['STRIKE_INTERVAL']
        for _, exp in eligible:
            ce_t = f"NIFTY{exp}{ce_s}CE.NFO"
            pe_t = f"NIFTY{exp}{pe_s}PE.NFO"
            if ce_t in nifty_tickers and pe_t in nifty_tickers:
                plan[off] = (ce_t, pe_t, exp)
                tickerset.update((ce_t, pe_t))
                break
    if not plan:
        return {}

    raw = eng._extract_1m_for_tickers(csv_path, tickerset)
    if not raw:
        return {}
    df = pd.DataFrame(raw, columns=['Ticker', 'Date', 'Time', 'Open', 'High',
                                    'Low', 'Close', 'Volume'])
    df['dt'] = pd.to_datetime(df['Date'] + ' ' + df['Time'],
                              format='%d/%m/%Y %H:%M:%S', errors='coerce')
    df = df.dropna(subset=['dt'])
    df['min_dt'] = df['dt'].dt.floor('min')
    df = df.drop_duplicates(subset=['Ticker', 'min_dt'], keep='last')
    df = df[(df[['Open', 'High', 'Low', 'Close']] > 0).all(axis=1)]
    df = df[df['High'] >= df[['Open', 'Close']].max(axis=1)]
    df = df[df['Low'] <= df[['Open', 'Close']].min(axis=1)]
    df['min_dt'] = pd.to_datetime(df['min_dt'])
    df = df.set_index('min_dt').between_time(cfg['SESSION_START'],
                                             time(15, 29)).reset_index()
    if df.empty:
        return {}

    frames = {}
    for off, (ce_t, pe_t, exp) in plan.items():
        sub = df[df['Ticker'].isin((ce_t, pe_t))].copy()
        if sub.empty or sub['Ticker'].nunique() < 2:
            continue
        sub['Option_Type'] = np.where(sub['Ticker'] == ce_t, 'CE', 'PE')
        ce_s = atm + off * cfg['STRIKE_INTERVAL']
        sub['Strike'] = np.where(sub['Option_Type'] == 'CE', ce_s,
                                 atm - off * cfg['STRIKE_INTERVAL'])
        sub['Expiry'] = exp
        sub['Offset'] = off
        frames[off] = sub[['Ticker', 'Option_Type', 'min_dt', 'Open', 'High',
                           'Low', 'Close', 'Strike', 'Expiry', 'Offset']]
    if not frames:
        return {}
    combined = pd.concat(frames.values(), ignore_index=True)
    try:
        combined.to_parquet(cache_file, index=False)
        manifest[key] = {'src_mtime': src_mtime, 'spot_price': spot_price,
                         'cfg_hash': _strike_cfg_hash(cfg),
                         'offsets': sorted(frames)}
        _save_manifest(cache_dir, manifest)
    except Exception:
        pass
    return frames


def load_all_strike_days(cfg, auditor_ref=None, progress_every=50):
    aud = auditor_ref if auditor_ref is not None else eng.DataQualityAuditor()
    spot_map = eng.load_spot_open_map(BASE_CONFIG['SPOT_FILE'], cfg['START_DATE'],
                                      cfg['END_DATE'], aud, BASE_CONFIG)
    files_map = eng.map_options_csv_files(BASE_CONFIG['OPTIONS_DATA_ROOT'],
                                          cfg['START_DATE'], cfg['END_DATE'], aud)
    dates = sorted(set(spot_map) & set(files_map))
    print(f"[INFO] Loading multi-strike 1-minute data for {len(dates)} "
          f"sessions (one pass per file)...", flush=True)
    days = {}
    t0 = _time.time()
    for i, d in enumerate(dates):
        days[d] = get_daily_strike_1m(d, spot_map[d], files_map[d],
                                      cfg['STRIKE_CACHE_DIR'], cfg)
        if (i + 1) % progress_every == 0:
            print(f"  days loaded: {i + 1}/{len(dates)} "
                  f"({_time.time() - t0:.0f}s)", flush=True)
    valid = sum(1 for v in days.values() if v)
    print(f"[OK] strike data ready: {valid}/{len(dates)} sessions "
          f"({_time.time() - t0:.0f}s)", flush=True)
    return days, aud, dates


# ================= RUN =================
def run_strike_optimization(cfg=None):
    cfg = cfg or _strike_cfg()
    out_dir = cfg['STRIKE_OUTPUT_DIR']
    os.makedirs(out_dir, exist_ok=True)
    t_start = _time.time()

    days, aud, session_dates = load_all_strike_days(cfg)
    valid_dates = [d for d in session_dates if days.get(d)]
    day_index = {d: i for i, d in enumerate(valid_dates)}
    n = len(valid_dates)
    d_end = int(n * cfg['DISCOVERY_FRAC'])
    v_end = int(n * (cfg['DISCOVERY_FRAC'] + cfg['VALIDATION_FRAC']))
    segments = (d_end, v_end)
    print(f"[INFO] {n} sessions | discovery < {valid_dates[d_end]} | "
          f"validation < {valid_dates[v_end]} | holdout >= "
          f"{valid_dates[v_end]}", flush=True)

    all_rows = []
    failed = []
    results_path = os.path.join(out_dir, 'strike_all_results.csv')
    done = set()
    if os.path.exists(results_path):
        prev = pd.read_csv(results_path)
        done = set(zip(prev['Offset'], prev['Timeframe']))
        all_rows = prev.to_dict('records')
        print(f"[INFO] resume: {len(done)} offset/tf pairs done", flush=True)

    offsets = cfg['MONEYNESS_OFFSETS']
    for off in offsets:
        days_off = {d: fr[off] for d, fr in days.items()
                    if fr and off in fr}
        if len(days_off) < 50:
            failed.append(f'offset={off}: only {len(days_off)} sessions')
            continue
        for tf in cfg['TIMEFRAMES']:
            if (off, tf) in done:
                continue
            try:
                entries = opt.prep_timeframe(days_off, tf, cfg)
                if not entries:
                    failed.append(f'offset={off} tf={tf}: no entries')
                    continue
                loc, px, rs, amb = opt.precompute_exits(entries, cfg)
                n_combos = loc.shape[1]
                sims = {}
                for leg in ('CE', 'PE'):
                    sims[leg] = opt.simulate_leg(entries, leg, loc, px, rs,
                                                 amb, day_index, n_combos)
                for ci in range(n_combos):
                    a, b = divmod(ci, len(cfg['TP_PCT_VALUES']))
                    sl_p, tp_p = cfg['SL_PCT_VALUES'][a], cfg['TP_PCT_VALUES'][b]
                    for leg in ('CE', 'PE', 'COMBINED'):
                        tr = (opt.merge_legs(sims['CE'][ci], sims['PE'][ci])
                              if leg == 'COMBINED' else sims[leg][ci])
                        m = opt.compute_combo_metrics(tr, valid_dates, cfg,
                                                      segments)
                        row = {'Offset': off,
                               'Moneyness': ('ATM' if off == 0 else
                                             ('ITM' + str(-off) if off < 0
                                              else 'OTM' + str(off))),
                               'Timeframe': tf, 'TP_PCT': tp_p, 'SL_PCT': sl_p,
                               'Option_Type': leg,
                               'First_Date': str(valid_dates[0]),
                               'Last_Date': str(valid_dates[-1]),
                               'Experiment': cfg['EXPERIMENT_VERSION']}
                        row.update(m)
                        all_rows.append(row)
                pd.DataFrame(all_rows).to_csv(results_path, index=False)
                print(f"  off={off:+d} tf={tf}: {len(entries)} entries "
                      f"({_time.time() - t_start:.0f}s)", flush=True)
            except Exception as ex:
                import traceback
                failed.append(f'offset={off} tf={tf}: {ex}')
                traceback.print_exc()

    df = pd.DataFrame(all_rows)
    df.to_csv(results_path, index=False)
    xlsx = os.path.join(out_dir, 'strike_rankings.xlsx')
    with pd.ExcelWriter(xlsx, engine='openpyxl') as xw:
        df.to_excel(xw, sheet_name='All Results', index=False)
        comb = df[df['Option_Type'] == 'COMBINED']
        # best per offset
        best_off = (comb.sort_values('Net PnL', ascending=False)
                    .groupby('Offset').first().reset_index())
        best_off.to_excel(xw, sheet_name='Best Per Offset', index=False)
        # per offset x timeframe net pnl pivot
        piv = comb.groupby(['Offset', 'Timeframe'])['Net PnL'].max().unstack()
        piv.to_excel(xw, sheet_name='Offset x TFmax NetPnL')
        # CE vs PE best
        for leg in ('CE', 'PE'):
            sub = df[df['Option_Type'] == leg]
            (sub.sort_values('Net PnL', ascending=False)
                .head(25).to_excel(xw, sheet_name=f'Top {leg}', index=False))
        # robust: positive in all three segments
        rob = comb[(comb['Discovery Net'] > 0) & (comb['Validation Net'] > 0)
                   & (comb['Holdout Net'] > 0)]
        rob.sort_values('Net PnL', ascending=False).head(50).to_excel(
            xw, sheet_name='Robust Top50', index=False)
        pd.DataFrame({'Failure': failed or ['(none)']}).to_excel(
            xw, sheet_name='Failed', index=False)

    with open(os.path.join(out_dir, 'strike_best.json'), 'w') as f:
        json.dump({
            'experiment': cfg['EXPERIMENT_VERSION'],
            'grid': {'offsets': offsets, 'timeframes': cfg['TIMEFRAMES'],
                     'tp': cfg['TP_PCT_VALUES'], 'sl': cfg['SL_PCT_VALUES']},
            'combinations': N_STRIKE_COMBINATIONS,
            'failed': failed,
            'note': ('Grid frozen before viewing results. ATM offset=0 row '
                     'cross-checks against the v1.0 robust region.'),
        }, f, indent=2)

    print(f"\n[DONE] strike optimization in {_time.time() - t_start:.0f}s")
    print(f"  results: {results_path}")
    print(f"  xlsx   : {xlsx}")
    return df


if __name__ == '__main__':
    run_strike_optimization()
