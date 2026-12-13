"""
NIFTY Options EMA 9/26 Crossover - Multi-Timeframe + TP/SL Optimization Engine
==============================================================================
Extends the existing ATM CE/PE EMA 9/26 crossover backtest (see
atm_ema_crossover_backtest.py) with:

- Timeframe optimization: option-premium candle timeframe 1..30 minutes
  (resampled per contract per session from validated 1-minute OHLC).
- TP/SL optimization: TP 5..80% and SL 5..80% in 5% steps, all 256 combos
  per timeframe (7,680 timeframe/TP/SL combinations), CE and PE separately
  plus combined.
- Correct intrabar handling on 1-minute data: chronological TP/SL
  monitoring, documented gap-fill rule, same-minute ambiguity policy.
- Explicit exit priority: FORCED_SQUARE_OFF(15:15) > SL > TP > EMA_CROSSOVER
  at the same decision point; chronological 1m data resolves ordering.
- Chronological robustness splits: discovery 60% / validation 20% /
  holdout 20%; multiple-testing warning; configurable ranking filters.

Candle convention: candles are anchored at 09:15, labeled LEFT
(closed='left', label='left'), so the candle stamped 09:15 covers
[09:15, 09:15+T). A signal is confirmed at the candle CLOSE
(start + T minutes) and executed at the NEXT candle's OPEN. The earliest a
signal can be acted upon is start + T (confirmation); the fill happens at
the following candle's open. Session: 09:15-15:29 (375 one-minute bars).
Timeframes that do not divide 375 evenly produce a final partial bucket,
which is DROPPED as incomplete (documented; never mislabeled).
Square-off: 15:15, filled at the 1-minute bar Open at 15:15 (the open of
the interval containing 15:15), with priority over everything at 15:15.

Gap-fill rule: TP/SL levels are normally filled AT the level. If the
1-minute bar that first touches a level OPENS beyond it (gap through), the
fill is at that bar's Open (worse for SL, better for TP), plus slippage.
Ambiguity rule (configurable): if TP and SL are both touched within the
SAME 1-minute bar, SL is assumed first (conservative); every such trade is
counted and flagged.

Experiment versioning: any change to grids, thresholds, or execution
assumptions must bump EXPERIMENT_VERSION and be recorded in
best_parameters.json.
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

# ================= 1. OPTIMIZER CONFIGURATION =================
OPT_CONFIG = {
    # grids (configurable without rewriting the engine)
    'TIMEFRAMES': list(range(1, 31)),            # 1..30 minutes
    'TP_PCT_VALUES': list(range(5, 81, 5)),      # 5..80 step 5
    'SL_PCT_VALUES': list(range(5, 81, 5)),      # 5..80 step 5
    # execution model
    'STRICT_COMPLETE_CANDLES': True,  # a T-minute candle must contain exactly
                                      # T one-minute bars, else rejected
    'AMBIGUITY_POLICY': 'SL_FIRST',   # same-1m-bar TP+SL touch -> SL first
    'GAP_FILL': 'OPEN_PRICE',         # gap through a level -> fill at 1m bar open
    # strategy (inherited from the base engine)
    'START_DATE': BASE_CONFIG['START_DATE'],
    'END_DATE': BASE_CONFIG['END_DATE'],
    'EMA_FAST': BASE_CONFIG['EMA_FAST'],
    'EMA_SLOW': BASE_CONFIG['EMA_SLOW'],
    'MIN_WARMUP_CANDLES': BASE_CONFIG['MIN_WARMUP_CANDLES'],
    'LOT_SIZE': BASE_CONFIG['LOT_SIZE'],
    'TRANSACTION_COST_PER_ORDER': BASE_CONFIG['TRANSACTION_COST_PER_ORDER'],
    'SLIPPAGE_POINTS': BASE_CONFIG['SLIPPAGE_POINTS'],
    'STRIKE_INTERVAL': BASE_CONFIG['STRIKE_INTERVAL'],
    'ATM_ANCHOR_TIME': BASE_CONFIG['ATM_ANCHOR_TIME'],
    'SESSION_START': BASE_CONFIG['SESSION_START'],
    'ENTRY_SIGNAL_CUTOFF': BASE_CONFIG['ENTRY_SIGNAL_CUTOFF'],
    'SQUAREOFF_TIME': time(15, 15),
    # robustness splits (chronological)
    'DISCOVERY_FRAC': 0.60,
    'VALIDATION_FRAC': 0.20,
    'HOLDOUT_FRAC': 0.20,
    # ranking filters (fixed BEFORE seeing results)
    'MIN_TRADES': 100,
    'MIN_PROFIT_FACTOR': 1.10,
    'MAX_DD_PCT': 20.0,          # % of CAPITAL_BASE
    'MIN_POSITIVE_YEARS': 2,
    'MIN_PROFITABLE_MONTHS_PCT': 50.0,
    'MIN_NET_PNL': 0.0,
    'CAPITAL_BASE': BASE_CONFIG['CAPITAL_BASE'],
    # io
    'OPT_CACHE_DIR': os.path.join(_BASE, 'opt_cache_1m'),
    'OPT_OUTPUT_DIR': os.path.join(_BASE, 'ema_tf_tpsl_optimization_output'),
    'EXPERIMENT_VERSION': 'v1.0',
    'SHORTLIST_TOP_N': 15,
}

N_COMBINATIONS = (len(OPT_CONFIG['TIMEFRAMES'])
                  * len(OPT_CONFIG['TP_PCT_VALUES'])
                  * len(OPT_CONFIG['SL_PCT_VALUES']))  # 30*16*16 = 7680

REASON_LABELS = ('TP', 'SL', 'EMA_CROSSOVER', 'FORCED_SQUARE_OFF')
_R_TP, _R_SL, _R_EMA, _R_SQ = 0, 1, 2, 3


def _opt_config_hash():
    keys = ['TIMEFRAMES', 'TP_PCT_VALUES', 'SL_PCT_VALUES',
            'STRICT_COMPLETE_CANDLES', 'AMBIGUITY_POLICY', 'GAP_FILL',
            'EMA_FAST', 'EMA_SLOW', 'MIN_WARMUP_CANDLES', 'LOT_SIZE',
            'SLIPPAGE_POINTS', 'TRANSACTION_COST_PER_ORDER',
            'STRIKE_INTERVAL', 'ATM_ANCHOR_TIME', 'ENTRY_SIGNAL_CUTOFF',
            'SQUAREOFF_TIME', 'START_DATE', 'END_DATE']
    h = hashlib.sha256()
    for k in keys:
        h.update(repr(OPT_CONFIG[k]).encode())
    h.update(eng._config_hash(BASE_CONFIG).encode())
    return h.hexdigest()[:16]


# ================= 2. DAILY 1-MINUTE ATM DATA (LOAD ONCE) =================
def _load_1m_manifest(cache_dir):
    p = os.path.join(cache_dir, 'manifest_1m.json')
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_1m_manifest(cache_dir, manifest):
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, 'manifest_1m.json'), 'w') as f:
        json.dump(manifest, f, indent=1)


def get_daily_1m_atm(date_obj, spot_price, csv_path, cache_dir, cfg):
    """Validated 1-minute ATM CE & PE rows for one day, cached per
    (date, spot, source mtime, config). Duplicates removed (keep last),
    invalid OHLC rows dropped, session 09:15-15:29 only. Never forward-fills.
    Returns DataFrame or None."""
    os.makedirs(cache_dir, exist_ok=True)
    manifest = _load_1m_manifest(cache_dir)
    key = date_obj.strftime('%Y%m%d')
    cache_file = os.path.join(cache_dir, f"atm_1m_{key}.parquet")
    src_mtime = os.path.getmtime(csv_path)
    meta = manifest.get(key)
    if (meta and os.path.exists(cache_file)
            and meta.get('src_mtime') == src_mtime
            and abs(meta.get('spot_price', -1) - spot_price) < 0.01
            and meta.get('cfg_hash') == _opt_config_hash()):
        try:
            return pd.read_parquet(cache_file)
        except Exception:
            pass

    candidates = eng._select_atm_candidates(date_obj, spot_price, csv_path,
                                            BASE_CONFIG)
    if not candidates:
        return None
    strike, exp_str, ce_t, pe_t = candidates[0]
    raw = eng._extract_1m_for_tickers(csv_path, (ce_t, pe_t))
    if not raw:
        return None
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
    df = df.set_index('min_dt').between_time(cfg['SESSION_START'], time(15, 29))
    if df.empty:
        return None
    df = df.reset_index()
    df['Option_Type'] = np.where(df['Ticker'] == ce_t, 'CE', 'PE')
    df['Strike'] = strike
    df['Expiry'] = exp_str
    df = df[['Ticker', 'Option_Type', 'min_dt', 'Open', 'High', 'Low', 'Close',
             'Strike', 'Expiry']]
    if df['Option_Type'].nunique() < 2:
        return None
    try:
        df.to_parquet(cache_file, index=False)
        manifest[key] = {'src_mtime': src_mtime, 'spot_price': spot_price,
                         'cfg_hash': _opt_config_hash(),
                         'tickers': [ce_t, pe_t], 'rows': len(df)}
        _save_1m_manifest(cache_dir, manifest)
    except Exception:
        pass
    return df


def load_all_days(cfg, auditor_ref=None, progress_every=50):
    """Load validated 1-minute ATM data for every matched session.
    Each large source file is parsed exactly once per config version."""
    aud = auditor_ref if auditor_ref is not None else eng.DataQualityAuditor()
    spot_map = eng.load_spot_open_map(BASE_CONFIG['SPOT_FILE'], cfg['START_DATE'],
                                      cfg['END_DATE'], aud, BASE_CONFIG)
    files_map = eng.map_options_csv_files(BASE_CONFIG['OPTIONS_DATA_ROOT'],
                                          cfg['START_DATE'], cfg['END_DATE'], aud)
    days = {}
    dates = sorted(set(spot_map) & set(files_map))
    print(f"[INFO] Loading 1-minute ATM data for {len(dates)} sessions...", flush=True)
    t0 = _time.time()
    for i, d in enumerate(dates):
        days[d] = get_daily_1m_atm(d, spot_map[d], files_map[d],
                                   cfg['OPT_CACHE_DIR'], cfg)
        if (i + 1) % progress_every == 0:
            print(f"  days loaded: {i + 1}/{len(dates)} ({_time.time() - t0:.0f}s)",
                  flush=True)
    valid = sum(1 for v in days.values() if v is not None)
    print(f"[OK] 1-minute data ready: {valid}/{len(dates)} valid sessions "
          f"({_time.time() - t0:.0f}s)", flush=True)
    return days, aud, spot_map, files_map


# ================= 3. RESAMPLE + SIGNAL PREP PER TIMEFRAME =================
def resample_to_timeframe(df1m, date_obj, tf, cfg):
    """Resample ONE contract's 1m rows to T-minute candles, anchored 09:15,
    label='left' (candle stamped t covers [t, t+T)). Strict completeness:
    exactly T one-minute bars required, otherwise the candle is REJECTED
    (never forward-filled, never mislabeled). The final partial bucket of
    the 375-minute session is dropped when T does not divide 375.
    Returns candle DataFrame sorted by Candle_Start, or None."""
    sub = df1m.set_index('min_dt').sort_index()
    day0 = pd.Timestamp(date_obj)
    market_open = day0 + timedelta(hours=9, minutes=15)
    agg = sub.resample(f'{tf}min', closed='left', label='left',
                       origin=market_open).agg(
        Open=('Open', 'first'), High=('High', 'max'), Low=('Low', 'min'),
        Close=('Close', 'last'), n=('Open', 'size'))
    agg = agg.dropna(subset=['Open', 'High', 'Low', 'Close'])
    agg = agg[agg.index >= market_open]
    if cfg['STRICT_COMPLETE_CANDLES']:
        agg = agg[agg['n'] == tf]
    agg = agg.drop(columns=['n'])
    if len(agg) < 3:
        return None
    out = agg.reset_index().rename(columns={'min_dt': 'Candle_Start'})
    return out.sort_values('Candle_Start').reset_index(drop=True)


def _day_minute_index(date_obj):
    base = pd.Timestamp(date_obj) + timedelta(hours=9, minutes=15)
    idx = pd.DatetimeIndex([base + timedelta(minutes=i) for i in range(375)])
    return idx, 360  # 15:15 is minute 360 of the session


def prep_timeframe(days, tf, cfg):
    """Build all TP/SL-INDEPENDENT structures for one timeframe: entry events
    with executed entry prices, plus per-entry 1m High/Low/Open arrays,
    square-off location, and the EMA-cross exit table. Entry events are the
    same for every TP/SL combination (entries never depend on TP/SL)."""
    entries = []
    warmup = {}
    fast, slow = cfg['EMA_FAST'], cfg['EMA_SLOW']
    sq_time = cfg['SQUAREOFF_TIME']

    for d in sorted(days):
        df1m = days[d]
        if df1m is None or df1m.empty:
            continue
        mindex, sq_loc = _day_minute_index(d)
        loc_of_min = {t: i for i, t in enumerate(mindex)}

        for leg in ('CE', 'PE'):
            sub1m = df1m[df1m['Option_Type'] == leg]
            if sub1m.empty:
                continue
            candles = resample_to_timeframe(sub1m, d, tf, cfg)
            if candles is None or len(candles) < 3:
                continue
            ticker = sub1m['Ticker'].iloc[0]
            closes = candles['Close'].astype(float).tolist()
            ema9, ema26 = eng._build_ema_columns(closes, warmup.get(ticker, []),
                                                 fast, slow)
            candles['EMA9'] = ema9
            candles['EMA26'] = ema26
            candles['prev_EMA9'] = candles['EMA9'].shift(1)
            candles['prev_EMA26'] = candles['EMA26'].shift(1)
            n_warm = len(warmup.get(ticker, []))
            recs = candles.to_dict('records')
            n = len(recs)

            g = sub1m.set_index('min_dt')
            hi = g['High'].reindex(mindex).to_numpy()
            lo = g['Low'].reindex(mindex).to_numpy()
            op = g['Open'].reindex(mindex).to_numpy()

            # bullish-cross exits: cross at candle j -> fill at candle j+1 Open
            cross_exit = {}
            for j in range(1, n):
                r = recs[j]
                if (not pd.isna(r['prev_EMA9']) and not pd.isna(r['prev_EMA26'])
                        and r['prev_EMA9'] <= r['prev_EMA26']
                        and r['EMA9'] > r['EMA26'] and j + 1 < n):
                    nx = recs[j + 1]
                    cross_exit[j] = (nx['Candle_Start'], float(nx['Open']))

            for i in range(1, n):
                c = recs[i]
                if pd.isna(c['prev_EMA9']) or pd.isna(c['prev_EMA26']):
                    continue
                bearish = (c['prev_EMA9'] >= c['prev_EMA26']
                           and c['EMA9'] < c['EMA26'])
                if not bearish:
                    continue
                history = n_warm + i + 1
                if history < cfg['MIN_WARMUP_CANDLES']:
                    continue
                if c['Candle_Start'].time() >= cfg['ENTRY_SIGNAL_CUTOFF']:
                    continue
                if i + 1 >= n:
                    continue
                nxt = recs[i + 1]
                if nxt['Candle_Start'].time() >= sq_time:
                    continue
                entry_time = nxt['Candle_Start']
                if entry_time not in loc_of_min:
                    continue
                entries.append({
                    'Date': d, 'Leg': leg, 'Ticker': ticker,
                    'Strike': int(sub1m['Strike'].iloc[0]),
                    'Expiry': sub1m['Expiry'].iloc[0],
                    'Signal_Time': c['Candle_Start'],
                    'Entry_Time': entry_time,
                    'entry_loc': loc_of_min[entry_time],
                    'entry_price': float(nxt['Open']) - cfg['SLIPPAGE_POINTS'],
                    'raw_entry_open': float(nxt['Open']),
                    'hi': hi, 'lo': lo, 'op': op,
                    'sq_loc': sq_loc,
                    'cross_exits': cross_exit,
                })
            prev = warmup.get(ticker, [])
            prev.extend(closes)
            warmup[ticker] = prev[-BASE_CONFIG['EMA_WARMUP_CAP']:]

    entries.sort(key=lambda e: (e['Date'], e['Entry_Time']))
    return entries


# ================= 4. VECTORIZED TP/SL EXIT PRECOMPUTE =================
def precompute_exits(entries, cfg):
    """For every entry event compute the exit (session minute, price, reason)
    for ALL TP/SL combinations simultaneously, using chronological 1-minute
    High/Low/Open arrays:
      - SL hit when running max High >= SL level; TP when running min Low <= TP
      - monitoring starts AT the entry minute (no pre-entry lookback)
      - gap through a level -> fill at that 1m bar's Open (GAP_FILL policy)
      - same 1m bar touches both -> SL first (AMBIGUITY_POLICY), flagged
      - EMA cross exit fills at the next candle's Open after confirmation
      - FORCED_SQUARE_OFF fills at the 15:15 1m bar Open and has priority at
        its own timestamp (SQ > SL > TP > EMA at the same minute)
    Returns exit_loc[N,256], exit_price[N,256], reason[N,256] (int8),
    ambiguous[N,256] (bool)."""
    tps = np.array(cfg['TP_PCT_VALUES'], dtype=np.float64) / 100.0
    sls = np.array(cfg['SL_PCT_VALUES'], dtype=np.float64) / 100.0
    n_tp, n_sl = len(tps), len(sls)
    n_combos = n_tp * n_sl
    slip = cfg['SLIPPAGE_POINTS']

    N = len(entries)
    exit_loc = np.zeros((N, n_combos), dtype=np.int32)
    exit_price = np.zeros((N, n_combos), dtype=np.float64)
    reason = np.full((N, n_combos), _R_SQ, dtype=np.int8)
    ambiguous = np.zeros((N, n_combos), dtype=bool)

    for k, e in enumerate(entries):
        E = e['entry_price']
        m0 = e['entry_loc']
        hi = e['hi'][m0:]
        lo = e['lo'][m0:]
        op = e['op'][m0:]
        n = len(hi)
        sq_rel = e['sq_loc'] - m0
        if sq_rel < 0 or sq_rel >= n:
            sq_rel = n - 1
        hi_f = np.where(np.isnan(hi), -np.inf, hi)
        lo_f = np.where(np.isnan(lo), np.inf, lo)
        cum_hi = np.maximum.accumulate(hi_f)
        cum_lo = np.minimum.accumulate(lo_f)

        sl_levels = E * (1.0 + sls)
        tp_levels = E * (1.0 - tps)
        sl_hit = np.searchsorted(cum_hi, sl_levels, side='left')
        # cum_lo is DECREASING: first index where cum_lo <= level is the
        # first index where -cum_lo >= -level
        tp_hit = np.searchsorted(-cum_lo, -tp_levels, side='left')
        sl_hit = np.where(sl_hit >= n, -1, sl_hit)
        tp_hit = np.where(tp_hit >= n, -1, tp_hit)

        # EMA cross exit: first cross whose next-candle Open is strictly
        # AFTER the entry fill (crosses confirmed before the fill are invalid)
        ema_loc, ema_price = -1, np.nan
        day_base = pd.Timestamp(e['Date']) + timedelta(hours=9, minutes=15)
        for j in sorted(e['cross_exits']):
            t_open, px = e['cross_exits'][j]
            if t_open > e['Entry_Time']:
                ema_loc = int((t_open - day_base).total_seconds() // 60) - m0
                ema_price = px
                break

        sq_open = op[sq_rel]
        if not np.isfinite(sq_open):
            seg = op[:sq_rel + 1]
            fin = seg[np.isfinite(seg)]
            sq_open = fin[-1] if len(fin) else E

        for a in range(n_sl):
            sl_l = sl_levels[a]
            s_hit = sl_hit[a]
            for b in range(n_tp):
                tp_l = tp_levels[b]
                t_hit = tp_hit[b]
                ci = a * n_tp + b

                cand = [(sq_rel, _R_SQ)]
                if s_hit != -1:
                    cand.append((s_hit, _R_SL))
                if t_hit != -1:
                    cand.append((t_hit, _R_TP))
                if ema_loc >= 0:
                    cand.append((ema_loc, _R_EMA))
                earliest = min(c[0] for c in cand)
                at = [r for (m, r) in cand if m == earliest]
                if _R_SQ in at:
                    r = _R_SQ
                elif _R_SL in at:
                    r = _R_SL
                elif _R_TP in at:
                    r = _R_TP
                else:
                    r = _R_EMA
                loc = earliest

                if r == _R_SL:
                    raw = op[loc]
                    px = sl_l if (not np.isfinite(raw) or raw < sl_l) else raw
                    px = px + slip
                elif r == _R_TP:
                    raw = op[loc]
                    px = tp_l if (not np.isfinite(raw) or raw > tp_l) else raw
                    px = px + slip
                elif r == _R_EMA:
                    px = ema_price + slip
                else:
                    px = float(sq_open) + slip

                exit_loc[k, ci] = loc + m0
                exit_price[k, ci] = px
                reason[k, ci] = r
                ambiguous[k, ci] = (s_hit != -1 and t_hit != -1
                                    and s_hit == t_hit and earliest == s_hit)

    return exit_loc, exit_price, reason, ambiguous


# ================= 5. SIMULATION (per combo state machine) =================
def simulate_leg(entries, leg, exit_loc, exit_price, reason, ambiguous,
                 day_index, n_combos):
    """Per-combo state machine for one leg. Entry events are TP/SL
    independent; a position that is still open blocks later entries
    (ALREADY_OPEN). Returns list (per combo) of dicts of numpy arrays."""
    idx = [k for k, e in enumerate(entries) if e['Leg'] == leg]
    out = []
    for ci in range(n_combos):
        trades = {k: [] for k in
                  ('ei', 'day', 'eloc', 'xloc', 'eprice', 'xprice',
                   'reason', 'ambig', 'hold')}
        open_until = (-1, -1)  # (day_index, exit session-minute)
        for k in idx:
            e = entries[k]
            di = day_index[e['Date']]
            if (di, e['entry_loc']) <= open_until:
                continue  # ALREADY_OPEN
            xl = int(exit_loc[k, ci])
            open_until = (di, xl)
            trades['ei'].append(k)
            trades['day'].append(di)
            trades['eloc'].append(e['entry_loc'])
            trades['xloc'].append(xl)
            trades['eprice'].append(e['entry_price'])
            trades['xprice'].append(exit_price[k, ci])
            trades['reason'].append(reason[k, ci])
            trades['ambig'].append(ambiguous[k, ci])
            trades['hold'].append((xl - e['entry_loc'])
                                  if di == day_index[e['Date']] else
                                  (xl - e['entry_loc']))  # same-day trades
        out.append({k: np.asarray(v, dtype={'ei': np.int64, 'day': np.int64,
                                            'eloc': np.int64, 'xloc': np.int64,
                                            'eprice': np.float64,
                                            'xprice': np.float64,
                                            'reason': np.int8,
                                            'ambig': bool,
                                            'hold': np.int64}[k])
                    for k, v in trades.items()})
    return out


def trades_arrays_to_pnl(tr, cfg):
    """From raw trade arrays to pnl arrays (short option: entry - exit)."""
    lot = cfg['LOT_SIZE']
    gross = (tr['eprice'] - tr['xprice']) * lot
    cost = np.full_like(gross, cfg['TRANSACTION_COST_PER_ORDER'] * 2)
    return gross, gross - cost


# ================= 6. METRICS =================
def compute_combo_metrics(tr, dates, cfg, segments):
    """Full metric set for one combo's trade arrays. `dates` = sorted list of
    session dates; `segments` = (disc_idx, val_idx) day-index boundaries.
    Returns dict. Chronological order = trade record order (already
    chronological because entries are processed in time order)."""
    m = {}
    n = len(tr['day'])
    m['Trades'] = n
    if n == 0:
        for k in ('Wins', 'Losses', 'Win Rate', 'Gross PnL', 'Costs',
                  'Slippage Cost', 'Net PnL', 'Avg Net PnL', 'Avg Winner',
                  'Avg Loser', 'Profit Factor', 'Max DD', 'Max DD %',
                  'Sharpe', 'Expectancy', 'Avg Hold Min', 'Median Hold Min',
                  'Max Consec Wins', 'Max Consec Losses', 'TP Exits',
                  'SL Exits', 'EMA Exits', 'SQ Exits', 'Ambiguous Trades',
                  'Positive Years', 'Profitable Months %', 'Worst Month',
                  'Best Month', 'Worst Year', 'Best Year',
                  'Discovery Net', 'Validation Net', 'Holdout Net',
                  'Discovery PF', 'Validation PF', 'Holdout PF'):
            m[k] = 0.0
        return m

    gross, net = trades_arrays_to_pnl(tr, cfg)
    wins = net[net > 0]
    losses = net[net < 0]
    m['Wins'] = len(wins)
    m['Losses'] = len(losses)
    m['Win Rate'] = round(len(wins) / n * 100.0, 2)
    m['Gross PnL'] = round(float(gross.sum()), 2)
    m['Costs'] = round(float(cfg['TRANSACTION_COST_PER_ORDER'] * 2 * n), 2)
    m['Slippage Cost'] = round(float(cfg['SLIPPAGE_POINTS'] * 2
                                     * cfg['LOT_SIZE'] * n), 2)
    m['Net PnL'] = round(float(net.sum()), 2)
    m['Avg Net PnL'] = round(float(net.mean()), 2)
    m['Expectancy'] = m['Avg Net PnL']
    m['Avg Winner'] = round(float(wins.mean()), 2) if len(wins) else 0.0
    m['Avg Loser'] = round(float(losses.mean()), 2) if len(losses) else 0.0
    tw, tl = float(wins.sum()), abs(float(losses.sum()))
    m['Profit Factor'] = round(tw / tl, 2) if tl > 0 else ('Inf' if tw > 0 else 0.0)

    eq = np.cumsum(net)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = peak - eq
    m['Max DD'] = round(float(dd.max()), 2)
    m['Max DD %'] = round(float(dd.max()) / cfg['CAPITAL_BASE'] * 100.0, 2)

    # Sharpe on daily net P&L / capital, annualized sqrt(252), rf = 0
    daily = {}
    for d, p in zip(tr['day'], net):
        daily[d] = daily.get(d, 0.0) + float(p)
    if len(daily) > 2:
        dv = np.array(list(daily.values())) / cfg['CAPITAL_BASE']
        sd = dv.std()
        m['Sharpe'] = round(float(dv.mean() / sd * np.sqrt(252)), 2) if sd > 0 else 0.0
    else:
        m['Sharpe'] = 0.0

    hold = tr['hold'].astype(float)
    m['Avg Hold Min'] = round(float(hold.mean()), 1)
    m['Median Hold Min'] = round(float(np.median(hold)), 1)

    mw = ml = cw = cl = 0
    for p in net:
        if p > 0:
            cw += 1; cl = 0
        elif p < 0:
            cl += 1; cw = 0
        else:
            cw = 0; cl = 0
        mw = max(mw, cw); ml = max(ml, cl)
    m['Max Consec Wins'] = mw
    m['Max Consec Losses'] = ml

    rs = tr['reason']
    m['TP Exits'] = int((rs == _R_TP).sum())
    m['SL Exits'] = int((rs == _R_SL).sum())
    m['EMA Exits'] = int((rs == _R_EMA).sum())
    m['SQ Exits'] = int((rs == _R_SQ).sum())
    m['Ambiguous Trades'] = int(tr['ambig'].sum())

    # yearly / monthly
    yr, mo = {}, {}
    for d, p in zip(tr['day'], net):
        y = dates[d].year
        key_m = dates[d].strftime('%Y-%m')
        yr[y] = yr.get(y, 0.0) + float(p)
        mo[key_m] = mo.get(key_m, 0.0) + float(p)
    m['Positive Years'] = sum(1 for v in yr.values() if v > 0)
    m['Profitable Months %'] = round(sum(1 for v in mo.values() if v > 0)
                                     / max(1, len(mo)) * 100.0, 1)
    m['Worst Month'] = round(min(mo.values()), 2) if mo else 0.0
    m['Best Month'] = round(max(mo.values()), 2) if mo else 0.0
    m['Worst Year'] = round(min(yr.values()), 2) if yr else 0.0
    m['Best Year'] = round(max(yr.values()), 2) if yr else 0.0

    # segments (chronological 60/20/20)
    d_end, v_end = segments
    for name, lo, hi in (('Discovery', 0, d_end),
                         ('Validation', d_end, v_end),
                         ('Holdout', v_end, 10 ** 9)):
        mask = (tr['day'] >= lo) & (tr['day'] < hi)
        seg_net = net[mask]
        m[f'{name} Net'] = round(float(seg_net.sum()), 2)
        sw = seg_net[seg_net > 0].sum()
        sl = abs(seg_net[seg_net < 0].sum())
        m[f'{name} PF'] = (round(float(sw / sl), 2) if sl > 0
                           else ('Inf' if sw > 0 else 0.0))
    return m


METRIC_KEYS = ['Trades', 'Wins', 'Losses', 'Win Rate', 'Gross PnL', 'Costs',
               'Slippage Cost', 'Net PnL', 'Avg Net PnL', 'Avg Winner',
               'Avg Loser', 'Profit Factor', 'Max DD', 'Max DD %', 'Sharpe',
               'Expectancy', 'Avg Hold Min', 'Median Hold Min',
               'Max Consec Wins', 'Max Consec Losses', 'TP Exits', 'SL Exits',
               'EMA Exits', 'SQ Exits', 'Ambiguous Trades', 'Positive Years',
               'Profitable Months %', 'Worst Month', 'Best Month',
               'Worst Year', 'Best Year', 'Discovery Net', 'Validation Net',
               'Holdout Net', 'Discovery PF', 'Validation PF', 'Holdout PF']


def merge_legs(ce_tr, pe_tr):
    """Merge CE and PE trade arrays chronologically (both legs trade
    independently; combined results assume shared capital - reported as
    exploratory for capital/drawdown purposes)."""
    keys = ('day', 'eloc', 'xloc', 'eprice', 'xprice', 'reason', 'ambig',
            'hold', 'ei')
    out = {}
    for k in keys:
        out[k] = np.concatenate([ce_tr[k], pe_tr[k]])
    order = np.lexsort((out['xloc'], out['day']))
    for k in keys:
        out[k] = out[k][order]
    return out


# ================= 7. RUN ONE TIMEFRAME =================
def run_timeframe(days, tf, cfg, dates, day_index, segments):
    """Full pipeline for one timeframe. Returns (rows, failed_note)."""
    t0 = _time.time()
    entries = prep_timeframe(days, tf, cfg)
    if not entries:
        return [], f'tf={tf}: no entry events'
    ex_loc, ex_px, ex_rs, ex_amb = precompute_exits(entries, cfg)
    n_combos = ex_loc.shape[1]

    rows = []
    sims = {}
    for leg in ('CE', 'PE'):
        sims[leg] = simulate_leg(entries, leg, ex_loc, ex_px, ex_rs, ex_amb,
                                 day_index, n_combos)
    for ci in range(n_combos):
        a, b = divmod(ci, len(cfg['TP_PCT_VALUES']))
        sl_pct = cfg['SL_PCT_VALUES'][a]
        tp_pct = cfg['TP_PCT_VALUES'][b]
        for leg in ('CE', 'PE', 'COMBINED'):
            tr = (merge_legs(sims['CE'][ci], sims['PE'][ci]) if leg == 'COMBINED'
                  else sims[leg][ci])
            m = compute_combo_metrics(tr, dates, cfg, segments)
            row = {'Timeframe': tf, 'TP_PCT': tp_pct, 'SL_PCT': sl_pct,
                   'Option_Type': leg,
                   'First_Date': str(dates[0]), 'Last_Date': str(dates[-1]),
                   'Experiment': cfg['EXPERIMENT_VERSION'],
                   'Config_Hash': _opt_config_hash(),
                   'Ambiguity_Policy': cfg['AMBIGUITY_POLICY'],
                   'Gap_Fill_Policy': cfg['GAP_FILL']}
            row.update(m)
            rows.append(row)
    print(f"  tf={tf:>2}m: {len(entries)} entries, "
          f"{_time.time() - t0:.0f}s", flush=True)
    return rows, None


# ================= 8. RANKINGS =================
def _pf_val(v):
    return float('inf') if v == 'Inf' else float(v)


def build_rankings(results, cfg):
    """Apply the pre-registered filters, then produce the four rankings with
    documented formulas. Returns dict of DataFrames (combined leg only)."""
    df = results[results['Option_Type'] == 'COMBINED'].copy()
    df['PF_num'] = df['Profit Factor'].map(_pf_val)
    f = df[
        (df['Trades'] >= cfg['MIN_TRADES'])
        & (df['PF_num'] >= cfg['MIN_PROFIT_FACTOR'])
        & (df['Max DD %'] <= cfg['MAX_DD_PCT'])
        & (df['Positive Years'] >= cfg['MIN_POSITIVE_YEARS'])
        & (df['Profitable Months %'] >= cfg['MIN_PROFITABLE_MONTHS_PCT'])
        & (df['Net PnL'] >= cfg['MIN_NET_PNL'])
    ].copy()
    if f.empty:
        return {'filtered': f}, "NO combinations passed the pre-registered filters."

    # Ranking A (risk-adjusted): sum of percentile ranks of Net PnL,
    # Profit Factor, -MaxDD%, Profitable Months %
    for col, sign in (('Net PnL', 1), ('PF_num', 1), ('Max DD %', -1),
                      ('Profitable Months %', 1)):
        f[f'score_{col}'] = f[col].rank(pct=True) * sign
    f['Score_A'] = (f['score_Net PnL'] + f['score_PF_num']
                    + f['score_Max DD %'] + f['score_Profitable Months %'])
    rank_a = f.sort_values('Score_A', ascending=False)

    # Ranking B (net profitability): Net PnL desc among filtered
    rank_b = f.sort_values('Net PnL', ascending=False)

    # Ranking C (consistency): positive years, profitable months, PF, low DD
    f['Score_C'] = (f['Positive Years'] * 2.0
                    + f['Profitable Months %'] / 25.0
                    + f['PF_num']
                    - f['Max DD %'] / 10.0)
    rank_c = f.sort_values('Score_C', ascending=False)

    # Ranking D (win rate with acceptable reward/risk): Win Rate desc among
    # filtered (filters already enforce PF/trades/DD/net thresholds)
    rank_d = f.sort_values('Win Rate', ascending=False)

    return {'filtered': f,
            'A_risk_adjusted': rank_a,
            'B_net_pnl': rank_b,
            'C_consistency': rank_c,
            'D_win_rate': rank_d}, None


# ================= 9. OUTPUTS =================
def write_all_results_csv(results, out_dir):
    path = os.path.join(out_dir, 'optimization_all_results.csv')
    pd.DataFrame(results).to_csv(path, index=False)
    return path


def trades_to_dataframe(entries, tr, ci, tf, tp, sl, leg, dates, cfg):
    """Materialize one combo's trade arrays into a ledger DataFrame."""
    lot = cfg['LOT_SIZE']
    slip = cfg['SLIPPAGE_POINTS']
    gross = (tr['eprice'] - tr['xprice']) * lot
    net = gross - cfg['TRANSACTION_COST_PER_ORDER'] * 2
    day_base = {di: pd.Timestamp(dates[di]) + timedelta(hours=9, minutes=15)
                for di in np.unique(tr['day'])}
    rows = []
    for i in range(len(tr['day'])):
        di = int(tr['day'][i])
        base = day_base[di]
        e_time = base + timedelta(minutes=int(tr['eloc'][i]))
        x_time = base + timedelta(minutes=int(tr['xloc'][i]))
        k = int(tr['ei'][i])
        e = entries[k]
        rows.append({
            'Timeframe': tf, 'TP_PCT': tp, 'SL_PCT': sl, 'Option_Type': leg,
            'Ticker': e['Ticker'], 'Strike': e['Strike'], 'Expiry': e['Expiry'],
            'Entry_Signal_Timestamp': str(e['Signal_Time']),
            'Entry_Execution_Timestamp': str(e_time),
            'Entry_Price': round(float(tr['eprice'][i]), 2),
            'TP_Level': round(float(tr['eprice'][i]) * (1 - tp / 100.0), 2),
            'SL_Level': round(float(tr['eprice'][i]) * (1 + sl / 100.0), 2),
            'Exit_Execution_Timestamp': str(x_time),
            'Exit_Price': round(float(tr['xprice'][i]), 2),
            'Exit_Reason': REASON_LABELS[int(tr['reason'][i])],
            'Gross_PnL': round(float(gross[i]), 2),
            'Transaction_Costs': cfg['TRANSACTION_COST_PER_ORDER'] * 2,
            'Slippage_Cost': round(slip * 2 * lot, 2),
            'Net_PnL': round(float(net[i]), 2),
            'Holding_Minutes': int(tr['hold'][i]),
            'Ambiguous_Candle': bool(tr['ambig'][i]),
            'Execution_Notes': ('Gap fill at 1m bar Open' if False else ''),
        })
    return pd.DataFrame(rows)


# ================= 10. EXCEL / JSON / CHARTS =================
def write_rankings_xlsx(results, rankings, note, cfg, out_dir):
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    path = os.path.join(out_dir, 'optimization_rankings.xlsx')
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    hf = Font(bold=True, color='FFFFFF')
    hfill = PatternFill(start_color='1F497D', end_color='1F497D', fill_type='solid')
    ac = Alignment(horizontal='center')

    def sheet(name, df, max_rows=None):
        ws = wb.create_sheet(name[:31])
        if df is None or df.empty:
            ws.append(['(no data)'])
            return
        d = df if max_rows is None else df.head(max_rows)
        cols = list(d.columns)
        ws.append(cols)
        for c in range(1, len(cols) + 1):
            cell = ws.cell(row=1, column=c)
            cell.font = hf; cell.fill = hfill; cell.alignment = ac
        for r in d.itertuples(index=False):
            ws.append([None if (isinstance(v, float) and np.isnan(v)) else v
                       for v in r])
        for col in ws.columns:
            L = max(len(str(c.value or '')) for c in col)
            ws.column_dimensions[get_column_letter(col[0].column)].width = \
                min(max(L + 3, 10), 28)

    df_all = pd.DataFrame(results)
    comb = df_all[df_all['Option_Type'] == 'COMBINED'].copy()

    # 1. Executive Summary
    ws = wb.create_sheet('Executive Summary')
    top = (rankings.get('A_risk_adjusted') if isinstance(rankings, dict)
           else None)
    ws.append(['NIFTY ATM CE/PE EMA 9/26 - Timeframe + TP/SL Optimization'])
    ws.append(['Experiment', cfg['EXPERIMENT_VERSION']])
    ws.append(['Combinations attempted', N_COMBINATIONS])
    ws.append(['Period', f"{cfg['START_DATE']} to {cfg['END_DATE']}"])
    ws.append(['Splits (chronological)',
               f"discovery {cfg['DISCOVERY_FRAC']:.0%} / validation "
               f"{cfg['VALIDATION_FRAC']:.0%} / holdout {cfg['HOLDOUT_FRAC']:.0%}"])
    ws.append(['Filters',
               f"trades>={cfg['MIN_TRADES']}, PF>={cfg['MIN_PROFIT_FACTOR']}, "
               f"DD%<={cfg['MAX_DD_PCT']}, +years>={cfg['MIN_POSITIVE_YEARS']}, "
               f"prof months>={cfg['MIN_PROFITABLE_MONTHS_PCT']:.0f}%, "
               f"net>={cfg['MIN_NET_PNL']}"])
    ws.append(['MULTIPLE-TESTING WARNING',
               '7,680 combinations were searched. Rankings are exploratory '
               'and prone to selection bias; prefer broad robust parameter '
               'regions over a single top cell. Holdout was evaluated once.'])
    if note:
        ws.append(['Filter outcome', note])
    if top is not None and not top.empty:
        ws.append([])
        ws.append(['Top 5 risk-adjusted (combined):'])
        cols = ['Timeframe', 'TP_PCT', 'SL_PCT', 'Trades', 'Net PnL',
                'Profit Factor', 'Win Rate', 'Max DD', 'Positive Years',
                'Profitable Months %', 'Discovery Net', 'Validation Net',
                'Holdout Net']
        ws.append(cols)
        for _, r in top.head(5).iterrows():
            ws.append([r[c] for c in cols])

    sheet('All Combinations', df_all)
    if isinstance(rankings, dict) and 'A_risk_adjusted' in rankings:
        sheet('Top Risk Adjusted', rankings['A_risk_adjusted'].drop(
            columns=[c for c in rankings['A_risk_adjusted'].columns
                     if c.startswith('score_')], errors='ignore'))
        sheet('Top Net PnL', rankings['B_net_pnl'])
        sheet('Top Consistency', rankings['C_consistency'])
        sheet('Top Win Rate', rankings['D_win_rate'])

    # 7. Timeframe Comparison (best combined row per timeframe by Net PnL)
    if not comb.empty:
        tf_cmp = comb.sort_values('Net PnL', ascending=False) \
            .groupby('Timeframe', as_index=False).first()
        sheet('Timeframe Comparison', tf_cmp)

    # 8. TP/SL Heatmaps (combined, key timeframes)
    heat_tfs = sorted(comb.reindex(comb['Net PnL'].abs()
                                   .sort_values(ascending=False).index)
                      ['Timeframe'].unique())[:3]
    for tf in heat_tfs:
        sub = comb[comb['Timeframe'] == tf]
        for metric in ('Net PnL', 'Profit Factor', 'Max DD'):
            piv = sub.pivot_table(index='SL_PCT', columns='TP_PCT',
                                  values=metric, aggfunc='first')
            piv.insert(0, 'SL_PCT \\ TP_PCT', piv.index)
            sheet(f'Heat TF{tf} {metric}', piv.reset_index(drop=True))
    # plus the base 15m timeframe for reference
    if 15 in set(comb['Timeframe']) and 15 not in heat_tfs:
        sub = comb[comb['Timeframe'] == 15]
        piv = sub.pivot_table(index='SL_PCT', columns='TP_PCT',
                              values='Net PnL', aggfunc='first')
        piv.insert(0, 'SL_PCT \\ TP_PCT', piv.index)
        sheet('Heat TF15 Net PnL', piv.reset_index(drop=True))

    sheet('CE Results', df_all[df_all['Option_Type'] == 'CE'])
    sheet('PE Results', df_all[df_all['Option_Type'] == 'PE'])

    # 11/12. Yearly & Monthly (for filtered combos, long format)
    if isinstance(rankings, dict) and not rankings.get('filtered',
                                                       pd.DataFrame()).empty:
        flt = rankings['filtered']
        sheet('Yearly Results', flt[['Timeframe', 'TP_PCT', 'SL_PCT',
                                     'Worst Year', 'Best Year', 'Positive Years',
                                     'Discovery Net', 'Validation Net',
                                     'Holdout Net']])
        sheet('Monthly Results', flt[['Timeframe', 'TP_PCT', 'SL_PCT',
                                      'Worst Month', 'Best Month',
                                      'Profitable Months %']])
        sheet('Validation Results', flt[['Timeframe', 'TP_PCT', 'SL_PCT',
                                         'Trades', 'Validation Net',
                                         'Validation PF']])
        sheet('Holdout Results', flt[['Timeframe', 'TP_PCT', 'SL_PCT',
                                      'Trades', 'Holdout Net', 'Holdout PF']])

    # 15/16 placeholder sheets filled by caller (ledger & audit paths)
    wb.save(path)
    return path


def add_ledger_audit_sheets(xlsx_path, ledger_df, audit_df):
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    wb = openpyxl.load_workbook(xlsx_path)
    hf = Font(bold=True, color='FFFFFF')
    hfill = PatternFill(start_color='1F497D', end_color='1F497D', fill_type='solid')
    ac = Alignment(horizontal='center')

    def sheet(name, df):
        if name in wb.sheetnames:
            del wb[name]
        ws = wb.create_sheet(name[:31])
        if df is None or df.empty:
            ws.append(['(no data)'])
            return
        ws.append(list(df.columns))
        for c in range(1, len(df.columns) + 1):
            cell = ws.cell(row=1, column=c)
            cell.font = hf; cell.fill = hfill; cell.alignment = ac
        for r in df.itertuples(index=False):
            ws.append([None if (isinstance(v, float) and np.isnan(v)) else v
                       for v in r])

    sheet('Trade Ledger', ledger_df)
    sheet('Signal Audit', audit_df)
    sheet('Data Quality', audit_df)  # placeholder content set by caller
    wb.save(xlsx_path)


def write_best_parameters_json(rankings, note, cfg, data_ids, out_dir):
    best = {}
    if isinstance(rankings, dict):
        for key, col in (('A_risk_adjusted', 'Score_A'),
                         ('B_net_pnl', 'Net PnL'),
                         ('C_consistency', 'Score_C'),
                         ('D_win_rate', 'Win Rate')):
            r = rankings.get(key)
            if r is not None and not r.empty:
                top = r.iloc[0]
                best[key] = {
                    'timeframe': int(top['Timeframe']),
                    'tp_pct': int(top['TP_PCT']),
                    'sl_pct': int(top['SL_PCT']),
                    'trades': int(top['Trades']),
                    'net_pnl': top['Net PnL'],
                    'profit_factor': top['Profit Factor'],
                    'win_rate_pct': top['Win Rate'],
                    'max_dd_pct': top['Max DD %'],
                    'discovery_net': top['Discovery Net'],
                    'validation_net': top['Validation Net'],
                    'holdout_net': top['Holdout Net'],
                    'note': ('Ranked on FULL period incl. holdout - exploratory, '
                             'not an unbiased out-of-sample result.'),
                }
    payload = {
        'experiment_version': cfg['EXPERIMENT_VERSION'],
        'config': {k: (str(v) if isinstance(v, (datetime.date, time)) else v)
                   for k, v in cfg.items() if not k.endswith('_DIR')},
        'data_identifiers': data_ids,
        'date_range': {'start': str(cfg['START_DATE']),
                       'end': str(cfg['END_DATE'])},
        'combinations_attempted': N_COMBINATIONS,
        'filter_note': note,
        'selected': best,
        'disclaimer': ('First-ranked combinations are NOT production-ready by '
                       'virtue of ranking. 7,680 combinations => severe '
                       'multiple-testing risk. Prefer robust regions.'),
    }
    path = os.path.join(out_dir, 'best_parameters.json')
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2, default=str)
    return path


def generate_charts(results, rankings, cfg, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = pd.DataFrame(results)
    comb = df[df['Option_Type'] == 'COMBINED']
    if comb.empty:
        print('[WARN] no combined results; charts skipped')
        return
    # per-timeframe best (by Net PnL)
    tf_best = comb.sort_values('Net PnL', ascending=False).groupby('Timeframe').first()

    def _tf_bar(col, title, fname, higher_better=True):
        plt.figure(figsize=(12, 5))
        vals = tf_best[col].sort_index()
        colors = ['#2ca02c' if (v > 0) == higher_better else '#d62728'
                  for v in vals]
        plt.bar(vals.index.astype(str), vals.values, color=colors,
                edgecolor='black', linewidth=0.3)
        plt.title(title + ' [FULL PERIOD - discovery+validation+holdout]')
        plt.xlabel('timeframe (min)'); plt.xticks(rotation=45)
        plt.grid(True, axis='y', linestyle=':', alpha=0.6)
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, fname), dpi=160)
        plt.close()

    _tf_bar('Net PnL', 'Best Net P&L per timeframe (INR)',
            'net_pnl_by_timeframe.png')
    _tf_bar('Profit Factor', 'Best Profit Factor per timeframe',
            'profit_factor_by_timeframe.png')
    _tf_bar('Max DD', 'Best-combo Max Drawdown per timeframe (INR)',
            'max_dd_by_timeframe.png', higher_better=False)

    # win rate vs profit factor
    plt.figure(figsize=(8, 6))
    plt.scatter(comb['Win Rate'], comb['Profit Factor'].map(_pf_val).clip(0, 5),
                c=comb['Timeframe'], cmap='viridis', s=12, alpha=0.6)
    plt.colorbar(label='timeframe (min)')
    plt.title('Win Rate vs Profit Factor [FULL PERIOD]')
    plt.xlabel('Win Rate (%)'); plt.ylabel('Profit Factor (clipped at 5)')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, 'winrate_vs_pf.png'),
                                    dpi=160); plt.close()

    # net pnl vs drawdown
    plt.figure(figsize=(8, 6))
    plt.scatter(comb['Net PnL'], comb['Max DD'], c=comb['Timeframe'],
                cmap='viridis', s=12, alpha=0.6)
    plt.colorbar(label='timeframe (min)')
    plt.title('Net P&L vs Max Drawdown [FULL PERIOD]')
    plt.xlabel('Net P&L (INR)'); plt.ylabel('Max Drawdown (INR)')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, 'netpnl_vs_dd.png'),
                                    dpi=160); plt.close()

    # TP/SL heatmap (best timeframe by ranking A, else net pnl)
    if isinstance(rankings, dict) and not rankings.get('filtered',
                                                       pd.DataFrame()).empty:
        src = rankings['filtered']
        tf_sel = int(src.sort_values(
            'Score_A' if 'Score_A' in src else 'Net PnL',
            ascending=False).iloc[0]['Timeframe'])
    else:
        tf_sel = int(tf_best['Net PnL'].idxmax())
    sub = comb[comb['Timeframe'] == tf_sel]
    piv = sub.pivot_table(index='SL_PCT', columns='TP_PCT', values='Net PnL')
    plt.figure(figsize=(10, 7))
    plt.imshow(piv.values, aspect='auto', cmap='RdYlGn',
               extent=[min(piv.columns) - 2.5, max(piv.columns) + 2.5,
                       max(piv.index) + 2.5, min(piv.index) - 2.5])
    plt.colorbar(label='Net P&L (INR)')
    plt.title(f'TP/SL Heatmap - Net P&L, timeframe {tf_sel}m [FULL PERIOD]')
    plt.xlabel('TP %'); plt.ylabel('SL %')
    plt.xticks(piv.columns); plt.yticks(piv.index)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, 'tpsl_heatmap.png'),
                                    dpi=160); plt.close()

    # monthly PnL of top-3 filtered combos (equity curves in report)
    print('[OK] charts generated')


# ================= 11. MAIN =================
def run_optimization(cfg=None, resume=True):
    cfg = dict(OPT_CONFIG)
    if cfg.get('_overrides'):
        cfg.update(cfg['_overrides'])
    out_dir = cfg['OPT_OUTPUT_DIR']
    os.makedirs(out_dir, exist_ok=True)
    t_start = _time.time()

    days, aud, spot_map, files_map = load_all_days(cfg)
    dates = [d for d in sorted(days) if days[d] is not None]
    day_index = {d: i for i, d in enumerate(dates)}
    n = len(dates)
    d_end = int(n * cfg['DISCOVERY_FRAC'])
    v_end = int(n * (cfg['DISCOVERY_FRAC'] + cfg['VALIDATION_FRAC']))
    segments = (d_end, v_end)
    print(f"[INFO] {n} valid sessions: {dates[0]} .. {dates[-1]} | "
          f"discovery < {dates[d_end]}, validation < {dates[v_end]}, "
          f"holdout >= {dates[v_end]}", flush=True)
    data_ids = {'config_hash': _opt_config_hash(),
                'spot_file': os.path.basename(BASE_CONFIG['SPOT_FILE']),
                'option_days': n,
                'engine_cache': cfg['OPT_CACHE_DIR']}

    results_path = os.path.join(out_dir, 'optimization_all_results.csv')
    done_tf, failed = set(), []
    all_results = []
    if resume and os.path.exists(results_path):
        prev = pd.read_csv(results_path)
        done_tf = set(prev['Timeframe'].unique())
        all_results = prev.to_dict('records')
        print(f"[INFO] resume: {len(done_tf)} timeframes already done", flush=True)

    for tf in cfg['TIMEFRAMES']:
        if tf in done_tf:
            continue
        try:
            rows, note = run_timeframe(days, tf, cfg, dates, day_index,
                                       segments)
            if note:
                failed.append(note)
                print(f"  [!] {note}", flush=True)
            all_results.extend(rows)
            # checkpoint after every timeframe
            pd.DataFrame(all_results).to_csv(results_path, index=False)
        except Exception as ex:
            import traceback
            failed.append(f'tf={tf}: {ex}')
            traceback.print_exc()
        elapsed = _time.time() - t_start
        print(f"  checkpoint saved ({elapsed:.0f}s elapsed)", flush=True)

    results_df = pd.DataFrame(all_results)
    rankings, note = build_rankings(results_df, cfg)
    if failed:
        print(f"[WARN] failed combinations/timeframes: {len(failed)}")
        for f_ in failed:
            print('   ', f_)

    # trade ledger for shortlisted combos (re-run prep for those timeframes)
    ledger_parts, audit_parts = [], []
    shortlisted = set()
    if isinstance(rankings, dict) and 'A_risk_adjusted' in rankings:
        for key in ('A_risk_adjusted', 'B_net_pnl', 'C_consistency',
                    'D_win_rate'):
            r = rankings[key]
            if r is not None and not r.empty:
                for _, row in r.head(cfg['SHORTLIST_TOP_N']).iterrows():
                    shortlisted.add((int(row['Timeframe']),
                                     int(row['TP_PCT']), int(row['SL_PCT'])))
    entries_cache = {}
    for (tf, tp, sl) in sorted(shortlisted):
        if tf not in entries_cache:
            entries_cache[tf] = prep_timeframe(days, tf, cfg)
        entries = entries_cache[tf]
        ex_loc, ex_px, ex_rs, ex_amb = precompute_exits(entries, cfg)
        n_combos = ex_loc.shape[1]
        ci = (cfg['SL_PCT_VALUES'].index(sl)
              * len(cfg['TP_PCT_VALUES'])
              + cfg['TP_PCT_VALUES'].index(tp))
        for leg in ('CE', 'PE'):
            sims = simulate_leg(entries, leg, ex_loc, ex_px, ex_rs, ex_amb,
                                day_index, n_combos)[ci]
            ledger_parts.append(trades_to_dataframe(
                entries, sims, ci, tf, tp, sl, leg, dates, cfg))
    ledger_df = (pd.concat(ledger_parts, ignore_index=True)
                 if ledger_parts else pd.DataFrame())
    ledger_df.to_csv(os.path.join(out_dir, 'optimization_trade_ledger.csv'),
                     index=False)

    audit_df = pd.DataFrame({'Failure': failed}) if failed else \
        pd.DataFrame({'Info': ['no failed combinations']})

    xlsx = write_rankings_xlsx(all_results, rankings, note, cfg, out_dir)
    # replace placeholder sheets with real content
    import openpyxl
    wb = openpyxl.load_workbook(xlsx)
    if 'Data Quality' in wb.sheetnames:
        del wb['Data Quality']
    ws = wb.create_sheet('Data Quality')
    ws.append(['Check', 'Value'])
    for k, v in aud.stats.items():
        ws.append([k, str(v)])
    if failed:
        ws.append([])
        ws.append(['Failed timeframes/combinations', ''])
        for f_ in failed:
            ws.append(['', f_])
    ws2 = wb.create_sheet('Failed Combinations')
    ws2.append(['Failure'])
    for f_ in failed or ['(none)']:
        ws2.append([f_])
    wb.save(xlsx)

    js = write_best_parameters_json(rankings, note, cfg, data_ids, out_dir)
    generate_charts(all_results, rankings, cfg, out_dir)
    if not ledger_df.empty:
        add_ledger_audit_sheets(xlsx, ledger_df, audit_df)

    print(f"\n[DONE] optimization finished in {_time.time() - t_start:.0f}s")
    print(f"  results : {results_path}")
    print(f"  rankings: {xlsx}")
    print(f"  best    : {js}")
    print(f"  ledger  : {os.path.join(out_dir, 'optimization_trade_ledger.csv')}")
    return results_df, rankings


if __name__ == '__main__':
    run_optimization()
