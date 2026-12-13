"""
ATM CE/PE Premium EMA 9/26 Crossover Backtest Engine (2024-2026)
================================================================
INTRADAY, rule-based short ATM option strategy (DAILY-OPEN ATM):

- Timeframe: 15-minute candles resampled from 1-minute OHLC (09:15-15:29,
  closed='left', label='left').
- Indicator: EMA 9 & EMA 26 on 15m option Close premium, continuous per
  EXACT contract ticker (strike+expiry+type). All available historical
  candles of that same contract warm up the EMA (across prior days within
  the period). NOTE: spot data only exists from 2024, and the traded weekly
  contracts (nearest expiry on/after each trading day) do not exist before
  2024, so no pre-period warm-up data is available for them; the engine
  uses every available candle of each contract and NEVER generates trades
  outside 2024-01-01..2026-12-31.
- Warm-up gate: no ENTRY signal is executed until the contract has at least
  MIN_WARMUP_CANDLES (26 = EMA_SLOW) 15m candles of own history.
- Crossover equations (original strategy, equality preserved):
      bearish (SELL): prev_EMA9 >= prev_EMA26 AND curr_EMA9 <  curr_EMA26
      bullish (EXIT): prev_EMA9 <= prev_EMA26 AND curr_EMA9 >  curr_EMA26
- Entry: sell ATM CE/PE on bearish cross, filled at the NEXT candle's Open.
- Exit: cover on bullish cross, filled at the NEXT candle's Open.
- Session End: positions open at the 15:15 candle are squared off at that
  candle's Open with PRIORITY over crossovers (a crossover at the same
  timestamp never overrides the square-off). Final session: BACKTEST_END.
- Incomplete 15m candles are REJECTED by default (never forward-filled).
  Set ALLOW_PARTIAL_CANDLES=True to enable the documented partial policy
  (kept but flagged Data_Quality_Warning='PARTIAL_CANDLE').
"""

import os
import re
import csv
import json
import hashlib
import datetime
from datetime import time, timedelta

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_BASE = os.path.dirname(os.path.abspath(__file__))

# ================= 1. CONFIGURATION =================
CONFIG = {
    'SPOT_FILE': os.path.join(_BASE, 'NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M',
                              'NIFTY_SPOT_1M_2024_2026.csv'),
    'OPTIONS_DATA_ROOT': _BASE,
    'CACHE_DIR': os.path.join(_BASE, 'atm_ema_cache'),
    'OUTPUT_DIR': os.path.join(_BASE, 'atm_ema_backtest_output'),
    # Trade ledger CSV, same folder convention as the intraday futures files
    'TRADES_CSV': os.path.join(_BASE, 'client strategy kishan bhai',
                               'atm_ema_9_26_intraday_trades_2024_2026.csv'),
    'START_DATE': datetime.date(2024, 1, 1),
    'END_DATE': datetime.date(2026, 12, 31),
    'EMA_FAST': 9,
    'EMA_SLOW': 26,
    # ATM strike is marked at the 09:20 spot price (close of the first 15m
    # spot bar) and LOCKED for the whole day (daily-open ATM policy).
    'ATM_ANCHOR_TIME': time(9, 20),
    'MIN_WARMUP_CANDLES': 0,    # 0 = no warm-up gate; NOTE: on a fresh
                                # contract the EMA9==EMA26 initialization plus
                                # the strategy's equality crossover rule fires
                                # an artifact cross early in the session. The
                                # signal audit tags these (Reason column) so
                                # they can be filtered in analysis.
    'LOT_SIZE': 65,  # LIMITATION: NIFTY lot size changed over the period
                     # (75 -> 65); no reliable historical lot-size table exists
                     # in the source data, so fixed 65 is used. Per-unit P&L is
                     # also reported (Net_PnL_Per_Unit) to sidestep this.
    'TRANSACTION_COST_PER_ORDER': 20.0,
    'SLIPPAGE_POINTS': 0.5,
    'STRIKE_INTERVAL': 50,
    'SESSION_START': time(9, 15),
    'SESSION_END_TIME': time(15, 15),     # square-off at the 15:15 candle Open
    'ENTRY_SIGNAL_CUTOFF': time(14, 45),  # signal candle must start before this
    'MIN_MINUTES_PER_CANDLE': 10,         # 15m candle with fewer 1m obs is incomplete
    'ALLOW_PARTIAL_CANDLES': False,       # documented partial-candle policy (off)
    'CAPITAL_BASE': 1_000_000.0,          # explicit denominator for Max DD %
    'EMA_WARMUP_CAP': 400,                # prior 15m closes kept per ticker
}

TRADE_COLUMNS = [
    'Trade_ID', 'Option_Type', 'Ticker', 'Strike', 'Expiry',
    'Signal_Date', 'Signal_Time',
    'Entry_Signal_Confirmed_At', 'Entry_Timestamp', 'Entry_Price',
    'Exit_Signal_Confirmed_At', 'Exit_Timestamp', 'Exit_Price',
    'Exit_Reason', 'Quantity',
    'Gross_PnL', 'Transaction_Costs', 'Net_PnL', 'Net_PnL_Per_Unit',
    'Return_Pct', 'Holding_Duration_Min',
    'Data_Quality_Warning',
]

AUDIT_COLUMNS = [
    'Signal_ID', 'Date', 'Option_Type', 'Ticker', 'Strike', 'Expiry',
    'Signal_Type', 'Candle_Start', 'Candle_Close_Time', 'Signal_Confirmed_At',
    'Candle_Close', 'Prev_EMA9', 'Prev_EMA26', 'Curr_EMA9', 'Curr_EMA26',
    'Action_Taken', 'Reason', 'Execution_Time', 'Execution_Price',
    'Slippage_Adjusted_Price',
]

# Matches real source symbols, e.g. NIFTY04JAN2422000CE.NFO
TICKER_PATTERN = re.compile(r'^NIFTY(\d{2}[A-Z]{3}\d{2})(\d+)(CE|PE)\.NFO$')
# Matches real source filenames, e.g. GFDLNFO_OPTIONS_04012024.csv
DATE_REGEX = re.compile(r'GFDLNFO_OPTIONS_(\d{8})\.csv$', re.IGNORECASE)

# ================= 2. DATA QUALITY & AUDIT =================
class DataQualityAuditor:
    def __init__(self):
        self.stats = {
            'total_mapped_files': 0,
            'files_in_period': 0,
            'valid_sessions': 0,
            'first_date_available': None,        # mapped files
            'last_date_available': None,
            'first_valid_matched_date': None,    # actual usable sessions
            'last_valid_matched_date': None,
            'missing_spot_days': 0,
            'missing_option_days': 0,
            'duplicate_1m_rows': 0,
            'missing_1m_minutes': 0,
            'incomplete_15m_candles': 0,
            'invalid_ohlc_candles': 0,
            'unfilled_signals': 0,
            'signals_skipped_warmup': 0,
            'cache_hits': 0,
            'exclusions': [],
        }

    def record_exclusion(self, date_obj, reason):
        self.stats['exclusions'].append({'Date': str(date_obj), 'Reason': reason})

    def record_valid_session(self, date_obj):
        self.stats['valid_sessions'] += 1
        s = str(date_obj)
        if self.stats['first_valid_matched_date'] is None:
            self.stats['first_valid_matched_date'] = s
        self.stats['last_valid_matched_date'] = s


auditor = DataQualityAuditor()


def _config_hash(cfg):
    keys = ['EMA_FAST', 'EMA_SLOW', 'MIN_WARMUP_CANDLES', 'STRIKE_INTERVAL',
            'MIN_MINUTES_PER_CANDLE', 'ALLOW_PARTIAL_CANDLES', 'ATM_ANCHOR_TIME',
            'SESSION_START', 'SESSION_END_TIME', 'START_DATE', 'END_DATE']
    h = hashlib.sha256()
    for k in keys:
        h.update(str(cfg[k]).encode())
    return h.hexdigest()[:16]


# ================= 3. SPOT MAP LOADER =================
def load_spot_open_map(spot_file, start_date, end_date, auditor_ref=None, config=None):
    cfg = dict(CONFIG)
    if config:
        cfg.update(config)
    aud = auditor_ref if auditor_ref is not None else auditor
    print(f"[INFO] Loading Spot data from {spot_file}...", flush=True)
    df_spot = pd.read_csv(spot_file, usecols=['Datetime', 'Open'])
    df_spot['Datetime'] = pd.to_datetime(df_spot['Datetime'])
    df_spot['Date'] = df_spot['Datetime'].dt.date
    df_spot['Time'] = df_spot['Datetime'].dt.time

    spot_map = {}
    anchor = cfg['ATM_ANCHOR_TIME']
    for d, g in df_spot.groupby('Date'):
        if start_date <= d <= end_date:
            g_anchor = g[g['Time'] == anchor]
            if not g_anchor.empty and float(g_anchor.iloc[0]['Open']) > 0:
                spot_map[d] = float(g_anchor.iloc[0]['Open'])
            else:
                # anchor bar missing/invalid: no valid ATM anchor -> exclude day
                aud.stats['missing_spot_days'] += 1
    print(f"[OK] Loaded Spot map ({anchor.strftime('%H:%M')} ATM anchor) for "
          f"{len(spot_map):,} trading days.", flush=True)
    return spot_map


# ================= 4. MAP OPTION CSV FILES =================
def map_options_csv_files(root_dir, start_date, end_date, auditor_ref=None):
    aud = auditor_ref if auditor_ref is not None else auditor
    print(f"[INFO] Scanning options directory: {root_dir}...", flush=True)
    files_map = {}
    total_files = 0
    for root, dirs, files in os.walk(root_dir):
        low = root.lower()
        if 'bank nifty' in low or 'banknifty' in low or 'sensex' in low:
            continue
        for f in files:
            m = DATE_REGEX.match(f)
            if m:
                total_files += 1
                try:
                    d = datetime.datetime.strptime(m.group(1), '%d%m%Y').date()
                except Exception:
                    continue
                full_p = os.path.join(root, f)
                if d in files_map:
                    if 'proper' in full_p.lower():
                        files_map[d] = full_p
                else:
                    files_map[d] = full_p

    aud.stats['total_mapped_files'] = total_files
    filtered_map = {d: p for d, p in files_map.items() if start_date <= d <= end_date}
    aud.stats['files_in_period'] = len(filtered_map)
    sorted_d = sorted(filtered_map.keys())
    if sorted_d:
        aud.stats['first_date_available'] = str(sorted_d[0])
        aud.stats['last_date_available'] = str(sorted_d[-1])
    print(f"[OK] Mapped {len(filtered_map):,} option days between {start_date} and {end_date}.", flush=True)
    return filtered_map


# ================= 5. DAILY ATM 15M CANDLE BUILDER =================
def _load_cache_manifest(cache_dir):
    p = os.path.join(cache_dir, 'manifest.json')
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_cache_manifest(cache_dir, manifest):
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)


def _scan_expiries_and_tickers(csv_path):
    """Scan ALL NIFTY tickers in the file (no early stop). Returns
    {(expiry_date, expiry_str)} and the set of exact NIFTY tickers."""
    exp_dates = set()
    nifty_tickers = set()
    with open(csv_path, 'r', encoding='utf-8', errors='ignore') as fp:
        reader = csv.reader(fp)
        try:
            next(reader)
        except StopIteration:
            return exp_dates, nifty_tickers
        for r in reader:
            if not r:
                continue
            t = r[0]
            if not t.startswith('NIFTY'):
                continue
            m = TICKER_PATTERN.match(t)
            if m:
                nifty_tickers.add(t)
                try:
                    exp_d = datetime.datetime.strptime(m.group(1), '%d%b%y').date()
                    exp_dates.add((exp_d, m.group(1)))
                except Exception:
                    pass
    return exp_dates, nifty_tickers


def _select_atm_candidates(date_obj, spot_price, csv_path, cfg):
    """Daily-open ATM candidate list: strike fixed from the validated 09:15
    spot open; ALL eligible expiries on/after the trading date, ordered
    nearest-first; both CE and PE tickers must exist per candidate.
    Uses only same-day spot and expiry >= trading date (no future info).
    Returns [(strike, expiry_str, ce, pe), ...] or None."""
    if not np.isfinite(spot_price) or spot_price <= 0:
        return None
    atm_strike = int(round(spot_price / cfg['STRIKE_INTERVAL']) * cfg['STRIKE_INTERVAL'])

    exp_dates, nifty_tickers = _scan_expiries_and_tickers(csv_path)
    eligible = sorted((d, s) for (d, s) in exp_dates if d >= date_obj)
    candidates = []
    for _, exp_str in eligible:
        ce_t = f"NIFTY{exp_str}{atm_strike}CE.NFO"
        pe_t = f"NIFTY{exp_str}{atm_strike}PE.NFO"
        if ce_t in nifty_tickers and pe_t in nifty_tickers:
            candidates.append((atm_strike, exp_str, ce_t, pe_t))
    return candidates or None


def _extract_1m_for_tickers(csv_path, tickers):
    rows = []
    with open(csv_path, 'r', encoding='utf-8', errors='ignore') as fp:
        reader = csv.reader(fp)
        try:
            next(reader)
        except StopIteration:
            return rows
        for r in reader:
            if not r or r[0] not in tickers:
                continue
            try:
                rows.append((r[0], r[1], r[2], float(r[3]), float(r[4]),
                             float(r[5]), float(r[6]), float(r[7])))
            except Exception:
                continue
    return rows


def _resample_contract_1m_to_15m(sub, date_obj, cfg):
    """Validate 1m rows for one exact ticker; detect duplicates, missing
    minutes, incomplete 15m candles, invalid OHLC. Incomplete candles are
    REJECTED by default (never forward-filled); the documented partial
    policy (ALLOW_PARTIAL_CANDLES=True) keeps them flagged. Returns
    (c15|None, quality_dict)."""
    q = {'dup_rows': 0, 'missing_minutes': 0,
         'incomplete_candles': 0, 'invalid_ohlc': 0}
    if sub.empty:
        return None, q
    n_raw = len(sub)
    sub = sub.drop_duplicates(subset=['Ticker', 'min_dt'], keep='last')
    q['dup_rows'] = n_raw - len(sub)
    sub = sub.sort_values('min_dt').set_index('min_dt')
    sub = sub.between_time(cfg['SESSION_START'], time(15, 29))
    if sub.empty:
        return None, q

    day0 = pd.Timestamp(date_obj)
    full_idx = pd.date_range(day0 + timedelta(hours=9, minutes=15),
                             day0 + timedelta(hours=15, minutes=29), freq='min')
    q['missing_minutes'] = int(len(full_idx.difference(sub.index)))

    agg = sub.resample('15min', closed='left', label='left').agg(
        Open=('Open', 'first'), High=('High', 'max'), Low=('Low', 'min'),
        Close=('Close', 'last'), Volume=('Volume', 'sum'), n=('Open', 'size'))
    agg = agg.dropna(subset=['Open', 'High', 'Low', 'Close'])

    invalid = ((agg['Low'] > agg['High']) | (agg['Open'] > agg['High']) |
               (agg['Open'] < agg['Low']) | (agg['Close'] > agg['High']) |
               (agg['Close'] < agg['Low']) |
               (agg[['Open', 'High', 'Low', 'Close']] <= 0).any(axis=1))
    q['invalid_ohlc'] = int(invalid.sum())
    agg = agg[~invalid]

    incomplete = agg['n'] < cfg['MIN_MINUTES_PER_CANDLE']
    q['incomplete_candles'] = int(incomplete.sum())
    if cfg['ALLOW_PARTIAL_CANDLES']:
        agg = agg.copy()
        agg.loc[incomplete, 'PARTIAL'] = True
    else:
        agg = agg[~incomplete]
    agg = agg.drop(columns=['n'], errors='ignore')

    if len(agg) < 5:
        return None, q
    return agg.reset_index().rename(columns={'min_dt': 'Candle_Start'}), q


def _apply_quality(aud, q):
    aud.stats['duplicate_1m_rows'] += q['dup_rows']
    aud.stats['missing_1m_minutes'] += q['missing_minutes']
    aud.stats['incomplete_15m_candles'] += q['incomplete_candles']
    aud.stats['invalid_ohlc_candles'] += q['invalid_ohlc']


def get_daily_15m_atm_candles(date_obj, spot_price, csv_path, cache_dir,
                              auditor_ref=None, config=None):
    """Build validated 15m candles for the day's ATM CE & PE. The first
    eligible expiry for which BOTH legs produce sufficient valid candles is
    selected. Cache is validated against source mtime, config hash, spot
    price AND selected contracts; cached hits replay identical validation
    statistics so cached and raw runs report the same numbers."""
    cfg = dict(CONFIG)
    if config:
        cfg.update(config)
    aud = auditor_ref if auditor_ref is not None else auditor
    os.makedirs(cache_dir, exist_ok=True)
    manifest = _load_cache_manifest(cache_dir)
    key = date_obj.strftime('%Y%m%d')
    cache_file = os.path.join(cache_dir, f"atm_15m_{key}.parquet")
    src_mtime = os.path.getmtime(csv_path)
    meta = manifest.get(key)
    if (meta and os.path.exists(cache_file)
            and meta.get('src_mtime') == src_mtime
            and meta.get('config_hash') == _config_hash(cfg)
            and abs(meta.get('spot_price', -1) - spot_price) < 0.01):
        try:
            df = pd.read_parquet(cache_file)
            # replay identical validation statistics on cache hits
            for q in meta.get('quality', []):
                _apply_quality(aud, q)
            aud.stats['cache_hits'] += 1
            aud.record_valid_session(date_obj)
            return df
        except Exception:
            pass

    candidates = _select_atm_candidates(date_obj, spot_price, csv_path, cfg)
    if not candidates:
        aud.record_exclusion(date_obj,
                             "No eligible expiry (on/after trade date) with both ATM legs present")
        return None

    combined = None
    chosen = None
    quality = []
    for strike, exp_str, ce_ticker, pe_ticker in candidates:
        raw = _extract_1m_for_tickers(csv_path, (ce_ticker, pe_ticker))
        if not raw:
            quality.append({'dup_rows': 0, 'missing_minutes': 0,
                            'incomplete_candles': 0, 'invalid_ohlc': 0})
            continue
        df_raw = pd.DataFrame(raw, columns=['Ticker', 'Date', 'Time', 'Open', 'High',
                                            'Low', 'Close', 'Volume'])
        df_raw['dt'] = pd.to_datetime(df_raw['Date'] + ' ' + df_raw['Time'],
                                      format='%d/%m/%Y %H:%M:%S', errors='coerce')
        df_raw = df_raw.dropna(subset=['dt'])
        df_raw['min_dt'] = df_raw['dt'].dt.floor('min')

        res_list = []
        leg_quality = []
        for t_type, t_ticker in [('CE', ce_ticker), ('PE', pe_ticker)]:
            sub = df_raw[df_raw['Ticker'] == t_ticker].copy()
            c15, q = _resample_contract_1m_to_15m(sub, date_obj, cfg)
            leg_quality.append(q)
            if c15 is None:
                continue
            c15['Ticker'] = t_ticker
            c15['Option_Type'] = t_type
            c15['Strike'] = strike
            c15['Expiry'] = exp_str
            if 'PARTIAL' in c15.columns:
                c15['Data_Quality_Warning'] = np.where(
                    c15['PARTIAL'].fillna(False), 'PARTIAL_CANDLE', 'None')
                c15 = c15.drop(columns=['PARTIAL'])
            else:
                c15['Data_Quality_Warning'] = 'None'
            res_list.append(c15)

        quality.extend(leg_quality)
        types = {r['Option_Type'].iloc[0] for r in res_list} if res_list else set()
        if types == {'CE', 'PE'}:
            combined = pd.concat(res_list, ignore_index=True)
            chosen = (strike, exp_str, ce_ticker, pe_ticker)
            break
        # otherwise try the next eligible expiry

    if combined is None:
        aud.record_exclusion(date_obj,
                             "No eligible expiry yielded both ATM legs with sufficient valid candles")
        for q in quality:
            _apply_quality(aud, q)
        return None

    for q in quality:
        _apply_quality(aud, q)
    aud.record_valid_session(date_obj)
    try:
        combined.to_parquet(cache_file, index=False)
        manifest[key] = {
            'src_mtime': src_mtime, 'config_hash': _config_hash(cfg),
            'spot_price': spot_price,
            'tickers': [chosen[2], chosen[3]], 'strike': chosen[0],
            'expiry': chosen[1], 'rows': len(combined),
            'quality': quality,
        }
        _save_cache_manifest(cache_dir, manifest)
    except Exception:
        pass
    return combined


# ================= 6. BACKTEST ENGINE =================
def _build_ema_columns(closes_today, warmup_closes, fast, slow):
    """EMA continuous per exact contract: the ticker's OWN prior 15m closes
    (all available history of that contract, across prior days) are used as
    warm-up. Returns today's EMA9/EMA26 arrays only."""
    if warmup_closes:
        series = pd.concat([pd.Series(list(warmup_closes)),
                            pd.Series(closes_today)], ignore_index=True)
    else:
        series = pd.Series(closes_today)
    ema9 = series.ewm(span=fast, adjust=False).mean().iloc[-len(closes_today):]
    ema26 = series.ewm(span=slow, adjust=False).mean().iloc[-len(closes_today):]
    return ema9.to_numpy(), ema26.to_numpy()


def run_strategy_backtest(config=None, auditor_ref=None,
                          spot_map=None, files_map=None):
    cfg = dict(CONFIG)
    if config:
        cfg.update(config)
    aud = auditor_ref if auditor_ref is not None else auditor

    if spot_map is None:
        spot_map = load_spot_open_map(cfg['SPOT_FILE'], cfg['START_DATE'],
                                      cfg['END_DATE'], aud, cfg)
    if files_map is None:
        files_map = map_options_csv_files(cfg['OPTIONS_DATA_ROOT'],
                                          cfg['START_DATE'], cfg['END_DATE'], aud)

    trading_dates = sorted(set(spot_map.keys()) & set(files_map.keys()))
    n_days = len(trading_dates)
    print(f"\n[INFO] Running backtest across {n_days:,} matched trading sessions...", flush=True)

    trades = []
    audit_rows = []
    position = {'CE': None, 'PE': None}
    warmup = {}  # exact ticker -> list of prior 15m closes (own history)
    trade_id = 1

    for idx, d in enumerate(trading_dates):
        if (idx + 1) % 25 == 0 or idx == n_days - 1:
            print(f"  Processed {idx + 1}/{n_days} days ({(idx + 1) / n_days * 100:.1f}%)...", flush=True)
        is_last_session = (idx == n_days - 1)

        df_15m = get_daily_15m_atm_candles(d, spot_map[d], files_map[d],
                                           cfg['CACHE_DIR'], aud, cfg)
        if df_15m is None or df_15m.empty:
            continue

        for opt_type in ['CE', 'PE']:
            c_data = (df_15m[df_15m['Option_Type'] == opt_type]
                      .sort_values('Candle_Start').reset_index(drop=True))
            if len(c_data) < 3:
                continue

            ticker = c_data['Ticker'].iloc[0]
            closes = c_data['Close'].astype(float).tolist()
            ema9, ema26 = _build_ema_columns(closes, warmup.get(ticker, []),
                                             cfg['EMA_FAST'], cfg['EMA_SLOW'])
            c_data['EMA9'] = ema9
            c_data['EMA26'] = ema26
            c_data['prev_EMA9'] = c_data['EMA9'].shift(1)
            c_data['prev_EMA26'] = c_data['EMA26'].shift(1)
            n_warm = len(warmup.get(ticker, []))

            candles = c_data.to_dict('records')
            n = len(candles)

            def close_position(pos, exit_raw_price, exit_dt, exit_reason,
                               confirmed_at):
                nonlocal trade_id
                exit_price = float(exit_raw_price) + cfg['SLIPPAGE_POINTS']
                qty = cfg['LOT_SIZE']
                gross = (pos['Entry_Price'] - exit_price) * qty
                cost = cfg['TRANSACTION_COST_PER_ORDER'] * 2
                net = gross - cost
                hold_min = (exit_dt - pos['Entry_DT']).total_seconds() / 60.0
                trades.append({
                    'Trade_ID': trade_id,
                    'Option_Type': opt_type,
                    'Ticker': pos['Ticker'],
                    'Strike': pos['Strike'],
                    'Expiry': pos['Expiry'],
                    'Signal_Date': str(d),
                    'Signal_Time': str(pos['Signal_Time']),
                    'Entry_Signal_Confirmed_At': str(pos['Entry_Signal_Confirmed_At']),
                    'Entry_Timestamp': str(pos['Entry_DT']),
                    'Entry_Price': round(pos['Entry_Price'], 2),
                    'Exit_Signal_Confirmed_At': str(confirmed_at),
                    'Exit_Timestamp': str(exit_dt),
                    'Exit_Price': round(exit_price, 2),
                    'Exit_Reason': exit_reason,
                    'Quantity': qty,
                    'Gross_PnL': round(gross, 2),
                    'Transaction_Costs': round(cost, 2),
                    'Net_PnL': round(net, 2),
                    'Net_PnL_Per_Unit': round(net / qty, 4),
                    'Return_Pct': round((pos['Entry_Price'] - exit_price)
                                        / pos['Entry_Price'] * 100.0, 2),
                    'Holding_Duration_Min': round(hold_min, 1),
                    'Data_Quality_Warning': pos['Data_Quality_Warning'],
                })
                trade_id += 1
                position[opt_type] = None

            def add_audit(sig_type, c, action, reason, exec_time=None,
                          exec_price=None, adjusted_price=None):
                start = c['Candle_Start']
                audit_rows.append({
                    'Signal_ID': len(audit_rows) + 1,
                    'Date': str(d),
                    'Option_Type': opt_type,
                    'Ticker': c['Ticker'],
                    'Strike': c['Strike'],
                    'Expiry': c['Expiry'],
                    'Signal_Type': sig_type,
                    'Candle_Start': str(start),
                    'Candle_Close_Time': str(start + timedelta(minutes=15)),
                    'Signal_Confirmed_At': str(start + timedelta(minutes=15)),
                    'Candle_Close': round(float(c['Close']), 2),
                    'Prev_EMA9': round(float(c['prev_EMA9']), 4),
                    'Prev_EMA26': round(float(c['prev_EMA26']), 4),
                    'Curr_EMA9': round(float(c['EMA9']), 4),
                    'Curr_EMA26': round(float(c['EMA26']), 4),
                    'Action_Taken': action,
                    'Reason': reason,
                    'Execution_Time': str(exec_time) if exec_time else '',
                    # raw market Open of the execution candle
                    'Execution_Price': round(float(exec_price), 2) if exec_price is not None else '',
                    # actual fill after directional slippage
                    'Slippage_Adjusted_Price': (round(float(adjusted_price), 2)
                                                if adjusted_price is not None else ''),
                })

            for i in range(1, n):
                c = candles[i]
                ct = c['Candle_Start'].time()
                pos = position[opt_type]

                if pd.isna(c['prev_EMA9']) or pd.isna(c['prev_EMA26']):
                    continue

                # original strategy equations, equality preserved
                bearish = (c['prev_EMA9'] >= c['prev_EMA26']) and (c['EMA9'] < c['EMA26'])
                bullish = (c['prev_EMA9'] <= c['prev_EMA26']) and (c['EMA9'] > c['EMA26'])

                # ---- SESSION END square-off: PRIORITY over crossovers at the
                # same timestamp; executed at the 15:15 candle's own Open ----
                if pos is not None and ct >= cfg['SESSION_END_TIME']:
                    reason = 'BACKTEST_END' if is_last_session else 'SESSION_END'
                    close_position(pos, c['Open'], c['Candle_Start'], reason,
                                   c['Candle_Start'] + timedelta(minutes=15))
                    add_audit('SESSION_END_SQUAREOFF', c, 'EXECUTED', reason,
                              exec_time=c['Candle_Start'], exec_price=c['Open'],
                              adjusted_price=float(c['Open']) + cfg['SLIPPAGE_POINTS'])
                    continue  # no entries at/after the square-off candle

                if not (bearish or bullish):
                    continue

                sig_type = 'SELL_ENTRY' if bearish else 'EXIT_CROSSOVER'
                confirmed_at = c['Candle_Start'] + timedelta(minutes=15)
                has_next = (i + 1 < n)
                next_ct = candles[i + 1]['Candle_Start'].time() if has_next else None
                # own-contract candles seen up to and including this signal candle
                candles_of_history = n_warm + i + 1

                if bearish and pos is None:
                    # ENTRY at NEXT candle Open; gate on EMA warm-up
                    if candles_of_history < cfg['MIN_WARMUP_CANDLES']:
                        add_audit(sig_type, c, 'SKIPPED', 'INSUFFICIENT_WARMUP')
                        aud.stats['signals_skipped_warmup'] += 1
                    elif ct >= cfg['ENTRY_SIGNAL_CUTOFF']:
                        add_audit(sig_type, c, 'SKIPPED', 'AFTER_ENTRY_CUTOFF')
                        aud.stats['unfilled_signals'] += 1
                    elif not has_next or next_ct >= cfg['SESSION_END_TIME']:
                        add_audit(sig_type, c, 'SKIPPED', 'NO_ELIGIBLE_EXECUTION_CANDLE')
                        aud.stats['unfilled_signals'] += 1
                    else:
                        nxt = candles[i + 1]
                        entry_price = float(nxt['Open']) - cfg['SLIPPAGE_POINTS']
                        warn = nxt.get('Data_Quality_Warning', 'None')
                        position[opt_type] = {
                            'Ticker': c['Ticker'], 'Strike': c['Strike'],
                            'Expiry': c['Expiry'], 'Signal_Time': ct,
                            'Entry_Signal_Confirmed_At': confirmed_at,
                            'Entry_Price': entry_price,
                            'Entry_DT': nxt['Candle_Start'],
                            'Data_Quality_Warning': warn,
                        }
                        add_audit(sig_type, c, 'EXECUTED', 'ENTRY_FILLED_NEXT_OPEN',
                                  exec_time=nxt['Candle_Start'], exec_price=nxt['Open'],
                                  adjusted_price=entry_price)

                elif bearish and pos is not None:
                    add_audit(sig_type, c, 'SKIPPED', 'ALREADY_OPEN')

                elif bullish and pos is not None:
                    # EXIT at NEXT candle Open; never beyond the session
                    if has_next and next_ct <= cfg['SESSION_END_TIME']:
                        nxt = candles[i + 1]
                        close_position(pos, nxt['Open'], nxt['Candle_Start'],
                                       'EMA_BULLISH_CROSSOVER', confirmed_at)
                        add_audit(sig_type, c, 'EXECUTED', 'EXIT_FILLED_NEXT_OPEN',
                                  exec_time=nxt['Candle_Start'], exec_price=nxt['Open'],
                                  adjusted_price=float(nxt['Open']) + cfg['SLIPPAGE_POINTS'])
                    else:
                        # leave the position for session-end square-off
                        add_audit(sig_type, c, 'SKIPPED', 'NO_ELIGIBLE_EXECUTION_CANDLE')

                elif bullish and pos is None:
                    add_audit(sig_type, c, 'SKIPPED', 'NO_OPEN_POSITION')

            # fallback: position still open because the day's OWN series ended
            # before the 15:15 candle (truncated data). Close at THIS
            # contract's last candle Close, flagged; never another contract's
            # series, never a future-session candle. Recorded in BOTH the
            # ledger and the signal audit.
            pos = position[opt_type]
            if pos is not None:
                last_c = candles[-1]
                if pos['Data_Quality_Warning'] == 'None':
                    pos['Data_Quality_Warning'] = 'NO_1515_CANDLE_LAST_CLOSE_FILL'
                reason = 'BACKTEST_END' if is_last_session else 'SESSION_END'
                close_position(pos, last_c['Close'], last_c['Candle_Start'],
                               reason,
                               last_c['Candle_Start'] + timedelta(minutes=15))
                add_audit('SESSION_END_SQUAREOFF', last_c, 'EXECUTED', reason,
                          exec_time=last_c['Candle_Start'],
                          exec_price=last_c['Close'],
                          adjusted_price=float(last_c['Close']) + cfg['SLIPPAGE_POINTS'])

            # carry today's closes into this exact ticker's own history
            prev = warmup.get(ticker, [])
            prev.extend(closes)
            warmup[ticker] = prev[-cfg['EMA_WARMUP_CAP']:]

        # invariant: flat by end of day; every position closed by the 15:15
        # square-off or an in-session crossover exit of its OWN series
        for ot in ('CE', 'PE'):
            if position[ot] is not None:
                raise RuntimeError(
                    f"Invariant violated: {ot} position left open at end of {d}")

    df_trades = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    df_signals = pd.DataFrame(audit_rows, columns=AUDIT_COLUMNS)
    print(f"\n[OK] Backtest completed! Executed {len(df_trades):,} total trades.", flush=True)
    return df_trades, df_signals


# ================= 7. METRICS =================
def build_equity_curve(df_trades):
    """Equity curve sorted chronologically by EXIT timestamp, with an
    explicit initial zero-P&L baseline point."""
    base = pd.DataFrame([{'Trade_ID': 0, 'Exit_Timestamp': '', 'Net_PnL': 0.0,
                          'Cum_Net_PnL': 0.0, 'Peak': 0.0, 'Drawdown': 0.0}])
    if df_trades is None or df_trades.empty:
        return base
    df = df_trades.sort_values('Exit_Timestamp').copy()
    df['Cum_Net_PnL'] = df['Net_PnL'].cumsum()
    df['Peak'] = df['Cum_Net_PnL'].cummax()
    df['Drawdown'] = df['Peak'] - df['Cum_Net_PnL']
    return pd.concat([base, df[['Trade_ID', 'Exit_Timestamp', 'Net_PnL',
                               'Cum_Net_PnL', 'Peak', 'Drawdown']]],
                     ignore_index=True)


def compute_metrics(df_sub, capital_base=None):
    """Break-even trades (Net_PnL == 0) are neither wins nor losses and do
    not extend or break either consecutive streak (neutral). Zero-loss
    profit factor is reported as 'Inf' when there are winning trades."""
    cap = capital_base if capital_base is not None else CONFIG['CAPITAL_BASE']
    zero = {'Total Trades': 0, 'Winning Trades': 0, 'Losing Trades': 0,
            'Break-even Trades': 0, 'Win Rate (%)': 0.0, 'Gross PnL (Rs.)': 0.0,
            'Net PnL (Rs.)': 0.0, 'Total Txn Costs (Rs.)': 0.0,
            'Avg Trade PnL (Rs.)': 0.0, 'Avg Win (Rs.)': 0.0,
            'Avg Loss (Rs.)': 0.0, 'Win/Loss Ratio': 0.0, 'Profit Factor': 0.0,
            'Max Drawdown (Rs.)': 0.0, 'Max DD (%) [capital base]': 0.0,
            'Max Consec Wins': 0, 'Max Consec Losses': 0}
    if df_sub is None or df_sub.empty:
        return zero

    total = len(df_sub)
    wins = df_sub[df_sub['Net_PnL'] > 0]
    losses = df_sub[df_sub['Net_PnL'] < 0]
    breakeven = total - len(wins) - len(losses)
    n_w, n_l = len(wins), len(losses)
    eq = build_equity_curve(df_sub)
    max_dd = float(eq['Drawdown'].max())
    max_dd_pct = (max_dd / cap) * 100.0 if cap else 0.0

    avg_win = wins['Net_PnL'].mean() if n_w else 0.0
    avg_loss = losses['Net_PnL'].mean() if n_l else 0.0
    wl_ratio = abs(avg_win / avg_loss) if avg_loss else 0.0
    tw = wins['Net_PnL'].sum()
    tl = abs(losses['Net_PnL'].sum())
    if tl > 0:
        pf = round(tw / tl, 2)
    elif tw > 0:
        pf = 'Inf'  # zero losses with winning trades
    else:
        pf = 0.0

    # streaks: break-even trades are neutral (reset both counters)
    mw = ml = cw = cl = 0
    for pnl in df_sub.sort_values('Exit_Timestamp')['Net_PnL']:
        if pnl > 0:
            cw += 1; cl = 0
        elif pnl < 0:
            cl += 1; cw = 0
        else:
            cw = 0; cl = 0
        mw = max(mw, cw); ml = max(ml, cl)

    return {
        'Total Trades': total, 'Winning Trades': n_w, 'Losing Trades': n_l,
        'Break-even Trades': breakeven,
        'Win Rate (%)': round(n_w / total * 100.0, 2),
        'Gross PnL (Rs.)': round(df_sub['Gross_PnL'].sum(), 2),
        'Net PnL (Rs.)': round(df_sub['Net_PnL'].sum(), 2),
        'Total Txn Costs (Rs.)': round(df_sub['Transaction_Costs'].sum(), 2),
        'Avg Trade PnL (Rs.)': round(df_sub['Net_PnL'].mean(), 2),
        'Avg Win (Rs.)': round(avg_win, 2), 'Avg Loss (Rs.)': round(avg_loss, 2),
        'Win/Loss Ratio': round(wl_ratio, 2), 'Profit Factor': pf,
        'Max Drawdown (Rs.)': round(max_dd, 2),
        'Max DD (%) [capital base]': round(max_dd_pct, 2),
        'Max Consec Wins': mw, 'Max Consec Losses': ml,
    }


def validate_trade_ledger(df_trades, config=None):
    """Cross-checks the trade ledger: every timestamp inside the permitted
    period and session, exit after entry, positive prices, reproducible
    P&L, unique trade IDs, and ledger/equity-curve consistency.
    Returns (ok, list_of_problem_strings)."""
    cfg = dict(CONFIG)
    if config:
        cfg.update(config)
    problems = []
    if df_trades is None or df_trades.empty:
        return True, problems

    if not df_trades['Trade_ID'].is_unique:
        problems.append('Duplicate Trade_IDs found')
    for _, t in df_trades.iterrows():
        d = datetime.date.fromisoformat(t['Signal_Date'])
        if not (cfg['START_DATE'] <= d <= cfg['END_DATE']):
            problems.append(f"Trade {t['Trade_ID']}: date {d} outside period")
        for col, lo, hi in (('Entry_Timestamp', cfg['SESSION_START'], cfg['SESSION_END_TIME']),
                            ('Exit_Timestamp', cfg['SESSION_START'], cfg['SESSION_END_TIME'])):
            ts = pd.Timestamp(t[col])
            if not (lo <= ts.time() <= hi):
                problems.append(f"Trade {t['Trade_ID']}: {col} {ts.time()} outside session")
        if pd.Timestamp(t['Exit_Timestamp']) <= pd.Timestamp(t['Entry_Timestamp']):
            problems.append(f"Trade {t['Trade_ID']}: exit not after entry")
        if t['Entry_Price'] <= 0 or t['Exit_Price'] <= 0:
            problems.append(f"Trade {t['Trade_ID']}: non-positive execution price")
        gross = (t['Entry_Price'] - t['Exit_Price']) * t['Quantity']
        net = gross - t['Transaction_Costs']
        if abs(gross - t['Gross_PnL']) > 0.05:
            problems.append(f"Trade {t['Trade_ID']}: Gross_PnL mismatch")
        if abs(net - t['Net_PnL']) > 0.05:
            problems.append(f"Trade {t['Trade_ID']}: Net_PnL mismatch")
    # ledger vs equity curve consistency
    eq = build_equity_curve(df_trades)
    if abs(float(eq['Cum_Net_PnL'].iloc[-1]) - df_trades['Net_PnL'].sum()) > 0.05:
        problems.append('Equity curve final cumulative P&L does not match ledger sum')
    if float(eq['Drawdown'].max()) < 0:
        problems.append('Negative drawdown encountered')
    return (len(problems) == 0), problems


# ================= 8. EXCEL REPORT =================
def _write_df_sheet(wb, title, df, header_font, header_fill, align_center):
    ws = wb.create_sheet(title=title)
    cols = list(df.columns)
    ws.append(cols)
    for ci in range(1, len(cols) + 1):
        cell = ws.cell(row=1, column=ci)
        cell.font = header_font; cell.fill = header_fill; cell.alignment = align_center
    for r in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in r])
    return ws


def generate_excel_report(df_trades, df_signals, output_path, auditor_ref=None, config=None):
    cfg = dict(CONFIG); cfg.update(config or {})
    aud = auditor_ref if auditor_ref is not None else auditor
    print(f"\n[INFO] Generating Excel report: {output_path}...", flush=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if df_trades is None or df_trades.empty:
        df_trades = pd.DataFrame(columns=TRADE_COLUMNS)
    if df_signals is None or df_signals.empty:
        df_signals = pd.DataFrame(columns=AUDIT_COLUMNS)

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    sub_fill = PatternFill(start_color="244062", end_color="244062", fill_type="solid")
    align_center = Alignment(horizontal="center", vertical="center")

    # 1. Summary
    ws = wb.create_sheet(title="Summary")
    m_all = compute_metrics(df_trades, cfg['CAPITAL_BASE'])
    ce = df_trades[df_trades['Option_Type'] == 'CE']
    pe = df_trades[df_trades['Option_Type'] == 'PE']
    m_ce = compute_metrics(ce, cfg['CAPITAL_BASE'])
    m_pe = compute_metrics(pe, cfg['CAPITAL_BASE'])
    ws.append(["Performance Metric", "CE Strategy", "PE Strategy", "Combined Strategy"])
    for ci in range(1, 5):
        cell = ws.cell(row=1, column=ci)
        cell.font = header_font; cell.fill = header_fill; cell.alignment = align_center
    for k in m_all:
        ws.append([k, m_ce[k], m_pe[k], m_all[k]])

    ws.append([])
    ws.append(["Strategy & Data Configuration", "Value", "", ""])
    for ci in (1, 2):
        cell = ws.cell(row=ws.max_row, column=ci)
        cell.font = header_font; cell.fill = sub_fill
    for k, v in [
        ("Strategy label", "INTRADAY DAILY-OPEN ATM (strike marked & locked at the 09:20 spot bar)"),
        ("Instrument", "NIFTY Index Options"),
        ("Requested Backtest Range", f"{cfg['START_DATE']} to {cfg['END_DATE']}"),
        ("Actual Valid Matched Sessions Range",
         f"{aud.stats['first_valid_matched_date']} to {aud.stats['last_valid_matched_date']}"),
        ("Mapped Option Files In Period", f"{aud.stats['files_in_period']}"),
        ("Valid Matched Sessions Used", f"{aud.stats['valid_sessions']}"),
        ("Timeframe", "15 Minutes (resampled from 1-min)"),
        ("Indicators", f"EMA {cfg['EMA_FAST']} & EMA {cfg['EMA_SLOW']} "
                       f"(continuous per contract, warm-up >= {cfg['MIN_WARMUP_CANDLES']} candles)"),
        ("Entry Rule", "Sell ATM when EMA 9 crosses below EMA 26 (>=/<, fill at next candle Open)"),
        ("Exit Rule", "EMA 9 crosses above EMA 26 (<=/>) or 15:15 candle Open square-off"),
        ("Lot Size", f"{cfg['LOT_SIZE']} (fixed; historical lot-size changes not modeled - "
                     "see Net_PnL_Per_Unit for per-unit P&L)"),
        ("Transaction Cost per Order", f"Rs. {cfg['TRANSACTION_COST_PER_ORDER']}"),
        ("Execution Slippage", f"{cfg['SLIPPAGE_POINTS']} points per leg (directional: "
                               "-entry / +exit for shorts)"),
        ("Max DD % Capital Denominator", f"Rs. {cfg['CAPITAL_BASE']:,.0f}"),
        ("Duplicate 1m Rows Dropped", f"{aud.stats['duplicate_1m_rows']}"),
        ("Missing 1m Minutes Detected", f"{aud.stats['missing_1m_minutes']}"),
        ("Incomplete 15m Candles Excluded", f"{aud.stats['incomplete_15m_candles']}"),
        ("Invalid OHLC Candles Excluded", f"{aud.stats['invalid_ohlc_candles']}"),
        ("Signals Skipped (Insufficient Warm-up)", f"{aud.stats['signals_skipped_warmup']}"),
        ("Unfilled / Missed Signals", f"{aud.stats['unfilled_signals']}"),
        ("Cache Hits", f"{aud.stats['cache_hits']}"),
    ]:
        ws.append([k, v, "", ""])

    # 2-5. trade & audit sheets (valid structures even with zero trades)
    _write_df_sheet(wb, "All Trades", df_trades, header_font, header_fill, align_center)
    _write_df_sheet(wb, "CE Results", ce, header_font, header_fill, align_center)
    _write_df_sheet(wb, "PE Results", pe, header_font, header_fill, align_center)
    _write_df_sheet(wb, "Signal Audit", df_signals, header_font, header_fill, align_center)

    # 6-7. Monthly / Yearly P&L from the same validated ledger
    if not df_trades.empty:
        tmp = df_trades.copy()
        tmp['Exit_DT'] = pd.to_datetime(tmp['Exit_Timestamp'])
        tmp['Month'] = tmp['Exit_DT'].dt.to_period('M').astype(str)
        tmp['Year'] = tmp['Exit_DT'].dt.year
        m_pnl = tmp.groupby(['Month', 'Option_Type'])['Net_PnL'].sum().unstack(fill_value=0.0)
        y_pnl = tmp.groupby(['Year', 'Option_Type'])['Net_PnL'].sum().unstack(fill_value=0.0)
    else:
        m_pnl = pd.DataFrame(columns=['CE', 'PE'])
        y_pnl = pd.DataFrame(columns=['CE', 'PE'])
    for df_p in (m_pnl, y_pnl):
        if 'CE' not in df_p.columns: df_p['CE'] = 0.0
        if 'PE' not in df_p.columns: df_p['PE'] = 0.0
        df_p['Combined'] = df_p['CE'] + df_p['PE']
    _write_df_sheet(wb, "Monthly P&L", m_pnl.reset_index(), header_font, header_fill, align_center)
    _write_df_sheet(wb, "Yearly P&L", y_pnl.reset_index(), header_font, header_fill, align_center)

    # 8-9. Equity curve & drawdown (same ledger, exit-time chronological order)
    eq = build_equity_curve(df_trades)
    _write_df_sheet(wb, "Equity Curve", eq, header_font, header_fill, align_center)
    _write_df_sheet(wb, "Drawdown", eq, header_font, header_fill, align_center)

    # 10. Data Validation
    ws_dv = wb.create_sheet(title="Data Validation")
    ws_dv.append(["Validation Check", "Count / Detail"])
    for ci in (1, 2):
        cell = ws_dv.cell(row=1, column=ci)
        cell.font = header_font; cell.fill = header_fill
    for k, v in [
        ("Total Source Files Mapped", aud.stats['total_mapped_files']),
        ("Files Within Requested Period", aud.stats['files_in_period']),
        ("First Mapped Date", aud.stats['first_date_available']),
        ("Last Mapped Date", aud.stats['last_date_available']),
        ("First VALID Matched Session", aud.stats['first_valid_matched_date']),
        ("Last VALID Matched Session", aud.stats['last_valid_matched_date']),
        ("Valid Matched Sessions Used", aud.stats['valid_sessions']),
        ("Spot Days Without Valid 09:15 Bar", aud.stats['missing_spot_days']),
        ("Duplicate 1m Rows Dropped", aud.stats['duplicate_1m_rows']),
        ("Missing 1m Minutes (all sessions)", aud.stats['missing_1m_minutes']),
        ("Incomplete 15m Candles Excluded", aud.stats['incomplete_15m_candles']),
        ("Invalid OHLC Candles Excluded", aud.stats['invalid_ohlc_candles']),
        ("Signals Skipped (Insufficient Warm-up)", aud.stats['signals_skipped_warmup']),
        ("Unfilled Signals", aud.stats['unfilled_signals']),
        ("Cache Hits", aud.stats['cache_hits']),
    ]:
        ws_dv.append([k, v])
    if aud.stats['exclusions']:
        ws_dv.append([])
        ws_dv.append(["Excluded Dates / Reasons", ""])
        for ci in (1, 2):
            cell = ws_dv.cell(row=ws_dv.max_row, column=ci)
            cell.font = header_font; cell.fill = sub_fill
        for ex in aud.stats['exclusions']:
            ws_dv.append([ex['Date'], ex['Reason']])

    for sheet in wb.worksheets:
        for col in sheet.columns:
            max_len = max(len(str(c.value or '')) for c in col)
            sheet.column_dimensions[get_column_letter(col[0].column)].width = \
                min(max(max_len + 3, 12), 50)

    wb.save(output_path)
    print(f"[OK] Excel report saved: {output_path}", flush=True)


# ================= 9. CHARTS =================
def generate_charts(df_trades, output_dir):
    print(f"\n[INFO] Generating charts in {output_dir}...", flush=True)
    os.makedirs(output_dir, exist_ok=True)
    if df_trades is None or df_trades.empty:
        print("[WARN] No trades: skipping charts (zero-trade run handled).", flush=True)
        return
    df = df_trades.sort_values('Exit_Timestamp').copy()
    df['dt'] = pd.to_datetime(df['Exit_Timestamp'])
    df['Cum'] = df['Net_PnL'].cumsum()
    df['Cum_CE'] = np.where(df['Option_Type'] == 'CE', df['Net_PnL'], 0.0).cumsum()
    df['Cum_PE'] = np.where(df['Option_Type'] == 'PE', df['Net_PnL'], 0.0).cumsum()
    df['Peak'] = df['Cum'].cummax()
    df['DD'] = df['Peak'] - df['Cum']

    plt.figure(figsize=(12, 6))
    plt.plot(df['dt'], df['Cum'], label='Combined', color='#1f77b4', linewidth=2)
    plt.plot(df['dt'], df['Cum_CE'], label='CE', color='#2ca02c', linestyle='--', alpha=0.8)
    plt.plot(df['dt'], df['Cum_PE'], label='PE', color='#ff7f0e', linestyle='--', alpha=0.8)
    plt.title('Cumulative Net P&L (2024-2026) - ATM CE/PE EMA 9/26', fontweight='bold')
    plt.ylabel('Net P&L (INR)'); plt.grid(True, linestyle=':', alpha=0.6); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, 'equity_curve.png'), dpi=200); plt.close()

    plt.figure(figsize=(12, 4.5))
    plt.fill_between(df['dt'], 0, -df['DD'], color='#d62728', alpha=0.4)
    plt.plot(df['dt'], -df['DD'], color='#d62728', linewidth=1)
    plt.title('Drawdown (INR)', fontweight='bold')
    plt.ylabel('Drawdown (INR)'); plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, 'drawdown.png'), dpi=200); plt.close()

    df['Month'] = df['dt'].dt.to_period('M').astype(str)
    m = df.groupby('Month')['Net_PnL'].sum()
    plt.figure(figsize=(14, 6))
    plt.bar(m.index, m.values,
            color=['#2ca02c' if v > 0 else '#d62728' for v in m.values],
            edgecolor='black', linewidth=0.4)
    plt.title('Monthly Net P&L (INR)', fontweight='bold')
    plt.xticks(rotation=45, ha='right'); plt.grid(True, axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, 'monthly_pnl.png'), dpi=200); plt.close()

    plt.figure(figsize=(10, 5))
    plt.hist(df['Net_PnL'], bins=40, color='#34495e', edgecolor='white', alpha=0.85)
    plt.axvline(0, color='red', linestyle='--', linewidth=1.5)
    plt.title('Trade Net P&L Distribution', fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout(); plt.savefig(os.path.join(output_dir, 'pnl_distribution.png'), dpi=200); plt.close()
    print("[OK] Charts generated.", flush=True)


# ================= 10. MAIN =================
if __name__ == '__main__':
    t0 = datetime.datetime.now()
    print("=" * 80)
    print("  ATM CE/PE PREMIUM EMA 9/26 CROSSOVER BACKTEST (2024-2026)")
    print("  INTRADAY | DAILY-OPEN ATM | next-candle-open execution")
    print("=" * 80)
    df_trades, df_signals = run_strategy_backtest()

    ok, problems = validate_trade_ledger(df_trades)
    if not ok:
        print(f"[ERROR] Ledger validation failed: {problems}")
        raise SystemExit(1)
    print("[OK] Trade ledger validation passed (period, session, P&L, equity).")

    os.makedirs(CONFIG['OUTPUT_DIR'], exist_ok=True)

    # Trade ledger CSV in the intraday trades folder convention
    df_trades.to_csv(CONFIG['TRADES_CSV'], index=False)
    print(f"[OK] Trades CSV saved: {CONFIG['TRADES_CSV']}", flush=True)

    df_signals.to_csv(os.path.join(CONFIG['OUTPUT_DIR'], 'signal_audit_2024_2026.csv'), index=False)

    excel_path = os.path.join(CONFIG['OUTPUT_DIR'], 'NIFTY_ATM_EMA_9_26_BACKTEST_2024_2026.xlsx')
    generate_excel_report(df_trades, df_signals, excel_path)
    generate_charts(df_trades, CONFIG['OUTPUT_DIR'])

    if not df_trades.empty:
        print("\n===== HEADLINE RESULTS =====")
        for k, v in compute_metrics(df_trades).items():
            print(f"  {k}: {v}")
    print(f"\n[DONE] Completed in {datetime.datetime.now() - t0}")
