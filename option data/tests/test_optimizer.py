"""
Acceptance tests for ema_tf_tpsl_optimizer.py.

All tests are synthetic/in-memory; no real dataset is read inside pytest.
"""
import datetime
import os
import sys
from datetime import time, timedelta

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ema_tf_tpsl_optimizer as opt
from ema_tf_tpsl_optimizer import (
    OPT_CONFIG, N_COMBINATIONS, REASON_LABELS, _R_TP, _R_SL, _R_EMA, _R_SQ,
    resample_to_timeframe, prep_timeframe, precompute_exits, simulate_leg,
    merge_legs, compute_combo_metrics, build_rankings, run_timeframe,
    get_daily_1m_atm,
)
from atm_ema_crossover_backtest import CONFIG as BASE_CONFIG


def make_day_1m(date_obj, leg, ticker, price_path, strike=22000,
                expiry='05JAN24'):
    """Build a validated 1-minute frame. price_path: 375 closes (session
    minutes 09:15..15:29); Open = previous close, High/Low = +/-0.5."""
    n = 375
    closes = np.asarray(price_path, dtype=float)
    assert len(closes) == n
    opens = np.concatenate([[closes[0]], closes[:-1]])
    base = pd.Timestamp(date_obj) + timedelta(hours=9, minutes=15)
    return pd.DataFrame({
        'Ticker': ticker, 'Option_Type': leg,
        'min_dt': [base + timedelta(minutes=i) for i in range(n)],
        'Open': opens, 'High': np.maximum(opens, closes) + 0.5,
        'Low': np.minimum(opens, closes) - 0.5,
        'Close': closes, 'Strike': strike, 'Expiry': expiry,
    })


def flat_then(changes):
    """Flat at 100, apply {minute: new_level} steps held afterwards."""
    v = np.full(375, 100.0)
    for m, lvl in sorted(changes.items()):
        v[m:] = lvl
    return v


def _cfg(**over):
    cfg = dict(OPT_CONFIG)
    cfg.update(over)
    return cfg


def entry_event(date_obj, entry_min, E=100.0, hi=None, lo=None, op=None):
    hi = np.full(375, 50.0) if hi is None else hi
    lo = np.full(375, 200.0) if lo is None else lo
    op = np.full(375, 100.0) if op is None else op
    return {'Date': date_obj, 'Leg': 'CE', 'Ticker': 'T', 'Strike': 22000,
            'Expiry': 'X', 'Signal_Time': None, 'Entry_Time': None,
            'entry_loc': entry_min, 'entry_price': E,
            'raw_entry_open': E, 'hi': hi, 'lo': lo, 'op': op,
            'sq_loc': 360, 'cross_exits': {}}


# ---------- grid completeness ----------
def test_grid_sizes_and_combination_count():
    assert len(OPT_CONFIG['TIMEFRAMES']) == 30
    assert OPT_CONFIG['TIMEFRAMES'] == list(range(1, 31))
    assert len(OPT_CONFIG['TP_PCT_VALUES']) == 16
    assert len(OPT_CONFIG['SL_PCT_VALUES']) == 16
    assert set(OPT_CONFIG['TP_PCT_VALUES']) == set(range(5, 81, 5))
    assert N_COMBINATIONS == 30 * 16 * 16 == 7680


# ---------- TP/SL price math ----------
def test_tpsl_levels_from_executed_entry_100():
    E = 100.0
    for tp in OPT_CONFIG['TP_PCT_VALUES']:
        assert E * (1 - tp / 100.0) == pytest.approx(100.0 - tp), tp
    for sl in OPT_CONFIG['SL_PCT_VALUES']:
        assert E * (1 + sl / 100.0) == pytest.approx(100.0 + sl), sl
    # spec example: E=100, TP 20% -> 80; SL 18% -> 118
    assert E * 0.80 == 80.0 and E * 1.18 == 118.0


# ---------- pre-entry monitoring prohibition ----------
def test_tpsl_never_uses_candles_before_entry():
    d = datetime.date(2024, 1, 2)
    hi = np.full(375, 100.0)
    lo = np.full(375, 100.0)
    op = np.full(375, 100.0)
    hi[10] = 500.0   # would hit EVERY SL level - but BEFORE entry
    lo[10] = 1.0     # would hit EVERY TP level - but BEFORE entry
    e = entry_event(d, entry_min=300, E=100.0, hi=hi, lo=lo, op=op)
    loc, px, rs, amb = precompute_exits([e], _cfg())
    assert (rs[0] == _R_SQ).all()
    assert (loc[0] == 360).all()


# ---------- ambiguity rule ----------
def test_same_bar_tp_sl_touch_uses_sl_first_and_is_flagged():
    d = datetime.date(2024, 1, 2)
    hi = np.full(375, 100.0)
    lo = np.full(375, 100.0)
    op = np.full(375, 100.0)
    m = 310
    hi[m] = 130.0
    lo[m] = 60.0     # same bar touches both -> ambiguous
    e = entry_event(d, entry_min=300, E=100.0, hi=hi, lo=lo, op=op)
    loc, px, rs, amb = precompute_exits([e], _cfg())
    both = amb[0]
    assert both.any()
    assert (rs[0][both] == _R_SL).all()
    assert (loc[0][both] == m).all()


# ---------- gap rule ----------
def test_gap_through_sl_fills_at_bar_open():
    d = datetime.date(2024, 1, 2)
    hi = np.full(375, 100.0)
    lo = np.full(375, 100.0)
    op = np.full(375, 100.0)
    m = 320
    op[m] = 140.0    # bar OPENS above the SL level -> gap through
    hi[m] = 141.0
    e = entry_event(d, entry_min=300, E=100.0, hi=hi, lo=lo, op=op)
    cfg = _cfg()
    loc, px, rs, amb = precompute_exits([e], cfg)
    sl5 = cfg['SL_PCT_VALUES'].index(5)
    tp80 = cfg['TP_PCT_VALUES'].index(80)   # TP level 20 -> not touched
    ci = sl5 * 16 + tp80
    assert rs[0, ci] == _R_SL
    assert px[0, ci] == pytest.approx(140.0 + cfg['SLIPPAGE_POINTS'], abs=1e-9)


# ---------- square-off ----------
def test_forced_squareoff_bounds_all_exits():
    d = datetime.date(2024, 1, 2)
    # small dip then flat: guarantees one bearish cross (equality rule),
    # after which premium stays calm so TP/SL are not touched
    closes = flat_then({16: 99.0, 40: 100.0})
    ce = make_day_1m(d, 'CE', 'TCE', closes)
    pe = make_day_1m(d, 'PE', 'TPE', closes.copy())
    days = {d: pd.concat([ce, pe], ignore_index=True)}
    cfg = _cfg(MIN_WARMUP_CANDLES=0)
    entries = prep_timeframe(days, 15, cfg)
    assert len(entries) > 0
    loc, px, rs, amb = precompute_exits(entries, cfg)
    assert (loc <= 360).all(), "no exit may occur after the 15:15 square-off"
    assert set(np.unique(rs)) <= {_R_TP, _R_SL, _R_EMA, _R_SQ}


def test_squareoff_wins_at_same_timestamp():
    d = datetime.date(2024, 1, 2)
    hi = np.full(375, 100.0)
    lo = np.full(375, 100.0)
    op = np.full(375, 100.0)
    hi[360] = 500.0  # SL touched exactly AT the 15:15 bar
    e = entry_event(d, entry_min=300, E=100.0, hi=hi, lo=lo, op=op)
    loc, px, rs, amb = precompute_exits([e], _cfg())
    assert (rs[0] == _R_SQ).all()
    assert (loc[0] == 360).all()


# ---------- entry cutoff ----------
def test_signal_at_entry_cutoff_cannot_produce_late_entry():
    d = datetime.date(2024, 1, 2)
    closes = flat_then({6: 120.0})
    ce = make_day_1m(d, 'CE', 'TCE', closes)
    pe = make_day_1m(d, 'PE', 'TPE', closes.copy())
    days = {d: pd.concat([ce, pe], ignore_index=True)}
    cfg = _cfg(MIN_WARMUP_CANDLES=0, ENTRY_SIGNAL_CUTOFF=time(9, 30))
    entries = prep_timeframe(days, 1, cfg)
    for e in entries:
        assert e['Signal_Time'].time() < time(9, 30)


# ---------- strict complete candles ----------
def test_strict_candles_reject_partial_buckets():
    d = datetime.date(2024, 1, 2)
    df = make_day_1m(d, 'CE', 'T', np.full(375, 100.0))
    df = df.drop(df.index[[40, 41, 42, 43, 44]]).reset_index(drop=True)
    cfg = _cfg()
    candles = resample_to_timeframe(df, d, 15, cfg)
    times = set(candles['Candle_Start'].dt.time)
    assert time(9, 45) not in times, "incomplete 09:45 candle must be rejected"
    assert time(9, 15) in times and time(9, 30) in times
    candles1 = resample_to_timeframe(df, d, 1, cfg)
    assert len(candles1) == 370


def test_timeframes_not_dividing_session_drop_partial_tail():
    d = datetime.date(2024, 1, 2)
    df = make_day_1m(d, 'CE', 'T', np.full(375, 100.0))
    cfg = _cfg()
    c16 = resample_to_timeframe(df, d, 16, cfg)
    assert len(c16) == 23   # 375 = 23*16 + 7, partial tail dropped
    c15 = resample_to_timeframe(df, d, 15, cfg)
    assert len(c15) == 25
    assert c15['Candle_Start'].iloc[0].time() == time(9, 15)
    assert c15['Candle_Start'].iloc[1].time() == time(9, 30)


# ---------- signal timing per timeframe ----------
def test_signal_confirmed_at_close_and_filled_at_next_open_tf30():
    d = datetime.date(2024, 1, 2)
    closes = flat_then({90: 80.0, 91: 60.0, 92: 40.0})
    ce = make_day_1m(d, 'CE', 'TCE', closes)
    pe = make_day_1m(d, 'PE', 'TPE', np.full(375, 200.0))
    days = {d: pd.concat([ce, pe], ignore_index=True)}
    cfg = _cfg(MIN_WARMUP_CANDLES=0)
    entries = prep_timeframe(days, 30, cfg)
    assert len(entries) >= 1
    e = entries[0]
    # drop inside the 10:45 candle (minute 90 from 09:15) -> confirmed at its close (11:15),
    # executed at the NEXT candle's open (11:15, minute 120)
    assert e['Signal_Time'] == pd.Timestamp(d) + timedelta(hours=10, minutes=45)
    assert e['Entry_Time'] == pd.Timestamp(d) + timedelta(hours=11, minutes=15)
    assert e['entry_loc'] == 120


# ---------- reconciliation ----------
def test_every_trade_pnl_reconciles_and_single_exit():
    days = {}
    for i, d in enumerate((datetime.date(2024, 1, 2),
                           datetime.date(2024, 1, 3),
                           datetime.date(2024, 1, 4))):
        c = flat_then({100 + i: 85.0, 200 + i: 130.0, 250: 95.0})
        ce = make_day_1m(d, 'CE', f'T{i}CE', c)
        pe = make_day_1m(d, 'PE', f'T{i}PE', np.full(375, 200.0) + i)
        days[d] = pd.concat([ce, pe], ignore_index=True)
    cfg = _cfg(MIN_WARMUP_CANDLES=0)
    dates = sorted(days)
    day_index = {d: i for i, d in enumerate(dates)}
    entries = prep_timeframe(days, 15, cfg)
    assert entries
    loc, px, rs, amb = precompute_exits(entries, cfg)
    n_combos = loc.shape[1]
    for leg in ('CE', 'PE'):
        sims = simulate_leg(entries, leg, loc, px, rs, amb, day_index,
                            n_combos)
        for ci in range(0, n_combos, 37):
            tr = sims[ci]
            gross, net = opt.trades_arrays_to_pnl(tr, cfg)
            assert len(tr['eprice']) == len(tr['xprice']) == len(gross)
            for i in range(len(gross)):
                assert gross[i] == pytest.approx(
                    (tr['eprice'][i] - tr['xprice'][i]) * cfg['LOT_SIZE'],
                    abs=1e-6)
            assert len(tr['reason']) == len(tr['eprice'])  # one exit each


# ---------- cache ----------
def test_1m_cache_accept_and_reject(tmp_path):
    csv_path = tmp_path / 'opts.csv'
    rows = ['Ticker,Date,Time,Open,High,Low,Close,Volume,Open Interest']
    base = datetime.datetime(2024, 1, 2, 9, 15)
    for i in range(375):
        t = (base + timedelta(minutes=i)).strftime('%H:%M:%S')
        for tick in ('NIFTY04JAN2422000CE.NFO', 'NIFTY04JAN2422000PE.NFO'):
            rows.append(f'{tick},02/01/2024,{t},100,100.5,99.5,100,10,0')
    csv_path.write_text('\n'.join(rows))
    cache = str(tmp_path / 'cache')
    cfg = _cfg(OPT_CACHE_DIR=cache)
    d = datetime.date(2024, 1, 2)
    df1 = get_daily_1m_atm(d, 22000.0, str(csv_path), cache, cfg)
    assert df1 is not None and len(df1) == 750
    df2 = get_daily_1m_atm(d, 22000.0, str(csv_path), cache, cfg)
    a = df1.reset_index(drop=True).astype({'min_dt': str})
    b = df2.reset_index(drop=True).astype({'min_dt': str})
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    df3 = get_daily_1m_atm(d, 22090.0, str(csv_path), cache, cfg)
    assert df3 is None  # different strike -> stale cache NOT accepted
    cfg2 = _cfg(OPT_CACHE_DIR=cache, SLIPPAGE_POINTS=0.9)
    df4 = get_daily_1m_atm(d, 22000.0, str(csv_path), cache, cfg2)
    assert df4 is not None and len(df4) == 750  # config change recomputes


# ---------- determinism ----------
def test_determinism_across_runs():
    d = datetime.date(2024, 1, 2)
    c = flat_then({100: 85.0, 200: 130.0})
    days = {d: pd.concat([make_day_1m(d, 'CE', 'TCE', c),
                          make_day_1m(d, 'PE', 'TPE', np.full(375, 200.0))],
                         ignore_index=True)}
    cfg = _cfg(MIN_WARMUP_CANDLES=0)
    dates = sorted(days)
    day_index = {d: i for i, d in enumerate(dates)}
    r1, n1 = run_timeframe(days, 15, cfg, dates, day_index, (1, 2))
    r2, n2 = run_timeframe(days, 15, cfg, dates, day_index, (1, 2))
    assert n1 is None and n2 is None and r1 and r2
    a = pd.DataFrame(r1).sort_values(['TP_PCT', 'SL_PCT', 'Option_Type'])
    b = pd.DataFrame(r2).sort_values(['TP_PCT', 'SL_PCT', 'Option_Type'])
    pd.testing.assert_frame_equal(a.reset_index(drop=True),
                                  b.reset_index(drop=True))


# ---------- rankings ----------
def test_rankings_filters_and_segments():
    base = datetime.date(2024, 1, 2)
    rows = []
    for tf in (5, 15):
        for tp in (20, 40):
            for sl in (20, 40):
                rows.append({
                    'Timeframe': tf, 'TP_PCT': tp, 'SL_PCT': sl,
                    'Option_Type': 'COMBINED', 'Trades': 200,
                    'Net PnL': 10000.0 if (tf, tp) == (15, 20) else -500,
                    'Profit Factor': 1.3 if tf == 15 else 0.9,
                    'Win Rate': 55.0, 'Max DD %': 5.0,
                    'Positive Years': 3, 'Profitable Months %': 60.0,
                    'Discovery Net': 5000, 'Validation Net': 3000,
                    'Holdout Net': 2000,
                    'Discovery PF': 1.4, 'Validation PF': 1.3,
                    'Holdout PF': 1.2,
                })
    rankings, note = build_rankings(pd.DataFrame(rows),
                                    _cfg(MIN_TRADES=100,
                                         MIN_PROFIT_FACTOR=1.1))
    assert note is None
    f = rankings['filtered']
    assert not f.empty
    assert set(f['Timeframe']) == {15}
    top_b = rankings['B_net_pnl'].iloc[0]
    assert (top_b['Timeframe'], top_b['TP_PCT']) == (15, 20)


def test_rankings_report_empty_honestly():
    rows = [{'Timeframe': 5, 'TP_PCT': 20, 'SL_PCT': 20,
             'Option_Type': 'COMBINED', 'Trades': 2, 'Net PnL': -1,
             'Profit Factor': 0.5, 'Win Rate': 40.0, 'Max DD %': 50,
             'Positive Years': 0, 'Profitable Months %': 10.0}]
    rankings, note = build_rankings(pd.DataFrame(rows), _cfg())
    assert isinstance(note, str) and 'NO combinations' in note
