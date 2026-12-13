"""
Acceptance tests for atm_ema_crossover_backtest.py (compliance suite).

Unit tests use synthetic in-memory data injected via `spot_map` / `files_map`
and a fake candle provider — no real dataset is read inside pytest.
"""
import datetime
import os
import sys
from datetime import time, timedelta

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import atm_ema_crossover_backtest as eng
from atm_ema_crossover_backtest import (
    CONFIG, DataQualityAuditor, TRADE_COLUMNS, AUDIT_COLUMNS,
    _build_ema_columns, _resample_contract_1m_to_15m, _select_atm_candidates,
    build_equity_curve, compute_metrics, generate_excel_report, generate_charts,
    validate_trade_ledger, get_daily_15m_atm_candles,
)


# ---------- helpers ----------
def make_candles_day(date_obj, opt_type, ticker, closes, opens=None,
                     strike=22000, expiry='05JAN24'):
    base = pd.Timestamp(date_obj) + timedelta(hours=9, minutes=15)
    starts = [base + timedelta(minutes=15) * i for i in range(len(closes))]
    if opens is None:
        opens = [closes[0]] + closes[:-1]
    return pd.DataFrame({
        'Candle_Start': starts,
        'Open': opens, 'High': np.maximum(opens, closes) + 1,
        'Low': np.minimum(opens, closes) - 1, 'Close': closes,
        'Volume': 1000, 'Ticker': ticker, 'Option_Type': opt_type,
        'Strike': strike, 'Expiry': expiry,
        'Data_Quality_Warning': 'None',
    })


class FakeCandleProvider:
    def __init__(self, mapping):
        self.mapping = mapping

    def __call__(self, date_obj, spot_price, csv_path, cache_dir,
                 auditor_ref=None, config=None):
        frames = []
        for key in ((date_obj, 'CE'), (date_obj, 'PE')):
            df = self.mapping.get(key)
            if df is not None:
                frames.append(df)
        if not frames:
            return None
        return pd.concat(frames, ignore_index=True)


def run_fake(days_candles, start=datetime.date(2024, 1, 2), extra_days=0,
             cfg_overrides=None):
    """Run the engine on synthetic per-day candle frames.
    cfg_overrides: dict merged into CONFIG for the run. Tests of execution
    mechanics disable the warm-up gate (MIN_WARMUP_CANDLES=0); the gate
    itself is tested separately with the default config."""
    aud = DataQualityAuditor()
    spot_map, files_map, provider_map = {}, {}, {}
    for day in days_candles:
        d = start
        while d.weekday() >= 5:
            d += timedelta(days=1)
        start = d + timedelta(days=1)
        spot_map[d] = 22000.0
        files_map[d] = f'/fake/GFDLNFO_OPTIONS_{d.strftime("%d%m%Y")}.csv'
        if day.get('CE') is not None:
            provider_map[(d, 'CE')] = day['CE']
        if day.get('PE') is not None:
            provider_map[(d, 'PE')] = day['PE']
    for _ in range(extra_days):
        d = max(spot_map) + timedelta(days=1)
        while d.weekday() >= 5:
            d += timedelta(days=1)
        spot_map[d] = 22000.0
        files_map[d] = f'/fake/GFDLNFO_OPTIONS_{d.strftime("%d%m%Y")}.csv'
    cfg = {'MIN_WARMUP_CANDLES': 0}
    if cfg_overrides:
        cfg.update(cfg_overrides)
    orig = eng.get_daily_15m_atm_candles
    eng.get_daily_15m_atm_candles = FakeCandleProvider(provider_map)
    try:
        trades, signals = eng.run_strategy_backtest(
            config=cfg, auditor_ref=aud, spot_map=spot_map, files_map=files_map)
    finally:
        eng.get_daily_15m_atm_candles = orig
    return trades, signals, aud


def closes_with_crossover(n_before=10, n_after=6, kind='bearish'):
    rng = np.linspace(100, 100.5, n_before).tolist()
    if kind == 'bearish':
        move = [98, 96, 94, 92, 90, 88, 86, 84, 82, 80][:n_after]
    else:
        move = [102, 104, 106, 108, 110, 112, 114, 116, 118, 120][:n_after]
    return rng + move


def session_end_closes():
    """25 candles (09:15..15:15): bearish cross at 10, drift down, no
    bullish cross -> survives to the 15:15 square-off."""
    return closes_with_crossover(10, 4, 'bearish') + [80 - 0.2 * i for i in range(11)]


# ---------- EMA continuity ----------
def test_ema_continuous_per_contract_and_resets_on_new_contract():
    today = closes_with_crossover()
    e1a, _ = _build_ema_columns(today, [], 9, 26)
    warmup = [100 + 0.1 * i for i in range(30)]
    e1b, _ = _build_ema_columns(today, warmup, 9, 26)
    assert not np.allclose(e1a, e1b), "warm-up history must change EMA values"
    e2, _ = _build_ema_columns(today, [], 9, 26)
    assert np.allclose(e2, e1a), "new contract initializes from own history only"


def test_ce_pe_independent_series():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover())
    pe = make_candles_day(day, 'PE', 'NIFTY04JAN2422000PE.NFO',
                          [200 + 0.5 * i for i in range(40)])  # rising, no cross
    trades, signals, _ = run_fake([{'CE': ce, 'PE': pe}])
    ce_exec = signals[(signals['Option_Type'] == 'CE') & (signals['Action_Taken'] == 'EXECUTED')]
    pe_entry = signals[(signals['Option_Type'] == 'PE') & (signals['Signal_Type'] == 'SELL_ENTRY')]
    assert len(ce_exec) > 0, "CE crossover should trade"
    assert len(pe_entry) == 0, "PE with no crossover must not trade"
    assert set(trades['Option_Type']) <= {'CE'}


# ---------- warm-up gate ----------
def test_warmup_gate_blocks_entries():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover())
    trades, signals, aud = run_fake([{'CE': ce, 'PE': None}],
                                    cfg_overrides={'MIN_WARMUP_CANDLES': 26})
    assert len(trades) == 0, "25 own candles < 26 warm-up: no entries allowed"
    assert (signals['Reason'] == 'INSUFFICIENT_WARMUP').any()
    assert aud.stats['signals_skipped_warmup'] > 0


def test_warmup_gate_uses_own_prior_history():
    """Same contract on two days: day 2 has 25 warm-up candles from day 1,
    so the gate passes and a trade is allowed."""
    d1, d2 = datetime.date(2024, 1, 2), datetime.date(2024, 1, 3)
    ce1 = make_candles_day(d1, 'CE', 'NIFTY04JAN2422000CE.NFO',
                           [100 + 0.1 * i for i in range(25)])
    ce2 = make_candles_day(d2, 'CE', 'NIFTY04JAN2422000CE.NFO',
                           session_end_closes())
    trades, signals, _ = run_fake([{'CE': ce1, 'PE': None},
                                   {'CE': ce2, 'PE': None}],
                                   cfg_overrides={'MIN_WARMUP_CANDLES': 26})
    assert len(trades) == 1, "day-2 trade allowed with 25-candle own history"
    assert (signals['Reason'] == 'INSUFFICIENT_WARMUP').sum() < len(signals)


# ---------- crossover equations ----------
def test_equality_preserved_in_crossover():
    """prev_EMA9 == prev_EMA26 with curr_EMA9 < curr_EMA26 must register a
    bearish cross (original strategy equations, equality kept)."""
    day = datetime.date(2024, 1, 2)
    closes = [100.0] * 3 + [90, 80, 70, 60, 50, 40, 30, 20]
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO', closes)
    trades, signals, _ = run_fake([{'CE': ce, 'PE': None}])
    entries = signals[signals['Signal_Type'] == 'SELL_ENTRY']
    # the EMA-start equality (ema9 == ema26 at candle 0, then a dip) is a
    # genuine cross under the original >=/< equation
    assert len(entries) > 0


# ---------- signal timing / fills ----------
def test_crossover_confirmed_on_closed_candle_and_fills_next_open():
    day = datetime.date(2024, 1, 2)
    closes = closes_with_crossover()
    opens = [c + 0.3 for c in closes]
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO', closes, opens)
    trades, signals, _ = run_fake([{'CE': ce, 'PE': None}])
    assert len(trades) == 1
    t = trades.iloc[0]
    sig = signals[signals['Signal_Type'] == 'SELL_ENTRY'].iloc[0]
    sig_start = pd.Timestamp(sig['Candle_Start'])
    entry_dt = pd.Timestamp(t['Entry_Timestamp'])
    assert pd.Timestamp(sig['Signal_Confirmed_At']) == sig_start + timedelta(minutes=15)
    assert entry_dt == sig_start + timedelta(minutes=15)
    expected_open = float(ce.loc[ce['Candle_Start'] == entry_dt, 'Open'].iloc[0])
    assert t['Entry_Price'] == pytest.approx(expected_open - CONFIG['SLIPPAGE_POINTS'], abs=1e-6)


def test_exit_fills_next_candle_open():
    day = datetime.date(2024, 1, 2)
    closes = closes_with_crossover(10, 4, 'bearish') + closes_with_crossover(0, 6, 'bullish')[-6:]
    opens = [c + 0.2 for c in closes]
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO', closes, opens)
    trades, signals, _ = run_fake([{'CE': ce, 'PE': None}])
    assert len(trades) >= 1
    t = trades.iloc[0]
    if t['Exit_Reason'] == 'EMA_BULLISH_CROSSOVER':
        exit_dt = pd.Timestamp(t['Exit_Timestamp'])
        expected = float(ce.loc[ce['Candle_Start'] == exit_dt, 'Open'].iloc[0])
        assert t['Exit_Price'] == pytest.approx(expected + CONFIG['SLIPPAGE_POINTS'], abs=1e-6)


def test_audit_records_raw_open_and_slippage_adjusted_separately():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover())
    trades, signals, _ = run_fake([{'CE': ce, 'PE': None}])
    sig = signals[(signals['Signal_Type'] == 'SELL_ENTRY') &
                  (signals['Action_Taken'] == 'EXECUTED')].iloc[0]
    raw_open = float(sig['Execution_Price'])
    adj = float(sig['Slippage_Adjusted_Price'])
    assert adj == pytest.approx(raw_open - CONFIG['SLIPPAGE_POINTS'], abs=1e-6)
    assert trades.iloc[0]['Entry_Price'] == pytest.approx(adj, abs=1e-6)


def test_no_execution_outside_session():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover())
    trades, signals, _ = run_fake([{'CE': ce, 'PE': None}])
    for _, t in trades.iterrows():
        assert time(9, 15) <= pd.Timestamp(t['Entry_Timestamp']).time() <= time(15, 15)
        assert time(9, 15) <= pd.Timestamp(t['Exit_Timestamp']).time() <= time(15, 15)


def test_trade_dates_within_backtest_period():
    day = datetime.date(2024, 6, 3)
    ce = make_candles_day(day, 'CE', 'NIFTY07JUN2424000CE.NFO',
                          closes_with_crossover())
    trades, _, _ = run_fake([{'CE': ce, 'PE': None}], start=day)
    for _, t in trades.iterrows():
        d = datetime.date.fromisoformat(t['Signal_Date'])
        assert CONFIG['START_DATE'] <= d <= CONFIG['END_DATE']


# ---------- square-off ----------
def test_session_end_squareoff_at_1515_open():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO', session_end_closes())
    trades, signals, _ = run_fake([{'CE': ce, 'PE': None}], extra_days=1)
    t = trades.iloc[0]
    assert t['Exit_Reason'] == 'SESSION_END'
    assert pd.Timestamp(t['Exit_Timestamp']).time() == time(15, 15)
    row = ce[ce['Candle_Start'].dt.time == time(15, 15)].iloc[0]
    assert t['Exit_Price'] == pytest.approx(row['Open'] + CONFIG['SLIPPAGE_POINTS'], abs=1e-6)


def test_backtest_end_reason_on_final_session():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO', session_end_closes())
    trades, _, _ = run_fake([{'CE': ce, 'PE': None}])
    assert (trades['Exit_Reason'] == 'BACKTEST_END').any()


def test_squareoff_priority_over_crossover_same_timestamp():
    """A bullish crossover at the 15:15 candle must NOT override the
    scheduled square-off; exit is at the 15:15 Open with SESSION_END."""
    day = datetime.date(2024, 1, 2)
    closes = (closes_with_crossover(10, 4, 'bearish')
              + [80, 79.5, 79, 78.5, 78, 77.5, 77, 76.5]
              + [95, 110, 125])
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO', closes)
    trades, signals, _ = run_fake([{'CE': ce, 'PE': None}], extra_days=1)
    assert len(trades) == 1
    t = trades.iloc[0]
    assert pd.Timestamp(t['Exit_Timestamp']).time() <= time(15, 15)
    assert t['Exit_Reason'] == 'SESSION_END'
    # forced close appears in BOTH ledger and signal audit
    sq = signals[signals['Signal_Type'] == 'SESSION_END_SQUAREOFF']
    assert len(sq) >= 1
    assert (sq['Action_Taken'] == 'EXECUTED').all()


def test_forced_close_recorded_in_ledger_and_audit():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO', session_end_closes())
    trades, signals, _ = run_fake([{'CE': ce, 'PE': None}], extra_days=1)
    sq = signals[signals['Signal_Type'] == 'SESSION_END_SQUAREOFF']
    assert len(sq) == 1
    assert len(trades) == 1
    assert sq.iloc[0]['Ticker'] == trades.iloc[0]['Ticker']


# ---------- leg isolation ----------
def test_ce_never_uses_pe_prices():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover(), strike=22000)
    pe = make_candles_day(day, 'PE', 'NIFTY04JAN2422000PE.NFO',
                          [200] * 40, strike=22000)
    trades, _, _ = run_fake([{'CE': ce, 'PE': pe}])
    for _, t in trades.iterrows():
        e = pd.Timestamp(t['Entry_Timestamp'])
        ce_row = ce[ce['Candle_Start'] == e].iloc[0]
        pe_row = pe[pe['Candle_Start'] == e].iloc[0]
        assert t['Entry_Price'] == pytest.approx(ce_row['Open'] - CONFIG['SLIPPAGE_POINTS'], abs=1e-6)
        assert abs(t['Entry_Price'] - (pe_row['Open'] - CONFIG['SLIPPAGE_POINTS'])) > 1.0


# ---------- ATM / expiry selection ----------
def _write_opts_csv(path, tickers):
    rows = ['Ticker,Date,Time,Open,High,Low,Close,Volume,Open Interest']
    for t in tickers:
        rows.append(f'{t},02/01/2024,09:15:00,100,101,99,100,10,0')
    path.write_text('\n'.join(rows))


def test_atm_selection_uses_only_current_day_spot(tmp_path):
    csv_path = tmp_path / 'opts.csv'
    _write_opts_csv(csv_path, [
        'NIFTY28DEC2322000CE.NFO', 'NIFTY28DEC2322000PE.NFO',
        'NIFTY04JAN2422000CE.NFO', 'NIFTY04JAN2422000PE.NFO',
        'NIFTY25JAN2422000CE.NFO', 'NIFTY25JAN2422000PE.NFO'])
    d = datetime.date(2024, 1, 2)
    cands = _select_atm_candidates(d, 22010.0, str(csv_path), CONFIG)
    assert cands is not None
    strike, expiry, ce, pe = cands[0]
    assert strike == 22000
    assert expiry == '04JAN24', "must pick nearest expiry on/after trading date"


def test_expiry_fallback_when_nearest_missing_a_leg(tmp_path):
    csv_path = tmp_path / 'opts.csv'
    # nearest expiry (04JAN24) has CE only -> must fall back to 25JAN24
    _write_opts_csv(csv_path, [
        'NIFTY04JAN2422000CE.NFO',
        'NIFTY25JAN2422000CE.NFO', 'NIFTY25JAN2422000PE.NFO'])
    d = datetime.date(2024, 1, 2)
    cands = _select_atm_candidates(d, 22000.0, str(csv_path), CONFIG)
    assert [c[1] for c in cands] == ['25JAN24']


def test_atm_selection_rejects_when_no_both_legs(tmp_path):
    csv_path = tmp_path / 'opts.csv'
    _write_opts_csv(csv_path, ['NIFTY04JAN2422000CE.NFO'])
    aud = DataQualityAuditor()
    cands = _select_atm_candidates(datetime.date(2024, 1, 2), 22000.0,
                                   str(csv_path), CONFIG)
    assert cands is None


# ---------- cache behaviour ----------
def _full_day_raw_csv(path, ce_ticker, pe_ticker, date_str='02/01/2024'):
    rows = ['Ticker,Date,Time,Open,High,Low,Close,Volume,Open Interest']
    base = datetime.datetime(2024, 1, 2, 9, 15)
    for i in range(375):  # 09:15..15:29 complete session
        t = (base + timedelta(minutes=i)).strftime('%H:%M:%S')
        for tick in (ce_ticker, pe_ticker):
            rows.append(f'{tick},{date_str},{t},100,101,99,100,10,0')
    path.write_text('\n'.join(rows))


def test_cache_reuse_replays_identical_validation_stats(tmp_path):
    csv_path = tmp_path / 'opts.csv'
    _full_day_raw_csv(csv_path, 'NIFTY04JAN2422000CE.NFO', 'NIFTY04JAN2422000PE.NFO')
    cache = str(tmp_path / 'cache')
    d = datetime.date(2024, 1, 2)

    aud1 = DataQualityAuditor()
    df1 = get_daily_15m_atm_candles(d, 22000.0, str(csv_path), cache,
                                    aud1, dict(CONFIG, MIN_MINUTES_PER_CANDLE=10))
    assert df1 is not None
    aud2 = DataQualityAuditor()
    df2 = get_daily_15m_atm_candles(d, 22000.0, str(csv_path), cache,
                                    aud2, dict(CONFIG, MIN_MINUTES_PER_CANDLE=10))
    assert df2 is not None
    assert aud2.stats['cache_hits'] == 1
    pd.testing.assert_frame_equal(df1, df2)
    # identical validation statistics on raw vs cached runs
    for k in ('duplicate_1m_rows', 'missing_1m_minutes',
              'incomplete_15m_candles', 'invalid_ohlc_candles', 'valid_sessions'):
        assert aud1.stats[k] == aud2.stats[k], k
    assert aud1.stats['valid_sessions'] == 1
    assert aud1.stats['first_valid_matched_date'] == str(d)
    assert aud1.stats['last_valid_matched_date'] == str(d)


def test_cache_invalidated_by_spot_or_config_change(tmp_path):
    csv_path = tmp_path / 'opts.csv'
    _full_day_raw_csv(csv_path, 'NIFTY04JAN2422000CE.NFO', 'NIFTY04JAN2422000PE.NFO')
    cache = str(tmp_path / 'cache')
    d = datetime.date(2024, 1, 2)
    aud = DataQualityAuditor()
    assert get_daily_15m_atm_candles(d, 22000.0, str(csv_path), cache, aud, CONFIG) is not None
    # different spot -> different strike -> no contracts at 150 -> None
    aud2 = DataQualityAuditor()
    out = get_daily_15m_atm_candles(d, 22090.0, str(csv_path), cache, aud2, CONFIG)
    # 22090 rounds to strike 22100 (22100? round(22090/50)=442 -> 22100) -> no contract
    assert out is None
    # config change invalidates: partial candles allowed -> config hash differs,
    # so the cached file is bypassed and stats accumulate again (cache miss)
    aud3 = DataQualityAuditor()
    out3 = get_daily_15m_atm_candles(d, 22000.0, str(csv_path), cache, aud3,
                                     dict(CONFIG, ALLOW_PARTIAL_CANDLES=True))
    assert out3 is not None
    assert aud3.stats['cache_hits'] == 0


# ---------- data validation ----------
def test_duplicate_and_incomplete_candle_detection():
    day = pd.Timestamp(datetime.date(2024, 1, 2))
    times = [day + timedelta(hours=9, minutes=15 + i) for i in range(35)]
    sub = pd.DataFrame({
        'Ticker': ['T'] * 36, 'min_dt': times + [times[0]],
        'Open': 100.0, 'High': 101.0, 'Low': 99.0, 'Close': 100.5, 'Volume': 10,
    })
    c15, q = _resample_contract_1m_to_15m(sub, datetime.date(2024, 1, 2), CONFIG)
    assert q['dup_rows'] == 1
    assert q['missing_minutes'] > 0
    assert q['incomplete_candles'] > 0
    assert c15 is None or (c15['Open'] > 0).all()


def test_incomplete_candles_rejected_by_default_kept_when_enabled():
    day = pd.Timestamp(datetime.date(2024, 1, 2))
    # only 9 minutes in the final bucket (< MIN_MINUTES_PER_CANDLE=10)
    n = 9 * 15 + 9
    sub = pd.DataFrame({
        'Ticker': ['T'] * n,
        'min_dt': [day + timedelta(hours=9, minutes=15 + i) for i in range(n)],
        'Open': 100.0, 'High': 101.0, 'Low': 99.0, 'Close': 100.5, 'Volume': 10,
    })
    c15, q = _resample_contract_1m_to_15m(sub, datetime.date(2024, 1, 2), CONFIG)
    assert q['incomplete_candles'] == 1
    if c15 is not None:
        assert not (c15['Candle_Start'].dt.time == time(11, 30)).any(), \
            "incomplete final candle must be rejected by default"
    cfg = dict(CONFIG, ALLOW_PARTIAL_CANDLES=True)
    c15b, _ = _resample_contract_1m_to_15m(sub, datetime.date(2024, 1, 2), cfg)
    assert c15b is not None
    assert (c15b['Candle_Start'].dt.time == time(11, 30)).any(), \
        "documented partial policy must keep the incomplete candle"


def test_invalid_ohlc_dropped():
    day = pd.Timestamp(datetime.date(2024, 1, 2))
    n = 60
    sub = pd.DataFrame({
        'Ticker': ['T'] * n,
        'min_dt': [day + timedelta(hours=9, minutes=15 + i) for i in range(n)],
        'Open': 100.0, 'High': 101.0, 'Low': 99.0, 'Close': 100.5, 'Volume': 10,
    })
    sub.loc[14, 'Close'] = -1
    c15, q = _resample_contract_1m_to_15m(sub, datetime.date(2024, 1, 2), CONFIG)
    assert q['invalid_ohlc'] >= 1


# ---------- audit integrity ----------
def test_audit_never_marks_unfilled_trade_as_executed():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover())
    trades, signals, _ = run_fake([{'CE': ce, 'PE': None}])
    n_entry_exec = len(signals[(signals['Signal_Type'] == 'SELL_ENTRY') &
                               (signals['Action_Taken'] == 'EXECUTED')])
    assert n_entry_exec == len(trades)
    skipped = signals[signals['Action_Taken'] == 'SKIPPED']
    assert (skipped['Execution_Time'] == '').all()
    assert (skipped['Slippage_Adjusted_Price'] == '').all()


def test_no_duplicate_entries():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover())
    trades, _, _ = run_fake([{'CE': ce, 'PE': None}])
    assert trades['Trade_ID'].is_unique
    assert not trades.duplicated(subset=['Option_Type', 'Entry_Timestamp']).any()


# ---------- missing data ----------
def test_missing_data_day_produces_no_trades():
    trades, signals, aud = run_fake([{'CE': None, 'PE': None}])
    assert len(trades) == 0
    assert aud.stats['valid_sessions'] == 0


# ---------- P&L / ledger ----------
def test_pnl_reproducible_from_ledger():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover())
    trades, _, _ = run_fake([{'CE': ce, 'PE': None}])
    for _, t in trades.iterrows():
        gross = (t['Entry_Price'] - t['Exit_Price']) * t['Quantity']
        assert t['Gross_PnL'] == pytest.approx(gross, abs=0.05)
        assert t['Net_PnL'] == pytest.approx(gross - t['Transaction_Costs'], abs=0.05)


def test_every_entry_has_exactly_one_exit():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover())
    trades, _, _ = run_fake([{'CE': ce, 'PE': None}])
    assert trades['Exit_Timestamp'].notna().all()
    assert trades['Exit_Price'].notna().all()


def test_validate_trade_ledger_accepts_good_and_rejects_bad():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover())
    trades, _, _ = run_fake([{'CE': ce, 'PE': None}])
    ok, problems = validate_trade_ledger(trades)
    assert ok, problems
    bad = trades.copy()
    bad.loc[bad.index[0], 'Signal_Date'] = '2027-01-02'
    ok2, problems2 = validate_trade_ledger(bad)
    assert not ok2 and any('outside period' in p for p in problems2)


# ---------- equity / drawdown / metrics ----------
def test_equity_curve_matches_manual_example():
    df = pd.DataFrame({
        'Trade_ID': [1, 2, 3],
        'Exit_Timestamp': ['2024-01-02 10:00:00', '2024-01-03 10:00:00',
                           '2024-01-04 10:00:00'],
        'Net_PnL': [100.0, -250.0, 50.0],
        'Gross_PnL': [120.0, -230.0, 70.0],
        'Transaction_Costs': [40.0, 40.0, 40.0],
    })
    eq = build_equity_curve(df)
    assert eq['Cum_Net_PnL'].tolist() == [0.0, 100.0, -150.0, -100.0]
    assert eq['Drawdown'].tolist() == [0.0, 0.0, 250.0, 200.0]
    m = compute_metrics(df, capital_base=1000.0)
    assert m['Max Drawdown (Rs.)'] == 250.0
    assert m['Max DD (%) [capital base]'] == 25.0
    assert m['Net PnL (Rs.)'] == -100.0


def test_zero_loss_profit_factor_is_inf_not_crash():
    wins_only = pd.DataFrame({'Trade_ID': [1], 'Exit_Timestamp': ['2024-01-02 10:00'],
                              'Net_PnL': [50.0], 'Gross_PnL': [60.0],
                              'Transaction_Costs': [10.0]})
    m = compute_metrics(wins_only)
    assert m['Profit Factor'] == 'Inf'
    assert m['Losing Trades'] == 0


def test_break_even_not_counted_as_losing_streak():
    df = pd.DataFrame({
        'Trade_ID': [1, 2, 3, 4, 5],
        'Exit_Timestamp': ['2024-01-0%d 10:00:00' % i for i in range(1, 6)],
        'Net_PnL': [50.0, 0.0, -30.0, -20.0, 40.0],
        'Gross_PnL': [60, 10, -20, -10, 50],
        'Transaction_Costs': [10.0] * 5,
    })
    m = compute_metrics(df)
    assert m['Break-even Trades'] == 1
    assert m['Max Consec Losses'] == 2, "break-even must not extend the loss streak"
    assert m['Max Consec Wins'] == 1


def test_zero_trade_case():
    empty = pd.DataFrame(columns=TRADE_COLUMNS)
    m = compute_metrics(empty)
    assert m['Total Trades'] == 0 and m['Max Drawdown (Rs.)'] == 0.0
    eq = build_equity_curve(empty)
    assert len(eq) == 1 and eq.iloc[0]['Cum_Net_PnL'] == 0.0
    ok, problems = validate_trade_ledger(empty)
    assert ok and problems == []


# ---------- report / charts robustness ----------
def test_excel_report_zero_trades(tmp_path):
    empty_t = pd.DataFrame(columns=TRADE_COLUMNS)
    empty_s = pd.DataFrame(columns=AUDIT_COLUMNS)
    out = tmp_path / 'report_zero.xlsx'
    generate_excel_report(empty_t, empty_s, str(out), DataQualityAuditor())
    assert out.exists()
    import openpyxl
    wb = openpyxl.load_workbook(out)
    expected = {'Summary', 'All Trades', 'CE Results', 'PE Results', 'Signal Audit',
                'Monthly P&L', 'Yearly P&L', 'Equity Curve', 'Drawdown', 'Data Validation'}
    assert expected.issubset(set(wb.sheetnames))


def test_charts_zero_trades_no_crash(tmp_path):
    generate_charts(pd.DataFrame(columns=TRADE_COLUMNS), str(tmp_path))


def test_determinism_two_runs_identical():
    day = datetime.date(2024, 1, 2)
    ce = make_candles_day(day, 'CE', 'NIFTY04JAN2422000CE.NFO',
                          closes_with_crossover())
    t1, s1, _ = run_fake([{'CE': ce, 'PE': None}])
    t2, s2, _ = run_fake([{'CE': ce, 'PE': None}])
    pd.testing.assert_frame_equal(t1.reset_index(drop=True), t2.reset_index(drop=True))
    pd.testing.assert_frame_equal(s1.reset_index(drop=True), s2.reset_index(drop=True))


# ---------- 09:20 ATM anchor ----------
def test_atm_anchor_uses_0920_spot_bar(tmp_path):
    from atm_ema_crossover_backtest import load_spot_open_map
    rows = ['Datetime,Open']
    base = pd.Timestamp('2024-01-02 09:15')
    for i in range(30):
        ts = (base + timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(ts + "," + str(200.0 + i))  # price rises through the morning
    f = tmp_path / 'spot.csv'
    f.write_text('\n'.join(rows))
    aud = DataQualityAuditor()
    m = load_spot_open_map(str(f), datetime.date(2024, 1, 1),
                           datetime.date(2024, 12, 31), aud, dict(CONFIG))
    assert m[datetime.date(2024, 1, 2)] == 205.0, "anchor must be the 09:20 bar value"
