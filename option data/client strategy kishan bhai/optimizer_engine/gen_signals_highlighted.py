"""Signal CSVs for the two user-highlighted configs, in the trade-ready format:
signal ts, next-candle OPEN entry time/price, entry-TF RSI, HTF RSI confirmation.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import pandas as pd
import yaml
from optimizer_engine.data_loader import load_all
from optimizer_engine.indicator_engine import IndicatorCache
from optimizer_engine.evaluator import Evaluator

BASE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = {
    'config1_240M_30M': dict(htf_tf=240, entry_tf=30, htf_rsi_length=21, htf_rsi_ma_length=5,
                             htf_rsi_ma_method='SMA', entry_rsi_length=12, entry_rsi_ma_length=9,
                             entry_rsi_ma_method='SMA'),
    'config2_30M_30M': dict(htf_tf=30, entry_tf=30, htf_rsi_length=9, htf_rsi_ma_length=3,
                            htf_rsi_ma_method='EMA', entry_rsi_length=16, entry_rsi_ma_length=14,
                            entry_rsi_ma_method='SMA'),
}

cfg = yaml.safe_load(open(os.path.join(BASE, 'config.yaml')))
tfs = sorted({240, 30, cfg['data']['finest_tf']})
frames = load_all(cfg['data'], tfs)
ind = IndicatorCache(frames, Path(os.path.join(BASE, 'optimizer_engine', 'cache')))
ev = Evaluator(frames, ind, frames[cfg['data']['finest_tf']],
               entry_rule=cfg['optimizer'].get('entry_rule', 'direction'),
               allow_equal=cfg['baseline'].get('allow_equal_htf_close', False))

for name, c in CONFIGS.items():
    sig = ev.signals_for(c)
    etf, htf = c['entry_tf'], c['htf_tf']
    e = frames[etf].copy()
    ie = ind.get(etf, c['entry_rsi_length'], c['entry_rsi_ma_length'], c['entry_rsi_ma_method'])
    e['RSI_e'] = ie['RSI'].values; e['RSI_MA_e'] = ie['RSI_MA'].values
    e['etf_close_ts'] = e['Datetime'] + pd.Timedelta(minutes=etf)
    h = frames[htf].copy()
    ih = ind.get(htf, c['htf_rsi_length'], c['htf_rsi_ma_length'], c['htf_rsi_ma_method'])
    h['RSI_h'] = ih['RSI'].values; h['RSI_MA_h'] = ih['RSI_MA'].values
    h['htf_close_ts'] = h['Datetime'] + pd.Timedelta(minutes=htf)
    h = h[['htf_close_ts', 'Datetime', 'RSI_h', 'RSI_MA_h']].rename(
        columns={'Datetime': 'HTF_Candle_Timestamp'}).sort_values('htf_close_ts')

    m = sig.merge(e[['etf_close_ts', 'Datetime', 'Open', 'RSI_e', 'RSI_MA_e']].rename(
        columns={'Datetime': 'Signal_Candle_Open'}), left_on='signal_ts',
        right_on='etf_close_ts', how='left')
    m = m.sort_values('signal_ts')
    m = pd.merge_asof(m, h, left_on='signal_ts', right_on='htf_close_ts')

    out = pd.DataFrame({
        'Signal_ID': range(1, len(m) + 1),
        'Signal_Type': m['side'],
        'Signal_Timestamp_Candle_Close': m['signal_ts'],
        'Signal_Candle_Open_Time': m['Signal_Candle_Open'],
        'NIFTY_Close_SignalCandle': m['price'],
        'Trade_Entry_Time_Next_Candle_Open': m['signal_ts'],
        'Trade_Entry_Price_Next_Candle_Open': m['Open'].round(2),
        f'EntryTF_{etf}M_RSI': m['RSI_e'].round(2),
        f'EntryTF_{etf}M_RSI_MA': m['RSI_MA_e'].round(2),
        f'HTF_{htf}M_Candle_Timestamp': m['HTF_Candle_Timestamp'],
        f'HTF_{htf}M_Confirmation_Close': m['htf_close_ts'],
        f'HTF_{htf}M_RSI': m['RSI_h'].round(2),
        f'HTF_{htf}M_RSI_MA': m['RSI_MA_h'].round(2),
    })
    path = os.path.join(BASE, 'results', f'signals_{name}.csv')
    out.to_csv(path, index=False)
    print(f'{name}: {len(out)} signals -> {path}')
    print(out.head(3).to_string(index=False))
    print(out['Signal_Type'].value_counts().to_dict(), '\n')
