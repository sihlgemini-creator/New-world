"""Signals CSV for the user-highlighted config (optimization_results row 48):
HTF 60M (RSI 10 / MA 7 SMA), entry 5M (RSI 16 / MA 12 SMA),
SL 1.0% / TP 0.25%, max hold 240 min, direction rule.
Output matches signals_new.csv layout + RSI columns.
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
cfg2 = dict(htf_tf=60, entry_tf=5, htf_rsi_length=10, htf_rsi_ma_length=7,
            htf_rsi_ma_method='SMA', entry_rsi_length=16, entry_rsi_ma_length=12,
            entry_rsi_ma_method='SMA', sl_pct=1.0, tp_pct=0.25, max_holding_min=240)

cfg = yaml.safe_load(open(os.path.join(BASE, 'config.yaml')))
frames = load_all(cfg['data'], [1, 5, 60])
bars1m = frames[cfg['data']['finest_tf']]
ind = IndicatorCache(frames, Path(os.path.join(BASE, 'cache')))
ev = Evaluator(frames, ind, bars1m,
               entry_rule=cfg['optimizer'].get('entry_rule', 'direction'),
               allow_equal=cfg['baseline'].get('allow_equal_htf_close', False))

sig = ev.signals_for(cfg2)
print('signals:', len(sig))

e = frames[5].copy(); i5 = ind.get(5, 16, 12, 'SMA')
e['RSI'] = i5['RSI'].values; e['RSI_MA'] = i5['RSI_MA'].values
h = frames[60].copy(); i60 = ind.get(60, 10, 7, 'SMA')
h['RSI'] = i60['RSI'].values; h['RSI_MA'] = i60['RSI_MA'].values
h['htf_close_ts'] = h['Datetime'] + pd.Timedelta(minutes=60)
h = h[['htf_close_ts', 'RSI', 'RSI_MA']].sort_values('htf_close_ts')

m = sig.merge(e[['Datetime', 'RSI', 'RSI_MA']], left_on='etf_label', right_on='Datetime', how='left')
m = m.sort_values('signal_ts')
m = pd.merge_asof(m, h, left_on='signal_ts', right_on='htf_close_ts', suffixes=('', '_h'))

out = pd.DataFrame({
    'Signal_ID': range(1, len(m) + 1),
    'Signal_Type': m['side'],
    'Signal_Timestamp': m['signal_ts'],
    'NIFTY_Close': m['price'],
    'Entry_TF_RSI': m['RSI'].round(2),
    'Entry_TF_RSI_MA': m['RSI_MA'].round(2),
    'HTF_RSI': m['RSI_h'].round(2),
    'HTF_RSI_MA': m['RSI_MA_h'].round(2),
})
out.to_csv(os.path.join(BASE, 'results', 'signals_row48_formatted.csv'), index=False)
print('saved:', len(out), 'signals; HTF NaN:', out['HTF_RSI'].isna().sum())
print(out.head(4).to_string(index=False))
print(out['Signal_Type'].value_counts().to_dict())
