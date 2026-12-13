"""Generate a signals CSV for config #2 from top_20:
HTF 240M (RSI 12 / MA 16 EMA), entry 10M (RSI 16 / MA 14 EMA), entry_rule per config.
Mirrors main.py wiring exactly.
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
OUT = os.path.join(BASE, 'results', 'signals_config2_240M_10M.csv')

cfg2 = dict(htf_tf=240, entry_tf=10, htf_rsi_length=12, htf_rsi_ma_length=16,
            htf_rsi_ma_method='EMA', entry_rsi_length=16, entry_rsi_ma_length=14,
            entry_rsi_ma_method='EMA', sl_pct=1.00, tp_pct=0.40, max_holding_min=60)

with open(os.path.join(BASE, 'config.yaml')) as f:
    cfg = yaml.safe_load(f)

needed = sorted({240, 10, cfg['data']['finest_tf'], cfg['data'].get('resample_from', 15)})
print('loading timeframes:', needed)
frames = load_all(cfg['data'], needed)
bars1m = frames[cfg['data']['finest_tf']]
ind = IndicatorCache(frames, Path(os.path.join(BASE, 'cache')))
ev = Evaluator(frames, ind, bars1m,
               entry_rule=cfg['optimizer'].get('entry_rule', 'direction'),
               allow_equal=cfg['baseline'].get('allow_equal_htf_close', False))

print('generating signals for config #2:', cfg2)
sig = ev.signals_for(cfg2)
print('signals:', len(sig))
print('columns:', sig.columns.tolist())
print(sig.head(3).to_string())
sig.to_csv(OUT, index=False)
print('Saved:', OUT)
