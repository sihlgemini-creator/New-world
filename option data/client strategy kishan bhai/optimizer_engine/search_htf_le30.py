"""Focused random search: HTF capped at 30M (15, 30), all short entry TFs.
Same engine, same ranges from config.yaml, fixed seed, saves results CSV.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from optimizer_engine.data_loader import load_all
from optimizer_engine.indicator_engine import IndicatorCache
from optimizer_engine.evaluator import Evaluator

BASE = os.path.dirname(os.path.abspath(__file__))
N_SAMPLES = int(os.environ.get("N", "1200"))
SEED = 7

cfg = yaml.safe_load(open(os.path.join(BASE, 'config.yaml')))
opt = cfg['optimizer']

HTF_TFS = [15, 30]
ENTRY_TFS = opt['entry_tfs']  # 1,3,5,10,15,30
HTF_RSI = opt['htf_rsi_lengths']; HTF_MA = opt['htf_rsi_ma_lengths']
E_RSI = opt['entry_rsi_lengths']; E_MA = opt['entry_rsi_ma_lengths']
METHODS = opt['ma_methods']
SLS = opt['sl_pcts']; TPS = opt['tp_pcts']; HOLDS = opt['max_holding_mins']

rng = np.random.default_rng(SEED)
needed = sorted(set(HTF_TFS) | set(ENTRY_TFS) | {cfg['data']['finest_tf'], cfg['data'].get('resample_from', 15)})
print('loading timeframes:', needed)
frames = load_all(cfg['data'], needed)
bars1m = frames[cfg['data']['finest_tf']]
ind = IndicatorCache(frames, Path(os.path.join(BASE, 'cache')))
ev = Evaluator(frames, ind, bars1m,
               entry_rule=opt.get('entry_rule', 'direction'),
               allow_equal=cfg['baseline'].get('allow_equal_htf_close', False))

def sample(n):
    rows = []
    seen = set()
    while len(rows) < n:
        c = dict(
            htf_tf=int(rng.choice(HTF_TFS)), entry_tf=int(rng.choice(ENTRY_TFS)),
            htf_rsi_length=int(rng.choice(HTF_RSI)), htf_rsi_ma_length=int(rng.choice(HTF_MA)),
            htf_rsi_ma_method=str(rng.choice(METHODS)),
            entry_rsi_length=int(rng.choice(E_RSI)), entry_rsi_ma_length=int(rng.choice(E_MA)),
            entry_rsi_ma_method=str(rng.choice(METHODS)),
            sl_pct=float(rng.choice(SLS)), tp_pct=float(rng.choice(TPS)),
            max_holding_min=int(rng.choice(HOLDS)))
        if c['htf_rsi_ma_length'] >= c['htf_rsi_length']:  # MA longer than RSI: skip
            continue
        if c['entry_rsi_ma_length'] >= c['entry_rsi_length']:
            continue
        k = tuple(sorted(c.items()))
        if k in seen:
            continue
        seen.add(k); rows.append(c)
    return rows

configs = sample(N_SAMPLES)
print('sampled', len(configs), 'configs (HTF<=30M), seed', SEED)
rows, t0 = [], time.time()
out_path = os.path.join(BASE, 'results', 'search_htf_le30.csv')
for i, c in enumerate(configs):
    met, trades, sig = ev.evaluate(c)
    r = dict(c); r.update(met)
    r['n_signals'] = len(sig)
    rows.append(r)
    if (i + 1) % 50 == 0 or i + 1 == len(configs):
        pd.DataFrame(rows).to_csv(out_path, index=False)  # checkpoint
        el = time.time() - t0
        print(f'{i+1}/{len(configs)} elapsed {el:.0f}s eta {el/(i+1)*(len(configs)-i-1):.0f}s', flush=True)

df = pd.DataFrame(rows)
df.to_csv(out_path, index=False)
print('Saved:', out_path, len(df), 'rows')
