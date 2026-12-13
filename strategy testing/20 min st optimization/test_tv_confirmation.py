import pandas as pd
import numpy as np
from nifty_resample_engine import load_stitched_1m
from tv_lastcandle_compare import build_candles_tv
from build_all_selected_settings_trades_excel import compute_supertrend_jit

df1m = load_stitched_1m('NIFTY_1M_STITCHED_2021_2026.parquet')
raw_df = pd.read_excel('20 min raw signals.xlsx')
raw_df['dt'] = pd.to_datetime(raw_df['Date and time'])
raw_df['dir'] = raw_df['Type'].map({'Entry long': 1, 'Entry short': -1})

settings = [
    {'tf': 3,  'atr': 15, 'mult': 4.75, 'wait': 4, 'name': '3M ATR15 M4.75 W4'},
    {'tf': 4,  'atr': 13, 'mult': 4.50, 'wait': 7, 'name': '4M ATR13 M4.50 W7'},
    {'tf': 5,  'atr': 5,  'mult': 4.50, 'wait': 5, 'name': '5M ATR5 M4.50 W5'},
    {'tf': 7,  'atr': 13, 'mult': 3.50, 'wait': 5, 'name': '7M ATR13 M3.50 W5'},
    {'tf': 8,  'atr': 11, 'mult': 3.00, 'wait': 3, 'name': '8M ATR11 M3.00 W3'},
    {'tf': 9,  'atr': 7,  'mult': 2.75, 'wait': 8, 'name': '9M ATR7 M2.75 W8'},
    {'tf': 10, 'atr': 9,  'mult': 2.50, 'wait': 4, 'name': '10M ATR9 M2.50 W4'},
    {'tf': 11, 'atr': 15, 'mult': 2.50, 'wait': 4, 'name': '11M ATR15 M2.50 W4'},
    {'tf': 13, 'atr': 20, 'mult': 2.00, 'wait': 2, 'name': '13M ATR20 M2.00 W2'},
    {'tf': 15, 'atr': 30, 'mult': 2.25, 'wait': 5, 'name': '15M ATR30 M2.25 W5'},
]

for s in settings:
    c_tv = build_candles_tv(df1m, s['tf'])
    dirs = compute_supertrend_jit(c_tv['high'].to_numpy(), c_tv['low'].to_numpy(), c_tv['close'].to_numpy(), s['atr'], s['mult'])
    c_tv['st_dir'] = dirs
    c_end = c_tv['bucket_end'].to_numpy()
    
    confirmed = 0
    imm = 0
    dly = 0
    for _, r in raw_df.iterrows():
        t_sig = np.datetime64(r['dt'])
        side = r['dir']
        idx = np.searchsorted(c_end, t_sig, side='right') - 1
        if idx >= 0:
            if dirs[idx] == side:
                confirmed += 1
                imm += 1
                continue
            max_idx = min(idx + s['wait'], len(dirs) - 1)
            found = False
            for step in range(idx + 1, max_idx + 1):
                if dirs[step] == side:
                    confirmed += 1
                    dly += 1
                    found = True
                    break
    pct = round(100.0 * confirmed / len(raw_df), 1)
    print(f"{s['name']:20s} | Confirmed: {confirmed:4d} / {len(raw_df)} ({pct}%) | Imm: {imm:4d}, Dly: {dly:3d}")
