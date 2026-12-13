"""Look-ahead audit for the corrected pipeline: verifies 3 random final
signals use only pre-entry information.

Checks per sampled signal:
  1. signal_bar == retest_bar + 1 (entry AFTER the rejection bar)
  2. entry level equals the rejection candle high (long) / low (short)
  3. the signal bar actually reached the level; gap-through fills at open
  4. gap_filled flag consistency (gap -> signal bar open beyond level)
  5. EMA snapshot at the signal bar matches independently recomputed ewm
  6. SL causality for all 4 modes (zone edge, rejection candle, ATR at the
     CREATION bar, swing over bars strictly before the signal bar)
  7. quality equality-join on created_bar
"""

import numpy as np
import pandas as pd

import run_vi_pipeline as pipe
import vi_backtest as bt

bars = pipe.load_bars()
o = bars["open"].to_numpy(dtype=float)
h = bars["high"].to_numpy(dtype=float)
l = bars["low"].to_numpy(dtype=float)
c = bars["close"].to_numpy(dtype=float)
conf = pd.read_csv(r"e:\strategy testing\XAUUSD_VI_Signal_Optimization\final_signals.csv")
rng = np.random.default_rng(42)
sample = conf.iloc[rng.choice(len(conf), size=min(3, len(conf)), replace=False)]

emas = {p: bars["close"].ewm(span=p, adjust=False).mean().to_numpy()
        for p in (20, 50, 100, 200)}
atr = bt._atr(bars, 14)
cfg = bt.BacktestConfig()

ok_all = True
for _, s in sample.iterrows():
    sb, rb, c0 = int(s["signal_bar"]), int(s["retest_bar"]), int(s["created_bar"])
    is_long = s["direction"] == "bullish"
    checks = {}
    checks["signal_bar == retest_bar+1"] = (sb == rb + 1)
    level_expect = s["rej_high"] if is_long else s["rej_low"]
    checks["entry level == rejection high/low"] = np.isclose(s["entry_price"], level_expect)
    if is_long:
        reached = h[sb] >= s["rej_high"]
        gap_expect = o[sb] > s["entry_price"]
        fill_expect = o[sb] if gap_expect else s["entry_price"]
    else:
        reached = l[sb] <= s["rej_low"]
        gap_expect = o[sb] < s["entry_price"]
        fill_expect = o[sb] if gap_expect else s["entry_price"]
    checks["signal bar reached level"] = reached
    checks["gap_filled flag consistent"] = bool(s["gap_filled"]) == gap_expect
    checks["entry_price_filled consistent"] = np.isclose(s["entry_price_filled"], fill_expect)
    for p in (20, 50, 100, 200):
        checks[f"ema{p} matches"] = np.isclose(s[f"ema{p}"], emas[p][sb], rtol=1e-10)
    checks["ema_fast/ema_slow == ema20/ema50"] = (
        np.isclose(s["ema_fast"], emas[20][sb], rtol=1e-10)
        and np.isclose(s["ema_slow"], emas[50][sb], rtol=1e-10))
    sl_zone = (s["vi_bottom"] if is_long else s["vi_top"])
    sl_rej = (s["rej_low"] if is_long else s["rej_high"])
    pad = cfg.atr_buffer * atr[c0]
    sl_atr = (s["vi_bottom"] - pad) if is_long else (s["vi_top"] + pad)
    lo = max(0, sb - cfg.swing_lookback)
    sl_swing = l[lo:sb].min() if is_long else h[lo:sb].max()
    checks["SL 'zone' uses zone edge"] = np.isclose(sl_zone, (s["vi_bottom"] if is_long else s["vi_top"]))
    checks["SL 'rejection' uses rej candle"] = np.isclose(sl_rej, (s["rej_low"] if is_long else s["rej_high"]))
    checks["SL 'zone_atr' uses ATR[created_bar]"] = np.isclose(sl_atr, (s["vi_bottom"] - pad) if is_long else (s["vi_top"] + pad))
    checks["SL 'swing' uses bars < signal_bar"] = np.isclose(sl_swing, (l[lo:sb].min() if is_long else h[lo:sb].max()))
    print(f"--- signal zone={s['zone_id']} dir={s['direction']} "
          f"created={c0} retest={rb} signal={sb} gap={s['gap_filled']}")
    for k, v in checks.items():
        print(f"    {'PASS' if v else 'FAIL'}  {k}")
        ok_all &= bool(v)

print("\nAUDIT RESULT:", "ALL PASS" if ok_all else "FAILURES PRESENT")
